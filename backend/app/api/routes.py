from __future__ import annotations

import ipaddress
import base64
import json
import logging
import sqlite3
from urllib.parse import quote
import zlib

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agent.sales_agent import SalesAgent
from app.agent.response_controller import ResponsePublicationError

logger = logging.getLogger(__name__)


class UTF8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)
    message: str = Field(min_length=1, max_length=4000)


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    emotion: str | None = Field(default=None, max_length=20)


class GenerationModeRequest(BaseModel):
    mode: str = Field(min_length=1, max_length=20)


class SalesSessionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)


class RFQUpdateRequest(SalesSessionRequest):
    region: str | None = Field(default=None, max_length=80)
    application: str | None = Field(default=None, max_length=160)
    ready_mixed_concrete: bool | None = None
    cement_usage: str | None = Field(default=None, max_length=160)
    estimated_quantity: float | None = Field(default=None, gt=0)
    quantity_unit: str | None = Field(default=None, max_length=24)
    delivery_preferences: str | None = Field(default=None, max_length=160)


class RFQConfirmationRequest(SalesSessionRequest):
    confirmation_text: str = Field(min_length=1, max_length=160)


def build_router(agent: SalesAgent, tts: object | None = None, *, code_version: str | None = None,
                 release_identity: dict[str, object] | None = None) -> APIRouter:
    router = APIRouter(default_response_class=UTF8JSONResponse)

    @router.get("/health")
    def health(request: Request) -> dict[str, object]:
        return {
            "status": "healthy", "service": "Cement-SalesAgent", "port": request.url.port,
            "mode": "mvp", "code_version": code_version or "NOT_REPORTED",
            "release_id": (release_identity or {}).get("release_id", "NOT_REPORTED"),
            "release_fingerprint": (release_identity or {}).get("release_fingerprint", "NOT_REPORTED"),
            "release_status": "ARTIFACT_VERIFIED_AT_STARTUP" if release_identity else "NOT_VERIFIED",
            "database_isolation_verified": bool((release_identity or {}).get("database_isolation_verified")),
        }

    @router.get("/generation-mode")
    def generation_mode_status() -> dict[str, object]:
        return agent.llm.get_runtime_status()

    @router.post("/generation-mode")
    def set_generation_mode(request: GenerationModeRequest, http_request: Request) -> dict[str, object]:
        host = http_request.client.host if http_request.client else ""
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise HTTPException(status_code=403, detail="generation mode is local-operator only")
        try:
            state = agent.llm.set_mode(request.mode)
            if str(request.mode).strip().upper() == "ENHANCED":
                probe = agent.llm.live_health_probe()
                state["provider_live_probe"] = probe
                if not probe.get("success"):
                    # A transient probe failure must not silently change the operator's
                    # selected generation mode. Per-request routing reports any fallback.
                    state["provider_warning"] = probe.get("failure_type") or "PROVIDER_UNAVAILABLE"
            return state
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="mode must be STABLE or ENHANCED") from exc

    @router.post("/chat")
    def chat(request: ChatRequest) -> dict[str, object]:
        try:
            result = agent.chat(request.session_id, request.message)
            if agent.execution.is_rfq_request(request.message) or agent.is_sales_execution_followup(request.session_id, request.message):
                agent.execute_sales_task(request.session_id, request.message, result)
            payload = result.to_dict()
            payload['runtime_identity'] = {'code_version':code_version or 'NOT_REPORTED',
                'release_fingerprint':(release_identity or {}).get('release_fingerprint','NOT_REPORTED')}
            logger.info('chat_publication_identity %s', json.dumps({
                **payload['runtime_identity'],
                'run_id':(payload.get('publication_diagnostics') or {}).get('run_id'),
                'publisher_status':(payload.get('publication_diagnostics') or {}).get('publisher_status')}, sort_keys=True))
            return payload
        except sqlite3.Error as exc:
            # No exception text, SQL, private fields or storage paths cross HTTP.
            # A failed write/readback must never become a successful sales reply.
            logger.warning("sales_storage_failed exception_class=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={
                "error_code": "SALES_STORAGE_UNAVAILABLE",
                "message": "本次销售任务未能完成持久化或回读，请稍后重试；不确认保存成功。",
            }) from exc
        except ResponsePublicationError as exc:
            logger.warning(
                "response_publication_blocked status=%s missing=%s grounding=%s decision=%s safety=%s violations=%s",
                exc.validation.final_status,
                ",".join(exc.validation.missing_requirements[:16]),
                exc.validation.grounding_pass,
                exc.validation.decision_preservation_pass,
                exc.validation.safety_pass,
                ",".join(exc.violations[:16]),
            )
            raise HTTPException(
                status_code=503,
                detail="当前回答未通过完整性校验，暂不发布；请稍后重试。",
            ) from exc

    @router.get("/sales/tasks/{task_id}")
    def sales_task(task_id: str, session_id: str) -> dict[str, object]:
        item = agent.execution.snapshot(task_id, session_id)
        if not item:
            raise HTTPException(status_code=404, detail="sales task not found")
        return item

    @router.get("/sales/tasks/{task_id}/events")
    def sales_task_events(task_id: str, session_id: str) -> dict[str, object]:
        task = agent.execution.snapshot(task_id, session_id)
        if not task:
            raise HTTPException(status_code=404, detail="sales task not found")
        return {"task_id": task_id, "events": task.get("tool_events") or []}

    @router.get("/sales/rfq/{rfq_id}")
    def sales_rfq(rfq_id: str, session_id: str) -> dict[str, object]:
        item = agent.execution.store.get_draft(rfq_id, session_id)
        if not item:
            raise HTTPException(status_code=404, detail="RFQ draft not found")
        return item

    @router.put("/sales/rfq/{rfq_id}")
    def update_sales_rfq(rfq_id: str, request: RFQUpdateRequest) -> dict[str, object]:
        updates = {key: value for key, value in request.model_dump(exclude={"session_id"}, exclude_none=True).items()}
        try:
            result = agent.execution.execute_registered_tool("update_rfq_draft", request.session_id,
                                                              {"rfq_id": rfq_id, "updates": updates})
            if result.status != "SUCCEEDED":
                if result.error_code == "RFQ_NOT_FOUND":
                    raise HTTPException(status_code=404, detail="RFQ draft not found")
                raise HTTPException(status_code=422, detail="RFQ update was rejected")
            return result.output["draft_record"]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="RFQ draft not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="RFQ update was rejected") from exc

    @router.post("/sales/rfq/{rfq_id}/confirm")
    def confirm_sales_rfq(rfq_id: str, request: RFQConfirmationRequest) -> dict[str, object]:
        if request.confirmation_text.strip() not in {"确认并保存为销售商机", "确认草稿并保存商机"}:
            raise HTTPException(status_code=400, detail="explicit customer confirmation required")
        try:
            confirm_result = agent.execution.execute_registered_tool(
                "confirm_rfq_draft", request.session_id, {"rfq_id": rfq_id}, customer_confirmed=True)
            if confirm_result.status != "SUCCEEDED":
                raise HTTPException(status_code=403, detail="customer confirmation required")
            save_result = agent.execution.execute_registered_tool(
                "save_sales_opportunity", request.session_id, {"rfq_id": rfq_id}, customer_confirmed=True)
            if save_result.status != "SUCCEEDED":
                raise HTTPException(status_code=403, detail="customer confirmation required")
            opportunity = save_result.output["opportunity"]
            read_result = agent.execution.execute_registered_tool(
                "read_sales_opportunity", request.session_id,
                {"opportunity_id": opportunity["opportunity_id"]})
            verified = read_result.output.get("opportunity") if read_result.status == "SUCCEEDED" else None
            return {"draft": agent.execution.store.get_draft(rfq_id, request.session_id),
                    "opportunity": verified, "read_back_verified": bool(verified and verified["rfq_id"] == rfq_id),
                    "external_order_created": False, "external_submission_sent": False,
                    "record_type": "LOCAL_DEMO_RECORD"}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="RFQ draft not found") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="customer confirmation required") from exc

    @router.get("/sales/opportunities/{opportunity_id}")
    def sales_opportunity(opportunity_id: str, session_id: str) -> dict[str, object]:
        result = agent.execution.execute_registered_tool("read_sales_opportunity", session_id,
                                                          {"opportunity_id": opportunity_id})
        item = result.output.get("opportunity") if result.status == "SUCCEEDED" else None
        if item is None:
            raise HTTPException(status_code=404, detail="sales opportunity not found")
        return item

    @router.post("/sales/tasks/{task_id}/cancel")
    def cancel_sales_task(task_id: str, request: SalesSessionRequest) -> dict[str, object]:
        result = agent.execution.execute_registered_tool("cancel_sales_task", request.session_id,
                                                          {"task_id": task_id})
        if result.status == "SUCCEEDED":
            return agent.execution.store.task(task_id, request.session_id) or {}
        if result.error_code == "TASK_NOT_FOUND":
            raise HTTPException(status_code=404, detail="sales task not found")
        if result.error_code == "TASK_ALREADY_CONFIRMED":
            raise HTTPException(status_code=409, detail="confirmed task cannot be cancelled")
        raise HTTPException(status_code=422, detail="task cancellation was rejected")

    @router.post("/reset")
    def reset(request: ResetRequest) -> dict[str, object]:
        agent.reset(request.session_id)
        return {"session_id": request.session_id, "reset": True}

    @router.post("/tts")
    def tts_synthesize(request: TTSRequest):
        if tts is None:
            return UTF8JSONResponse({"available": False, "message": "语音服务暂不可用"}, status_code=503)
        try:
            try:
                path = tts.synthesize(request.text, request.emotion)
            except TypeError:
                path = tts.synthesize(request.text)
            media_type = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
            mode = getattr(tts, "last_mode", "local_sapi")
            from app.services.tts import TTSSanitizer, text_to_pseudo_visemes
            timeline = list(getattr(tts, "last_timing", []) or [])
            visemes = text_to_pseudo_visemes(TTSSanitizer.sanitize(request.text))
            encode = lambda value: base64.urlsafe_b64encode(zlib.compress(json.dumps(value, separators=(",", ":")).encode("utf-8"), 6)).decode("ascii").rstrip("=")
            timing_header = encode(timeline) if timeline else ""
            sequence_header = encode(visemes)
            emotion = getattr(tts, "last_emotion", "专业")
            # HTTP headers are latin-1: percent-encode the Chinese emotion label.
            headers = {
                "X-TTS-Mode": mode,
                "X-TTS-Emotion": quote(str(emotion)),
                "X-TongBot-Timing-Encoding": "deflate-json-base64url",
                "X-TongBot-Visemes": sequence_header,
            }
            if timing_header and len(timing_header) < 7000:
                headers["X-TongBot-Timeline"] = timing_header
            return FileResponse(path, media_type=media_type, filename=f"tongbot{path.suffix}", headers=headers)
        except Exception as exc:
            return UTF8JSONResponse({"available": False, "message": "语音服务暂不可用", "detail": str(exc)}, status_code=503)

    return router
