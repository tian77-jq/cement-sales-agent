"""Opt-in, bounded QA diagnostics for an isolated development database only."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from app.agent.safe_generation import _PII, _PATH_OR_URL


def enabled() -> bool:
    if os.getenv("SALES_AGENT_QA_DIAGNOSTICS") != "1" or os.getenv("SALES_AGENT_ENV") not in {"test", "development"}:
        return False
    root = Path(__file__).resolve().parents[3] / "_tmp"
    db = os.getenv("SALES_AGENT_DB_PATH")
    return bool(db and Path(db).resolve().is_relative_to(root.resolve()))


def redact(text: Any, limit: int = 4000) -> str:
    text = str(text or "")
    text = re.sub(r"(?i)\b(?:sk-[a-z0-9_-]{8,}|bearer\s+\S+)", "[REDACTED]", text)
    text = re.sub(r"(?i)(?:api[_ -]?key|password|token|密码|令牌)\s*[:=：]\s*\S+", "[REDACTED]", text)
    return _PATH_OR_URL.sub("[LOCATION]", _PII.sub("[PII]", text))[:limit]


def capture(route: dict, spec: dict, candidate: str, validation: Any, result: Any, phase: str) -> None:
    if not enabled() or not ((spec.get("current_user_request") or {}).get("request_features") or {}).get("asks_general_knowledge"):
        return
    request = spec.get("current_user_request") or {}
    result = result if isinstance(result, dict) else result.to_dict()
    audit = route.setdefault("qa_diagnostics", {
        "request_id": route.get("request_id"), "intent": request.get("intent"),
        "route": route.get("reason"), "user_query": redact(request.get("normalized_user_request"), 600),
        "prompt_summary": {"current_user_request": {k: redact(request.get(k), 800) for k in (
            "intent", "topic", "normalized_user_request", "dialog_act")},
            "request_features": request.get("request_features"),
            "answer_type": spec.get("answer_type"), "active_solution_scope": request.get("active_solution_scope"),
            "grounded_claim_count": len(spec.get("grounded_claims") or []),
            "direct_answer": redact((spec.get("direct_answer_semantics") or {}).get("answer"), 600)},
        "attempts": [],
    })
    if len(audit["attempts"]) < 4:
        audit["attempts"].append({
            "phase": phase, "request_id": result.get("request_id"),
            "provider": result.get("actual_provider") or result.get("provider"),
            "model": result.get("actual_model") or result.get("model"),
            "provider_request_status": result.get("request_status"),
            "candidate_answer": redact(candidate), "candidate_length": len(candidate),
            "candidate_sha256": hashlib.sha256(candidate.encode("utf-8")).hexdigest(),
            "semantic_gate_result": "FAIL" if any(v in {"SEMANTIC_MISMATCH", "CURRENT_TURN_IRRELEVANT"} for v in validation.violations) else "PASS",
            "semantic_gate_reason": list(validation.violations), "validation": validation.to_dict(),
        })
