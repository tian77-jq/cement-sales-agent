"""Allowlisted, privacy-minimised wording context for optional cloud generation."""
from __future__ import annotations

import re
import time
from typing import Any, Iterable

_PII = re.compile(
    r"(?:[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})"
    r"|(?:\+?86[- ]?)?1[3-9]\d{9}"
    r"|\b\d{17}[\dXx]\b",
    re.IGNORECASE,
)
_PATH_OR_URL = re.compile(r"(?:https?://\S+|[A-Za-z]:\\[^\s]+|(?:\\\\|//)[^\s]+)", re.IGNORECASE)
_ALLOWED_INTENTS = {
    "ENTERPRISE_INTRODUCTION", "PRODUCT_INTRODUCTION", "CAPABILITY_INTRODUCTION",
    "INDUSTRY_QA", "PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION",
    "SOLUTION_COMPARISON", "COMMERCIAL_CONSULTATION", "HISTORY_SUMMARY",
    "SAFETY_REQUEST", "SECURITY_REQUEST", "UNKNOWN_FACT_REQUEST", "SALES_STRATEGY", "GENERAL_GREETING", "OUT_OF_SCOPE",
    "SYSTEM_META_QUERY", "MODEL_INFO_QUERY", "CAPABILITY_QUERY",
    "ARCHITECTURE_QUERY", "IDENTITY_QUERY", "LOCAL_DOCUMENT_SEARCH", "DOCUMENT_SUMMARY",
    "DOCUMENT_SOURCE_QUERY", "ENTERPRISE_PRACTICE_QUERY", "INDUSTRY_KNOWLEDGE_QA",
    "CUSTOMER_PROBLEM_DIAGNOSIS",
}
_ALLOWED_STAGES = {"IDLE", "READY", "SENDING", "WAITING_RESPONSE", "COMPLETED", "FAILED", "CLARIFY", "INTRO", "FOLLOW_UP", "RECOMMEND", "ABSTAIN"}
_ALLOWED_PROBLEMS = {
    "能耗偏高", "能耗升高", "煤耗偏高", "设备频繁停机或故障", "设备停机",
    "运输调度问题", "生产自动化不足", "自动化不足", "产品质量或指标波动",
    "质量波动", "产能或生产效率问题", "当前问题",
}
SAFE_GENERATION_FIELDS = frozenset({
    "current_intent", "business_topic", "sales_stage", "decision", "evidence_status",
    "problem_summary", "confirmed_customer_constraints", "grounded_findings", "grounded_claims",
    "allowed_solution_directions", "allowed_solution", "required_data", "risks",
    "next_action", "tone", "response_spec",
    "generation_metrics",
})


def _clean(value: Any, *, limit: int = 120) -> str | None:
    text = " ".join(str(value or "").split())
    if not text or _PII.search(text) or _PATH_OR_URL.search(text):
        return None
    return text[:limit]


def contains_sensitive_data(value: str) -> bool:
    return bool(_PII.search(value or "") or _PATH_OR_URL.search(value or ""))


def restore_protected_context(text: str, payload: dict[str, Any]) -> str:
    """Restore critical facts omitted by a wording model before final review.

    This is deterministic completion from the already-sanitized payload, not a
    source of new facts. The Response Controller still reviews the resulting
    text and may replace it with its local rendering.
    """
    output = str(text or "").strip()
    protected: list[str] = []
    for key in ("confirmed_customer_constraints", "risks"):
        values = payload.get(key) or []
        for value in values:
            item = _clean(value, limit=96)
            if item and item not in output and item not in protected:
                protected.append(item)
    if protected:
        output += ("\n\n" if output else "") + "需要同时纳入本轮已确认边界：" + "；".join(protected) + "。"
    return output


def _safe_customer_constraints(values: Iterable[Any]) -> list[str]:
    text = " ".join(str(value or "") for value in values or [])
    if contains_sensitive_data(text):
        # Never forward a mixed free-text constraint which also contains an
        # identifier: individual fragments are not reliably separable.
        text = " ".join(_PII.sub(" ", _PATH_OR_URL.sub(" ", str(value or ""))) for value in values or [])
    output: list[str] = []
    budget = re.search(r"([0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万点]+)\s*(亿元|万元|万)", text)
    if budget:
        output.append("预算" + budget.group(1) + budget.group(2))
    markers = (
        (("不能停产", "不停产", "不可停产"), "不能停产"),
        (("没有DCS", "无DCS", "缺少DCS"), "当前没有DCS"),
        (("数据不完整", "数据采集不完整"), "现场数据不完整"),
        (("定位数据不完整", "部分车辆定位", "定位终端只有部分"), "车辆定位数据不完整"),
        (("不能联网", "不允许外网", "只能内网"), "网络接入受限"),
        (("换班窗口", "交接班窗口"), "施工窗口受限于换班时段"),
        (("半年", "六个月", "6个月"), "目标周期约半年"),
    )
    for aliases, label in markers:
        if any(alias in text for alias in aliases) and label not in output:
            output.append(label)
    return output[:5]


def _clean_list(values: Iterable[Any], *, limit: int = 5, item_limit: int = 96) -> list[str]:
    cleaned: list[str] = []
    for value in values or []:
        item = _clean(value, limit=item_limit)
        if item and item not in cleaned:
            cleaned.append(item)
        if len(cleaned) >= limit:
            break
    return cleaned


def _safe_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key)[:48]: _safe_nested(item) for key, item in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_safe_nested(item) for item in value[:16]]
    if isinstance(value, str):
        return _clean(value, limit=180) or ""
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return ""


def _safe_advisory_solution(value: Any) -> dict[str, Any]:
    data = value if isinstance(value, dict) else {}
    answer_type = str(data.get("answer_type") or "")
    allowed_types = {
        "PHASED_IMPLEMENTATION_PLAN", "TRANSPORT_DATA_REQUIREMENTS",
        "ASSET_REUSE_RETROFIT_REPLACE", "MINING_TRANSPORT_ADVISORY",
        "IMPLEMENTATION_ADVICE", "FOLLOW_UP_ADVISORY", "IMPLEMENTATION_PLAN",
    }
    if answer_type not in allowed_types:
        return {}

    def clean_obj_list(rows: Any, fields: tuple[str, ...], limit: int = 4) -> list[dict[str, Any]]:
        output = []
        for row in rows if isinstance(rows, (list, tuple)) else []:
            if not isinstance(row, dict):
                continue
            item: dict[str, Any] = {}
            for field in fields:
                if field == "items" or field in {"work_items", "entry_conditions", "risks", "acceptance"}:
                    item[field] = _clean_list(row.get(field) or [], limit=7, item_limit=120)
                else:
                    cleaned = _clean(row.get(field), limit=160)
                    if cleaned:
                        item[field] = cleaned
            if item:
                output.append(item)
            if len(output) >= limit:
                break
        return output

    safe: dict[str, Any] = {
        "answer_type": answer_type,
        "permission": "ADVISORY_ONLY",
        "direct_answer": _clean(data.get("direct_answer"), limit=300),
        "requires_site_validation": True,
    }
    if answer_type == "PHASED_IMPLEMENTATION_PLAN":
        safe["phases"] = clean_obj_list(
            data.get("phases"), ("name", "objective", "work_items", "entry_conditions", "risks", "acceptance"), 4,
        )
    elif answer_type == "TRANSPORT_DATA_REQUIREMENTS":
        safe["data_groups"] = clean_obj_list(data.get("data_groups"), ("priority", "items"), 4)
    elif answer_type == "MINING_TRANSPORT_ADVISORY":
        safe["advisory_actions"] = clean_obj_list(data.get("advisory_actions"), ("name", "work_items"), 3)
    elif answer_type == "ASSET_REUSE_RETROFIT_REPLACE":
        safe["asset_decision_criteria"] = clean_obj_list(
            data.get("asset_decision_criteria"), ("action", "criterion"), 3,
        )
    else:
        safe["implementation_strategy"] = clean_obj_list(
            data.get("implementation_strategy") or data.get("advisory_actions"),
            ("name", "work_items", "condition"), 4,
        )
        safe["phases"] = clean_obj_list(
            data.get("phases"), ("name", "objective", "work_items", "entry_conditions", "risks", "acceptance"), 4,
        )
        safe["acceptance_dimensions"] = _clean_list(data.get("acceptance_dimensions") or [], limit=8, item_limit=120)
        if isinstance(data.get("constraints_effect"), dict):
            safe["constraints_effect"] = _safe_nested(data["constraints_effect"])
    for key in ("scope_boundary", "next_question"):
        cleaned = _clean(data.get(key), limit=200)
        if cleaned:
            safe[key] = cleaned
    safe["risk_summary"] = _clean_list(data.get("risk_summary") or [], limit=5, item_limit=120)
    return safe


def build_safe_generation_payload(
    *, current_intent: str, sales_stage: str, problem_summary: str | None,
    constraints: Iterable[Any], grounded: bool, evidence_relation: str,
    directions: Iterable[Any], required_data: Iterable[Any], risks: Iterable[Any],
    next_action: str | None, grounded_findings: Iterable[Any] = (),
    advisory_solution: dict[str, Any] | None = None,
    grounded_claims: Iterable[dict[str, Any]] = (),
    request_metadata: dict[str, Any] | None = None,
    decision_envelope: dict[str, Any] | None = None,
    advisory_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return only explicitly permitted, short structured fields.

    No user utterance, session data, evidence body, source path, URL, or hidden
    prompt is accepted by this builder. PII-looking values are dropped whole.
    """
    compile_started = time.perf_counter()
    intent = str(current_intent or "OUT_OF_SCOPE").upper()
    if intent not in _ALLOWED_INTENTS:
        intent = "OUT_OF_SCOPE"
    stage = str(sales_stage or "FOLLOW_UP").upper()
    if stage not in _ALLOWED_STAGES:
        stage = "FOLLOW_UP"
    relation = str(evidence_relation or "BACKGROUND").upper()
    safe_grounding = bool(grounded and relation in {"DIRECT", "ENTERPRISE_DIRECT"} and stage != "ABSTAIN")
    # A summary request may carry a short projection of normalized requirement
    # slots (industry/stage/equipment/problem/goal). It is deliberately scoped
    # to HISTORY_SUMMARY; ordinary generation still accepts only the closed
    # problem vocabulary below.
    raw_problem = _clean(problem_summary, limit=220 if intent == "HISTORY_SUMMARY" else 80)
    problem = (raw_problem if intent == "HISTORY_SUMMARY" else
               raw_problem if raw_problem in _ALLOWED_PROBLEMS else None)
    allowed_directions = _clean_list(directions) if safe_grounding else []
    findings = _clean_list(grounded_findings, limit=3, item_limit=120) if safe_grounding else []
    topic = problem or {
        "ENTERPRISE_INTRODUCTION": "企业公开资料介绍",
        "PRODUCT_INTRODUCTION": "产品资料咨询",
        "CAPABILITY_INTRODUCTION": "能力方向介绍",
        "HISTORY_SUMMARY": "客户阶段总结",
    }.get(intent, "工业场景待确认")
    payload = {
        "current_intent": intent,
        "business_topic": topic,
        "sales_stage": stage,
        "decision": stage,
        "evidence_status": "GROUNDED" if safe_grounding else ("NO_EVIDENCE" if not grounded else "NOT_DIRECT"),
        "problem_summary": problem or "工业场景待确认",
        "confirmed_customer_constraints": _safe_customer_constraints(constraints),
        "grounded_findings": findings,
        "grounded_claims": _safe_grounded_claims(grounded_claims) if safe_grounding else [],
        "allowed_solution_directions": allowed_directions,
        "allowed_solution": {
            "recommendation_allowed": bool(stage == "RECOMMEND" and allowed_directions),
            "directions": allowed_directions if stage == "RECOMMEND" else [],
            "advisory": _safe_advisory_solution(advisory_solution),
        },
        "required_data": _clean_list(required_data),
        "risks": _clean_list(risks),
        "next_action": _clean(next_action, limit=160) or "补充现场信息后继续核验",
        "tone": "professional_warm",
    }
    from app.agent.response_spec import compile_response_spec
    payload["response_spec"] = compile_response_spec(
        payload, request_metadata=request_metadata,
        decision_envelope=decision_envelope, advisory_plan=advisory_plan,
    )
    payload["generation_metrics"] = {"contract_compile_ms": int((time.perf_counter() - compile_started) * 1000)}
    return sanitize_safe_generation_payload(payload)


def sanitize_safe_generation_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Re-apply the allowlist at the provider boundary, even for other callers."""
    safe: dict[str, Any] = {}
    for key in SAFE_GENERATION_FIELDS:
        value = payload.get(key)
        if key in {"confirmed_customer_constraints", "grounded_findings", "grounded_claims", "allowed_solution_directions", "required_data", "risks"}:
            if key == "confirmed_customer_constraints":
                safe[key] = _safe_customer_constraints(value if isinstance(value, (list, tuple)) else [])
            elif key == "grounded_claims":
                safe[key] = _safe_grounded_claims(value if isinstance(value, (list, tuple)) else [])
            else:
                safe[key] = _clean_list(value if isinstance(value, (list, tuple)) else [])
        elif key == "tone":
            safe[key] = "professional_warm"
        elif key == "current_intent":
            intent = str(value or "OUT_OF_SCOPE").upper()
            safe[key] = intent if intent in _ALLOWED_INTENTS else "OUT_OF_SCOPE"
        elif key == "sales_stage":
            stage = str(value or "FOLLOW_UP").upper()
            safe[key] = stage if stage in _ALLOWED_STAGES else "FOLLOW_UP"
        elif key == "decision":
            decision = str(value or payload.get("sales_stage") or "FOLLOW_UP").upper()
            safe[key] = decision if decision in _ALLOWED_STAGES else "FOLLOW_UP"
        elif key == "evidence_status":
            status = str(value or "NO_EVIDENCE").upper()
            safe[key] = status if status in {"GROUNDED", "NO_EVIDENCE", "NOT_DIRECT"} else "NO_EVIDENCE"
        elif key == "business_topic":
            topic = _clean(value, limit=96)
            safe[key] = topic if topic in _ALLOWED_PROBLEMS or topic in {
                "企业公开资料介绍", "产品资料咨询", "能力方向介绍", "客户阶段总结",
            } else "工业场景待确认"
        elif key == "allowed_solution":
            data = value if isinstance(value, dict) else {}
            dirs = _clean_list(data.get("directions") or [])
            safe[key] = {
                "recommendation_allowed": bool(data.get("recommendation_allowed")),
                "directions": dirs,
                "advisory": _safe_advisory_solution(data.get("advisory")),
            }
        elif key == "response_spec":
            safe[key] = _sanitize_response_spec(value)
        elif key == "generation_metrics":
            metrics = value if isinstance(value, dict) else {}
            safe[key] = {"contract_compile_ms": max(0, min(int(metrics.get("contract_compile_ms") or 0), 10000))}
        elif key == "problem_summary":
            limit = 220 if safe.get("current_intent") == "HISTORY_SUMMARY" else 80
            text = _clean(value, limit=limit)
            safe[key] = (text if text else "工业场景待确认") if safe.get("current_intent") == "HISTORY_SUMMARY" else (
                text if text in _ALLOWED_PROBLEMS else "工业场景待确认"
            )
        else:
            safe[key] = _clean(value, limit=160) or "工业场景待确认"
    if safe["sales_stage"] == "ABSTAIN":
        safe["allowed_solution_directions"] = []
        safe["grounded_findings"] = []
    directions = safe["allowed_solution_directions"]
    allow_recommendation = bool(
        safe["allowed_solution"].get("recommendation_allowed")
        and safe["decision"] == "RECOMMEND"
        and safe["evidence_status"] == "GROUNDED"
        and directions
    )
    safe["allowed_solution"] = {
        "recommendation_allowed": allow_recommendation,
        "directions": directions if allow_recommendation else [],
        "advisory": safe["allowed_solution"].get("advisory") or {},
    }
    if not safe.get("response_spec"):
        from app.agent.response_spec import compile_response_spec
        safe["response_spec"] = _sanitize_response_spec(compile_response_spec(safe))
    return safe


def _sanitize_response_spec(value: Any) -> dict[str, Any]:
    """Re-apply a closed field allowlist to the nested Layer 9 contract."""
    from app.agent.response_spec import compile_response_spec, validate_response_spec

    if not isinstance(value, dict):
        return {}

    def clean_text(item: Any, limit: int = 180) -> str:
        return _clean(item, limit=limit) or ""

    def clean_list(items: Any, limit: int = 16, item_limit: int = 160) -> list[str]:
        return _clean_list(items if isinstance(items, (tuple, list)) else [], limit=limit, item_limit=item_limit)

    request = value.get("current_user_request") if isinstance(value.get("current_user_request"), dict) else {}
    decision = value.get("decision") if isinstance(value.get("decision"), dict) else {}
    direct = value.get("direct_answer_semantics") if isinstance(value.get("direct_answer_semantics"), dict) else {}
    solution = value.get("approved_solution") if isinstance(value.get("approved_solution"), dict) else {}
    question = value.get("next_question") if isinstance(value.get("next_question"), dict) else {}
    allowed_decision = str(decision.get("decision_type") or decision.get("type") or "FOLLOW_UP").upper()
    if allowed_decision not in _ALLOWED_STAGES:
        allowed_decision = "FOLLOW_UP"
    formal_allowed = bool(decision.get("formal_recommendation_allowed") and allowed_decision == "RECOMMEND")
    advisory_allowed = bool(decision.get("advisory_allowed") and allowed_decision in {"FOLLOW_UP", "RECOMMEND"})
    solution_allowed = formal_allowed or advisory_allowed
    advisory = _safe_advisory_solution((solution.get("advisory") or direct.get("structured") or {}))
    answer_type = str(request.get("answer_type") or "")
    direct_answer_limit = 1600 if answer_type == "ENTERPRISE_INTRO" else 1200
    output = {
        "response_spec_version": "1.0",
        "response_spec_id": clean_text(value.get("response_spec_id"), 32) or "rsp-safe-default",
        "current_user_request": {
            "intent": str(request.get("intent") or "OUT_OF_SCOPE")[:64],
            "request_id": clean_text(request.get("request_id"), 64),
            "raw_user_query": "",
            "normalized_user_request": clean_text(request.get("normalized_user_request"), 120),
            "dialog_act": clean_text(request.get("dialog_act"), 64),
            "topic": clean_text(request.get("topic"), 96),
            "active_solution_scope": clean_text(request.get("active_solution_scope"), 96),
            "answer_type": clean_text(request.get("answer_type"), 64),
            # Preserve the current-turn relevance contract across the provider
            # boundary. Dropping these anchors silently disabled the final
            # ResponseController check for every production response.
            "semantic_anchors": clean_list(request.get("semantic_anchors"), limit=8, item_limit=40),
            "request_features": {
                str(key)[:64]: bool(value)
                for key, value in (request.get("request_features") or {}).items()
                if isinstance(key, str) and isinstance(value, bool)
            },
        },
        "decision": {
            "decision_type": allowed_decision,
            "type": allowed_decision,
            "authorization_scope": clean_text(decision.get("authorization_scope"), 40),
            "formal_recommendation_allowed": formal_allowed,
            "advisory_allowed": advisory_allowed,
        },
        "direct_answer_semantics": {
            "semantic_code": clean_text(direct.get("semantic_code"), 64),
            "answer": clean_text(direct.get("answer"), direct_answer_limit),
            "structured": advisory,
        },
        "must_cover": [],
        "response_goals": [str(goal)[:64] for goal in value.get("response_goals", []) if isinstance(goal, str)][:24],
        "audience": str(value.get("audience") or "CUSTOMER").upper() if str(value.get("audience") or "CUSTOMER").upper() in {"CUSTOMER", "EXECUTIVE", "TECHNICAL", "INTERNAL_DEMO"} else "CUSTOMER",
        "explicit_response_requirements": [item for item in clean_list(value.get("explicit_response_requirements"), limit=16, item_limit=48) if item in {"BUDGET", "NON_STOP", "TIME_TARGET", "PENDING_DATA", "PHASE_ONE", "FUTURE_DIRECTION", "NEXT_DECISION", "WORK_WINDOW", "POSITIONING_COVERAGE", "RISK", "ACCEPTANCE", "COMMERCIAL_NEXT_STEP", "MEDIA_COVERAGE"}],
        "summary_state": _sanitize_summary_state(value.get("summary_state")),
        "conversation_stage": clean_text(value.get("conversation_stage") or "DISCOVERY", 48),
        "turn_objective": clean_text(value.get("turn_objective") or "ANSWER_CURRENT_REQUEST", 72),
        "closure_status": clean_text(value.get("closure_status") or "IN_PROGRESS", 32),
        "remaining_blockers": clean_list(value.get("remaining_blockers"), limit=8, item_limit=120),
        "remaining_non_blockers": clean_list(value.get("remaining_non_blockers"), limit=12, item_limit=120),
        "should_ask_question": bool(value.get("should_ask_question", bool(question.get("question")))),
        "session_summary_requirements": clean_list(value.get("session_summary_requirements"), limit=16, item_limit=80),
        "grounded_claims": [],
        "approved_solution": {
            "directions": clean_list(solution.get("directions"), limit=5, item_limit=96) if allowed_decision == "RECOMMEND" else [],
            "advisory": advisory if solution_allowed else {},
            "problem_judgement": clean_text(solution.get("problem_judgement"), 160),
            "business_objective": clean_text(solution.get("business_objective"), 120),
            "solution_directions": clean_list(solution.get("solution_directions"), limit=5, item_limit=96) if solution_allowed else [],
            "implementation_steps": clean_list(solution.get("implementation_steps"), limit=8, item_limit=120) if solution_allowed else [],
            "required_data": clean_list(solution.get("required_data"), limit=8, item_limit=96),
            "risks": clean_list(solution.get("risks"), limit=6, item_limit=96),
            "phases": _safe_nested(solution.get("phases")) if solution_allowed and isinstance(solution.get("phases"), list) else [],
            "implementation_strategy": _safe_nested(solution.get("implementation_strategy")) if solution_allowed and isinstance(solution.get("implementation_strategy"), (dict, list)) else [],
            "acceptance_dimensions": clean_list(solution.get("acceptance_dimensions"), limit=8, item_limit=96) if solution_allowed else [],
            "alternatives": _safe_nested(solution.get("alternatives")) if solution_allowed and isinstance(solution.get("alternatives"), (dict, list)) else [],
            "deferred_options": _safe_nested(solution.get("deferred_options")) if solution_allowed and isinstance(solution.get("deferred_options"), (dict, list)) else [],
            "next_action": clean_text(solution.get("next_action"), 180),
            "constraints_effect": _safe_nested(solution.get("constraints_effect")) if solution_allowed and isinstance(solution.get("constraints_effect"), dict) else {},
            "scope_priority": _safe_nested(solution.get("scope_priority")) if solution_allowed and isinstance(solution.get("scope_priority"), (str, dict, list)) else {},
            "future_options": _safe_nested(solution.get("future_options")) if solution_allowed and isinstance(solution.get("future_options"), (dict, list)) else [],
            "active_scope_advisory": _safe_nested(solution.get("active_scope_advisory")) if solution_allowed and isinstance(solution.get("active_scope_advisory"), dict) else {},
            # Keep the approved boundary available to both LOCAL and cloud
            # renderers; omitting it here made the semantic fallback fail the
            # very boundary obligation compiled from the same ResponseSpec.
            "scope_boundary": clean_text(solution.get("scope_boundary") or advisory.get("scope_boundary"), 240),
        },
        "confirmed_constraints": clean_list(value.get("confirmed_constraints"), limit=5, item_limit=96),
        "relevant_context": clean_list(value.get("relevant_context"), limit=8, item_limit=120),
        "suppressed_context": clean_list(value.get("suppressed_context"), limit=8, item_limit=120),
        "unknowns": clean_list(value.get("unknowns"), limit=12, item_limit=120),
        "forbidden_claims": clean_list(value.get("forbidden_claims"), limit=8, item_limit=120),
        "next_question": {
            "question": clean_text(question.get("question"), 160),
            "priority": str(question.get("priority") or "NONE") if question.get("priority") in {"HIGH", "NONE", "NORMAL"} else "NONE",
        },
        "response_policy": {
            "persona_goal": clean_text((value.get("response_policy") or {}).get("persona_goal") or "PROFESSIONAL_SALES_ENGINEER", 48),
            "relationship_goal": clean_text((value.get("response_policy") or {}).get("relationship_goal") or "BUILD_TRUST", 48),
            "interaction_goal": clean_text((value.get("response_policy") or {}).get("interaction_goal") or "ANSWER_CURRENT_REQUEST", 48),
            "answer_first": True,
            "must_answer_current_turn": bool((value.get("response_policy") or {}).get("must_answer_current_turn", True)),
            "max_followup_questions": 1,
            "avoid_repetition": True,
            "customer_facing": True,
            "max_length": 2200 if answer_type == "PHASED_PLAN" else 2400 if answer_type == "SUMMARY" and str(value.get("audience") or "").upper() == "EXECUTIVE" else 1600 if answer_type == "ENTERPRISE_INTRO" else 1200,
            "tone": "professional_warm",
            "recent_opening_phrases": clean_list((value.get("response_policy") or {}).get("recent_opening_phrases"), limit=3, item_limit=24),
            "recent_transition_phrases": clean_list((value.get("response_policy") or {}).get("recent_transition_phrases"), limit=3, item_limit=24),
            "recent_closing_phrases": clean_list((value.get("response_policy") or {}).get("recent_closing_phrases"), limit=3, item_limit=24),
            "allow_internal_terms": False,
            "allow_evidence_detail": False,
            "first_turn": bool((value.get("response_policy") or {}).get("first_turn", False)),
            "require_boundary_statement": bool((value.get("response_policy") or {}).get("require_boundary_statement", False)),
            "require_next_action": bool((value.get("response_policy") or {}).get("require_next_action", False)),
        },
    }
    for claim in value.get("grounded_claims") or []:
        if isinstance(claim, dict) and len(output["grounded_claims"]) < 5:
            text = clean_text(claim.get("claim_text") or claim.get("text"), 120)
            if text and claim.get("evidence_relation") in {"DIRECT", "ENTERPRISE_DIRECT"}:
                output["grounded_claims"].append({
                    "claim_id": clean_text(claim.get("claim_id"), 12),
                    "claim_text": text,
                    "claim_type": clean_text(claim.get("claim_type"), 48),
                    "evidence_relation": str(claim.get("evidence_relation")),
                    "evidence_source_ref": clean_text(claim.get("evidence_source_ref"), 96),
                    "source_organization": clean_text(claim.get("source_organization"), 96),
                    "review_status": clean_text(claim.get("review_status"), 40),
                    "allowed_usage": clean_text(claim.get("allowed_usage"), 48),
                    "source_ids": clean_list(claim.get("source_ids"), limit=4, item_limit=120),
                    "support_status": clean_text(claim.get("support_status"), 24),
                    "scope": clean_text(claim.get("scope"), 160),
                    "validity": clean_text(claim.get("validity"), 160),
                })
    for req in value.get("must_cover") or []:
        if isinstance(req, dict) and len(output["must_cover"]) < 16:
            markers = clean_list(req.get("match_any"), limit=16, item_limit=80)
            groups = [
                clean_list(group, limit=8, item_limit=80)
                for group in req.get("match_groups", [])[:8]
                if isinstance(group, (tuple, list))
            ]
            groups = [group for group in groups if group]
            requirement_id = clean_text(req.get("requirement_id"), 72)
            if requirement_id and (markers or groups):
                output["must_cover"].append({
                    "requirement_id": requirement_id,
                    "description": clean_text(req.get("description"), 96),
                    "match_any": markers,
                    "response_goal": clean_text(req.get("response_goal"), 64),
                    "match_groups": groups,
                })
    # If a provider or caller supplied a partial/malformed spec, reconstruct the
    # requirement list from already-safe context rather than trusting it.
    # `output` has already crossed the closed-field sanitizer above. Recompiling
    # it here used to discard Layer 9's compiled direct-answer semantics (for
    # example a long grounded enterprise introduction or a current constraint
    # acknowledgement) because the original compiler metadata is intentionally
    # not present at this boundary. Preserve the validated, sanitized contract;
    # reconstruct only malformed caller-supplied specs below.
    if not validate_response_spec(output):
        return output
    else:
        return compile_response_spec({
            "current_intent": output["current_user_request"]["intent"],
            "business_topic": output["current_user_request"]["topic"],
            "decision": output["decision"]["type"],
            "sales_stage": output["decision"]["type"],
            "allowed_solution": output["approved_solution"],
            "grounded_claims": output["grounded_claims"],
            "grounded_findings": [x["claim_text"] for x in output["grounded_claims"]],
            "evidence_status": "GROUNDED" if output["grounded_claims"] else "NO_EVIDENCE",
            "confirmed_customer_constraints": output["confirmed_constraints"],
            "required_data": output["unknowns"],
            "risks": [],
            "next_action": output["next_question"]["question"],
        }, answer_type=output["current_user_request"]["answer_type"], topic=output["current_user_request"]["topic"])
    return output


def _sanitize_summary_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    allowed_fact_keys = {
        "vehicle_positioning_coverage", "terminal_compatibility", "ledger_status",
        "dcs_status", "daytime_power_constraint", "implementation_window",
    }
    site_facts = value.get("site_facts") if isinstance(value.get("site_facts"), dict) else {}
    allowed_customer_fields = {
        "fleet_total", "positioning_terminals_installed", "stable_positioning_vehicles",
        "intermittent_positioning_vehicles", "vehicles_without_terminals", "stable_positioning_share",
        "terminal_a_count", "terminal_a_protocol", "terminal_a_stable_count", "terminal_a_intermittent_count",
        "terminal_b_count", "terminal_b_protocol", "terminal_b_intermittent_count",
        "transport_routes", "loading_points", "unloading_points", "sample_daily_transport_tasks",
        "traceable_sample_tasks", "traceability_sample_rate", "sample_average_queue_minutes",
        "estimated_main_road_network_coverage", "weak_coverage_sections", "budget_cap_cny",
        "budget_data_governance_cny", "budget_terminal_network_cny", "budget_pilot_software_cny",
        "budget_integration_training_cny", "budget_risk_reserve_cny", "target_months",
        "production_shutdown_allowed", "daytime_power_off_maintenance_allowed",
        "approved_shift_window_minutes", "advance_approval_required",
        "proposed_traceability_target", "proposed_positioning_effective_target",
    }
    raw_customer_facts = value.get("customer_facts") if isinstance(value.get("customer_facts"), dict) else {}
    customer_facts: dict[str, dict[str, Any]] = {}
    for key, row in raw_customer_facts.items():
        if str(key) not in allowed_customer_fields or not isinstance(row, dict):
            continue
        fact_value = row.get("value")
        if not isinstance(fact_value, (str, int, float, bool)):
            continue
        customer_facts[str(key)] = {
            "value": fact_value if isinstance(fact_value, (int, float, bool)) else _clean(fact_value, limit=120),
            "unit": _clean(row.get("unit"), limit=24),
            "source_turn": int(row["source_turn"]) if str(row.get("source_turn", "")).isdigit() else None,
            "source_kind": _clean(row.get("source_kind"), limit=40),
            "confirmation_status": _clean(row.get("confirmation_status"), limit=48),
        }
    return {
        "constraints": _clean_list(value.get("constraints"), limit=10, item_limit=120),
        "site_facts": {
            str(key): _clean(item, limit=140)
            for key, item in site_facts.items()
            if str(key) in allowed_fact_keys and item
        },
        "customer_facts": customer_facts,
        "pending_data": _clean_list(value.get("pending_data"), limit=10, item_limit=120),
        "active_solution_scope": _clean(value.get("active_solution_scope"), limit=96),
        "problem_summary": _clean(value.get("problem_summary"), limit=240),
        "approved_direction": _clean(value.get("approved_direction"), limit=180),
        "next_decision_point": _clean(value.get("next_decision_point"), limit=180),
        "commercial_next_step": _safe_nested(value.get("commercial_next_step")) if isinstance(value.get("commercial_next_step"), (dict, list)) else {},
        "schedule_adjustment": _safe_nested(value.get("schedule_adjustment")) if isinstance(value.get("schedule_adjustment"), dict) else {},
        "risks": _clean_list(value.get("risks"), limit=8, item_limit=120),
        "acceptance_dimensions": _clean_list(value.get("acceptance_dimensions"), limit=8, item_limit=120),
        "future_direction": _clean_list(value.get("future_direction"), limit=6, item_limit=120),
    }


def _safe_grounded_claims(values: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for item in values or []:
        if not isinstance(item, dict) or item.get("evidence_relation") not in {"DIRECT", "ENTERPRISE_DIRECT"}:
            continue
        text = _clean(item.get("claim_text") or item.get("text"), limit=120)
        if not text:
            continue
        output.append({
            "claim_id": _clean(item.get("claim_id"), limit=12) or f"C{len(output) + 1:02d}",
            "claim_text": text,
            "claim_type": _clean(item.get("claim_type"), limit=48) or "INDUSTRY_REFERENCE",
            "evidence_relation": str(item.get("evidence_relation")),
            "evidence_source_ref": _clean(item.get("evidence_source_ref"), limit=96) or "approved-evidence",
            "source_organization": _clean(item.get("source_organization"), limit=96) or "",
            "review_status": _clean(item.get("review_status"), limit=40) or "approved",
            "allowed_usage": _clean(item.get("allowed_usage"), limit=48) or "SUPPORT_DIRECTION",
            "source_ids": _clean_list(item.get("source_ids") or [], limit=4, item_limit=120),
            "support_status": _clean(item.get("support_status"), limit=24) or "SUPPORTED",
            "scope": _clean(item.get("scope"), limit=160) or "",
            "validity": _clean(item.get("validity"), limit=160) or "",
        })
        if len(output) >= 5:
            break
    return output
