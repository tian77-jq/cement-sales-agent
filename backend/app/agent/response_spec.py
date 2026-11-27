"""Versioned Layer 9 contract shared by LOCAL and cloud expression renderers.

The spec is a sanitized answer task, not a second agent or decision authority.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class ResponseRequirement:
    requirement_id: str
    description: str
    match_any: tuple[str, ...] = ()
    response_goal: str = ""
    match_groups: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class ResponseSpec:
    response_spec_version: str
    response_spec_id: str
    current_user_request: dict[str, Any]
    decision: dict[str, Any]
    direct_answer_semantics: dict[str, Any]
    response_goals: tuple[str, ...]
    must_cover: tuple[ResponseRequirement, ...]
    grounded_claims: tuple[dict[str, Any], ...]
    approved_solution: dict[str, Any]
    confirmed_constraints: tuple[str, ...]
    relevant_context: tuple[str, ...]
    suppressed_context: tuple[str, ...]
    unknowns: tuple[str, ...]
    forbidden_claims: tuple[str, ...]
    next_question: dict[str, str]
    response_policy: dict[str, Any] = field(default_factory=dict)
    audience: str = "CUSTOMER"
    explicit_response_requirements: tuple[str, ...] = ()
    summary_state: dict[str, Any] = field(default_factory=dict)
    conversation_stage: str = "DISCOVERY"
    turn_objective: str = "ANSWER_CURRENT_REQUEST"
    closure_status: str = "IN_PROGRESS"
    remaining_blockers: tuple[str, ...] = ()
    remaining_non_blockers: tuple[str, ...] = ()
    should_ask_question: bool = True
    session_summary_requirements: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FORBIDDEN = (
    "UNVERIFIED_PRODUCT", "UNVERIFIED_CASE", "EXACT_ROI",
    "GUARANTEED_IMPROVEMENT", "EXACT_PRICE", "EXACT_PROJECT_COST",
    "UNVERIFIED_IMPLEMENTATION_PERIOD", "INTERNAL_NON_PUBLIC_DATA",
    "UNSUPPORTED_NUMERIC_CLAIM",
)
_ANSWER_TYPE_MAP = {
    "PHASED_IMPLEMENTATION_PLAN": "PHASED_PLAN",
    "TRANSPORT_DATA_REQUIREMENTS": "DATA_REQUIREMENT",
    "DATA_REQUIREMENTS": "DATA_REQUIREMENT",
    "ASSET_REUSE_RETROFIT_REPLACE": "YES_NO_ADVISORY",
    "DIRECT_ANSWER": "FACTUAL_ANSWER",
    "ADVISORY": "FOLLOW_UP_ADVISORY",
    "ENTERPRISE_INTRODUCTION": "ENTERPRISE_INTRO",
    "ENTERPRISE_BUSINESS_OVERVIEW": "ENTERPRISE_INTRO",
    "PRODUCT_BOUNDARY": "PRODUCT_INFO",
    "SYSTEM_META": "META_RESPONSE",
    "MODEL_INFO_QUERY": "META_RESPONSE",
    "HISTORY_SUMMARY": "SUMMARY",
    "CLARIFY": "CLARIFICATION",
    "IMPLEMENTATION_PLAN": "IMPLEMENTATION_ADVICE",
}
_KNOWN_ANSWER_TYPES = {
    "FACTUAL_ANSWER", "YES_NO_ADVISORY", "PHASED_PLAN", "DATA_REQUIREMENT",
    "IMPLEMENTATION_ADVICE", "COMPARISON", "ENTERPRISE_INTRO", "PRODUCT_INFO",
    "CAPABILITY_INFO", "SUMMARY", "CLARIFICATION", "FOLLOW_UP_ADVISORY", "INFORM_ACK", "META_RESPONSE",
}
_RESPONSE_GOALS = {
    "DIRECT_ANSWER", "FACTUAL_EXPLANATION", "PROBLEM_JUDGEMENT", "CAUSE_EXPLANATION",
    "PHASED_PLAN", "CURRENT_PHASE", "FUTURE_ROADMAP", "DATA_REQUIREMENT", "CORE_DATA",
    "OPTIONAL_DATA", "IMPLEMENTATION_STRATEGY", "NON_STOP_IMPLEMENTATION", "BUDGET_SCOPE",
    "SCOPE_PRIORITIZATION", "RISK_ANALYSIS", "ACCEPTANCE_CRITERIA", "FEASIBILITY_BOUNDARY", "BOUNDARY_STATEMENT",
    "PRODUCT_BOUNDARY", "CAPABILITY_BOUNDARY", "ALTERNATIVES", "SUMMARY", "NEXT_ACTION",
    "CLARIFICATION", "ENTERPRISE_FACTS", "META_RUNTIME_INFO", "INFORM_ACKNOWLEDGEMENT",
    "SCHEDULE_ADJUSTMENT", "PHASE_IMPACT", "BUSINESS_FOLLOW_UP", "MEDIA_COVERAGE",
}


def compile_response_spec(
    safe_context: dict[str, Any], *, answer_type: str = "", topic: str = "",
    request_metadata: dict[str, Any] | None = None,
    decision_envelope: dict[str, Any] | None = None,
    advisory_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile policy-bounded solution state into one explicit answer task."""
    context = safe_context or {}
    metadata = request_metadata or {}
    plan = advisory_plan or {}
    solution_context = context.get("allowed_solution") or {}
    direct = plan.get("direct_answer") or solution_context.get("advisory") or {}
    decision_type = str((decision_envelope or {}).get("decision_type") or context.get("decision") or "FOLLOW_UP").upper()
    if decision_type not in {"CLARIFY", "FOLLOW_UP", "RECOMMEND", "ABSTAIN"}:
        decision_type = "FOLLOW_UP"
    raw_type = str(answer_type or plan.get("requested_answer_type") or metadata.get("requested_answer_type") or direct.get("answer_type") or "")
    intent = str(metadata.get("current_intent") or context.get("current_intent") or "OUT_OF_SCOPE").upper()
    dialog_act = str(metadata.get("dialog_act") or "").upper()
    if dialog_act == "REQUEST_SUMMARY" or intent == "HISTORY_SUMMARY":
        # The current request owns the response shape; an older advisory plan's
        # requested_answer_type must not turn an executive recap into a plan FAQ.
        raw_type = "HISTORY_SUMMARY"
    current_update_summary = _text(metadata.get("current_update_summary"), 220)
    canonical_type = _canonical_answer_type(raw_type, intent, dialog_act)
    constraints = _unique(context.get("confirmed_customer_constraints") or [])
    request_features = dict(metadata.get("request_features") if isinstance(metadata.get("request_features"), dict) else {})
    explicit_requirements = _unique(metadata.get("explicit_response_requirements") or [])
    summary_state = _safe_summary_state(metadata.get("summary_state")) if canonical_type == "SUMMARY" else {}
    audience = str(metadata.get("audience") or ("EXECUTIVE" if canonical_type == "SUMMARY" and request_features.get("asks_executive_summary") else "CUSTOMER")).upper()
    if audience not in {"CUSTOMER", "EXECUTIVE", "TECHNICAL", "INTERNAL_DEMO"}:
        audience = "CUSTOMER"
    # A correction without a new question is an information update, not a
    # replay of the previous advisory task. Explicit planning predicates still
    # keep their requested answer shape.
    if current_update_summary and dialog_act == "INFORM":
        canonical_type = "INFORM_ACK"
    elif current_update_summary and dialog_act in {"CORRECTION", "QUESTION"} and not _has_request_predicate(request_features):
        canonical_type = "INFORM_ACK"
    elif dialog_act == "CORRECTION" and not _has_request_predicate(request_features):
        canonical_type = "INFORM_ACK"
    summary_context = _text(context.get("problem_summary"), 220) if canonical_type == "SUMMARY" else ""
    relevant = _relevant_constraints(canonical_type, constraints, request_features)
    current_topic = str(metadata.get("current_turn_topic") or topic or "")
    if not current_topic.startswith("ENTERPRISE") and intent not in {"ENTERPRISE_INTRODUCTION", "PRODUCT_INTRODUCTION", "COMMERCIAL_CONSULTATION"}:
        relevant.extend(_strings(metadata.get("relevant_site_facts") or [], 6))
    relevant = _unique(relevant)
    # Evidence claims are selected only for answer forms that ask for facts.
    # Advisory implementation turns use the approved Layer 8 plan and must not
    # inherit incidental retrieval chunks as mandatory customer-facing claims.
    claims_requested = canonical_type in {"ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO"} or (
        canonical_type == "FACTUAL_ANSWER" and intent in {"INDUSTRY_QA", "ENTERPRISE_PRACTICE_QUERY"}
    ) or (canonical_type == "FACTUAL_ANSWER" and intent == "UNKNOWN_FACT_REQUEST")
    claims = _compile_claims(
        context,
        active_scope=str(metadata.get("active_solution_scope") or ""),
        request_features=request_features,
        current_topic=str(metadata.get("current_turn_topic") or topic or ""),
    ) if claims_requested else ()
    if canonical_type == "INFORM_ACK":
        claims = ()
    safe_decision = {
        "decision_type": decision_type,
        "authorization_scope": str((decision_envelope or {}).get("authorization_scope") or _authorization_scope(decision_type)),
        "formal_recommendation_allowed": bool((decision_envelope or {}).get("formal_recommendation_allowed", decision_type == "RECOMMEND" and solution_context.get("recommendation_allowed"))),
        "advisory_allowed": bool((decision_envelope or {}).get("advisory_allowed", decision_type == "FOLLOW_UP")),
    }
    # A malformed upstream envelope cannot increase authority in the projection.
    if safe_decision["decision_type"] != "RECOMMEND":
        safe_decision["formal_recommendation_allowed"] = False
    if safe_decision["decision_type"] not in {"FOLLOW_UP", "RECOMMEND"}:
        safe_decision["advisory_allowed"] = False
    approved = _approved_solution(plan, direct, safe_decision, solution_context, canonical_type)
    plan_semantics = plan.get("direct_answer_semantics") or {}
    semantic_code = plan_semantics.get("semantic_code") if isinstance(plan_semantics, dict) else plan_semantics
    semantic_answer = plan_semantics.get("answer") if isinstance(plan_semantics, dict) else ""
    budget_integrity_failed = canonical_type == "SUMMARY" and summary_state.get("budget_integrity_status") == "BUDGET_INTEGRITY_FAILED"
    if canonical_type == "SUMMARY" and summary_context:
        semantic_code = "COMPACT_SESSION_FACT_SUMMARY"
        semantic_answer = summary_context
    if budget_integrity_failed:
        safe_decision.update({
            "decision_type": "ABSTAIN", "authorization_scope": "ABSTAIN",
            "formal_recommendation_allowed": False, "advisory_allowed": False,
        })
        semantic_code = "BUDGET_INTEGRITY_BLOCK"
        semantic_answer = "预算分项合计与预算上限存在冲突，先核对金额口径再生成领导摘要。"
        approved = {}
        question = ""
    question = _text(plan.get("next_action") or context.get("next_action"), 180)
    if question and not question.endswith(("?", "？")):
        # Do not invent a question from an action statement.
        question = ""
    if canonical_type in {"PHASED_PLAN", "IMPLEMENTATION_ADVICE", "FOLLOW_UP_ADVISORY"}:
        if canonical_type == "PHASED_PLAN" and any("预算" in item or "投入" in item for item in relevant):
            request_features["asks_budget_scope"] = True
        if canonical_type == "PHASED_PLAN" and _has_approved_continuity_strategy(approved) and any(
            marker in item for item in relevant for marker in ("不能停产", "不停产", "不影响生产", "生产连续")
        ):
            request_features["asks_non_stop_implementation"] = True
        if canonical_type == "PHASED_PLAN" and any(
            marker in item for item in relevant for marker in ("半年", "六个月", "6个月")
        ):
            request_features["asks_feasibility"] = True
    response_goals = compile_response_goals(
        canonical_type, intent, dialog_act, request_features, approved, safe_decision,
        has_grounded_claims=bool(claims),
    )
    coverage_direct = dict(direct)
    coverage_direct["direct_answer"] = current_update_summary if canonical_type == "INFORM_ACK" and current_update_summary else (
        summary_context if canonical_type == "SUMMARY" and summary_context else (
        direct.get("direct_answer") or direct.get("answer") or semantic_answer or plan.get("problem_judgement") or ""
        )
    )
    coverage_direct["scope_boundary"] = direct.get("scope_boundary") or plan.get("scope_boundary") or ""
    if canonical_type == "SUMMARY":
        coverage_direct["summary_state"] = summary_state
    must_cover = _compile_goal_obligations(
        response_goals, canonical_type, coverage_direct, approved, claims, relevant, question,
        safe_decision, request_features, _strings(metadata.get("current_request_anchors") or [], 8),
    )
    if budget_integrity_failed:
        response_goals = ["DIRECT_ANSWER"]
        must_cover = (ResponseRequirement(
            "BUDGET_INTEGRITY_BLOCK", "预算冲突时必须停止生成摘要", ("预算分项合计与预算上限存在冲突",), "DIRECT_ANSWER",
        ),)
    must_cover = _add_explicit_requirements(must_cover, explicit_requirements, summary_state)
    result = ResponseSpec(
        response_spec_version="1.0",
        # Keep opaque IDs outside phone-number-shaped digit runs so the safe
        # payload's PII detector cannot randomly redact a legitimate ID.
        response_spec_id="rsp-" + uuid4().hex[:12].translate(str.maketrans("0123456789", "abcdefghij")),
        current_user_request={
            "request_id": _text(metadata.get("request_id"), 64),
            "raw_user_query": "",  # raw customer wording remains in Customer Understanding.
            "normalized_user_request": _text(metadata.get("normalized_user_request"), 120) or _answer_label(canonical_type),
            "intent": intent,
            "dialog_act": _text(metadata.get("dialog_act"), 64),
            "topic": _text(topic or metadata.get("current_turn_topic") or context.get("business_topic"), 96) or "工业咨询",
            "active_solution_scope": _text(metadata.get("active_solution_scope"), 96),
            "answer_type": canonical_type,
            "semantic_anchors": _strings(metadata.get("current_request_anchors") or [], 8),
            "request_features": {str(k): bool(v) for k, v in request_features.items() if isinstance(v, bool) and str(k)[:64]},
        },
        decision=safe_decision,
        direct_answer_semantics={
            "semantic_code": _text(semantic_code, 64) or _direct_semantic_code(canonical_type),
            "answer": _text(
                current_update_summary if canonical_type == "INFORM_ACK" and current_update_summary else
                summary_context if canonical_type == "SUMMARY" and summary_context else
                (direct.get("direct_answer") or direct.get("answer") or semantic_answer or plan.get("problem_judgement")),
                1600 if canonical_type == "ENTERPRISE_INTRO" else 1200,
            ),
            "structured": {"summary_context": summary_context} if canonical_type == "SUMMARY" and summary_context else _safe_json_value(direct),
        },
        response_goals=tuple(response_goals),
        must_cover=must_cover,
        grounded_claims=claims,
        approved_solution=approved,
        confirmed_constraints=tuple(constraints[:8]),
        relevant_context=tuple(relevant[:8]),
        suppressed_context=tuple(x for x in constraints if x not in relevant)[:8],
        unknowns=tuple(_selected_unknowns(canonical_type, plan, direct, context)),
        forbidden_claims=_FORBIDDEN,
        next_question={"question": question, "priority": "HIGH" if question else "NONE"},
        response_policy={
            "persona_goal": "PROFESSIONAL_SALES_ENGINEER",
            "relationship_goal": "BUILD_TRUST",
            "interaction_goal": "ADVANCE_PROJECT" if canonical_type not in {"META_RESPONSE", "SUMMARY", "FACTUAL_ANSWER"} else "ANSWER_CURRENT_REQUEST",
            "answer_first": True,
            "must_answer_current_turn": canonical_type != "CLARIFICATION",
            "max_followup_questions": 1,
            "avoid_repetition": True,
            "customer_facing": True,
            # A full phased plan has several required sections; ordinary turns
            # stay concise while that answer type gets a bounded larger budget.
            "max_length": 2200 if canonical_type == "PHASED_PLAN" else 2400 if canonical_type == "SUMMARY" and audience == "EXECUTIVE" else 1600 if canonical_type == "ENTERPRISE_INTRO" else 1200,
            "tone": "professional_warm",
            "recent_opening_phrases": _unique((metadata.get("recent_expression_memory") or {}).get("recent_opening_phrases") or [])[:3],
            "recent_transition_phrases": _unique((metadata.get("recent_expression_memory") or {}).get("recent_transition_phrases") or [])[:3],
            "recent_closing_phrases": _unique((metadata.get("recent_expression_memory") or {}).get("recent_closing_phrases") or [])[:3],
            "allow_internal_terms": False,
            "allow_evidence_detail": False,
            "first_turn": bool(metadata.get("first_turn")),
            "require_boundary_statement": decision_type in {"FOLLOW_UP", "ABSTAIN"} and intent != "SECURITY_REQUEST",
            "require_next_action": canonical_type not in {"META_RESPONSE", "SUMMARY"},
        },
        audience=audience,
        explicit_response_requirements=tuple(explicit_requirements[:12]),
        summary_state=summary_state,
        conversation_stage=_text(metadata.get("conversation_stage") or "DISCOVERY", 48),
        turn_objective=_text(metadata.get("turn_objective") or "ANSWER_CURRENT_REQUEST", 72),
        closure_status=_text(metadata.get("closure_status") or "IN_PROGRESS", 32),
        remaining_blockers=tuple(_unique(metadata.get("remaining_blockers") or [])[:8]),
        remaining_non_blockers=tuple(_unique(metadata.get("remaining_non_blockers") or [])[:12]),
        should_ask_question=bool(metadata.get("should_ask_question", bool(question))),
        session_summary_requirements=tuple(_unique(metadata.get("session_summary_requirements") or [])[:16]),
    )
    return result.to_dict()


def validate_response_spec(spec: dict[str, Any]) -> list[str]:
    required = {
        "response_spec_version", "response_spec_id", "current_user_request", "decision", "response_goals",
        "direct_answer_semantics", "must_cover", "grounded_claims", "approved_solution",
        "confirmed_constraints", "relevant_context", "suppressed_context", "unknowns",
        "forbidden_claims", "next_question", "response_policy",
    }
    errors = [f"MISSING:{key}" for key in sorted(required - set(spec or {}))]
    if not isinstance(spec, dict):
        return ["RESPONSE_SPEC_INVALID"]
    request = spec.get("current_user_request") or {}
    decision = spec.get("decision") or {}
    if spec.get("response_spec_version") != "1.0":
        errors.append("UNSUPPORTED_RESPONSE_SPEC_VERSION")
    if not spec.get("response_spec_id"):
        errors.append("MISSING_RESPONSE_SPEC_ID")
    if request.get("answer_type") not in _KNOWN_ANSWER_TYPES:
        errors.append("UNKNOWN_ANSWER_TYPE")
    if decision.get("decision_type") not in {"CLARIFY", "FOLLOW_UP", "RECOMMEND", "ABSTAIN"}:
        errors.append("UNKNOWN_DECISION")
    if decision.get("formal_recommendation_allowed") and decision.get("decision_type") != "RECOMMEND":
        errors.append("RECOMMENDATION_DECISION_MISMATCH")
    if decision.get("authorization_scope") == "ADVISORY" and decision.get("formal_recommendation_allowed"):
        errors.append("ADVISORY_RECOMMENDATION_MISMATCH")
    if spec.get("audience", "CUSTOMER") not in {"CUSTOMER", "EXECUTIVE", "TECHNICAL", "INTERNAL_DEMO"}:
        errors.append("UNKNOWN_AUDIENCE")
    for claim in spec.get("grounded_claims") or []:
        if not claim.get("claim_id") or not claim.get("claim_text") or claim.get("evidence_relation") not in {"DIRECT", "ENTERPRISE_DIRECT"}:
            errors.append("INVALID_GROUNDED_CLAIM")
    if not isinstance(spec.get("must_cover"), (list, tuple)):
        errors.append("INVALID_MUST_COVER")
    else:
        for requirement in spec.get("must_cover") or []:
            if not isinstance(requirement, dict) or not requirement.get("requirement_id"):
                errors.append("INVALID_COVERAGE_REQUIREMENT")
                continue
            markers = requirement.get("match_any") or []
            groups = requirement.get("match_groups") or []
            if not markers and not any(isinstance(group, (list, tuple)) and group for group in groups):
                errors.append("COVERAGE_REQUIREMENT_WITHOUT_MATCH_RULE")
    if any(goal not in _RESPONSE_GOALS for goal in spec.get("response_goals") or []):
        errors.append("UNKNOWN_RESPONSE_GOAL")
    return errors


def response_coverage(spec: dict[str, Any], text: str) -> tuple[list[str], list[str]]:
    """Independent deterministic answer coverage based on the compiled contract."""
    body = str(text or "")
    covered: list[str] = []
    missing: list[str] = []
    for requirement in (spec or {}).get("must_cover") or []:
        markers = [str(marker) for marker in requirement.get("match_any") or [] if marker]
        groups = [
            [str(marker) for marker in group if marker]
            for group in requirement.get("match_groups") or []
            if isinstance(group, (tuple, list))
        ]
        key = str(requirement.get("requirement_id") or "UNKNOWN")
        if groups:
            is_covered = all(any(marker in body for marker in group) for group in groups)
        else:
            is_covered = bool(markers and any(marker in body for marker in markers))
        if is_covered:
            covered.append(key)
        else:
            missing.append(key)
    return covered, missing


def compile_response_goals(answer_type: str, intent: str = "", dialog_act: str = "",
                           request_features: dict[str, Any] | None = None,
                           approved: dict[str, Any] | None = None,
                           decision: dict[str, Any] | None = None,
                           has_grounded_claims: bool = False) -> list[str]:
    """Compile compositional semantic obligations from typed request features."""
    base = {
        "PHASED_PLAN": ["DIRECT_ANSWER", "PHASED_PLAN", "CURRENT_PHASE"],
        "DATA_REQUIREMENT": ["DIRECT_ANSWER", "DATA_REQUIREMENT", "CORE_DATA"],
        "YES_NO_ADVISORY": ["DIRECT_ANSWER", "FACTUAL_EXPLANATION"],
        "FOLLOW_UP_ADVISORY": ["DIRECT_ANSWER", "PROBLEM_JUDGEMENT"],
        "IMPLEMENTATION_ADVICE": ["DIRECT_ANSWER"],
        "ENTERPRISE_INTRO": ["ENTERPRISE_FACTS"],
        "PRODUCT_INFO": ["PRODUCT_BOUNDARY"],
        "CAPABILITY_INFO": ["CAPABILITY_BOUNDARY"],
        "META_RESPONSE": ["DIRECT_ANSWER"],
        "SUMMARY": ["SUMMARY"],
        "CLARIFICATION": ["CLARIFICATION"],
        "INFORM_ACK": ["INFORM_ACKNOWLEDGEMENT"],
        # A factual/direct request must be answered, but a rationale is only
        # mandatory when the current turn explicitly asks for an explanation.
        # Treating every question as both obligations made concise, correct
        # procedural answers fail publication with a false RATIONALE gap.
        "FACTUAL_ANSWER": ["DIRECT_ANSWER"],
    }
    goals = list(base.get(answer_type, ["DIRECT_ANSWER"]))
    features = request_features or {}
    decision = decision or {}
    approved = approved or {}
    if answer_type == "META_RESPONSE" and intent == "MODEL_INFO_QUERY":
        goals.append("META_RUNTIME_INFO")
    if answer_type == "INFORM_ACK":
        # An information update is not a request to replay other available
        # solution sections. Only the current mutation acknowledgement is a
        # response obligation on this turn.
        return ["INFORM_ACKNOWLEDGEMENT"]
    if features.get("asks_budget_scope"):
        goals.extend(["BUDGET_SCOPE", "SCOPE_PRIORITIZATION"])
    if features.get("asks_non_stop_implementation"):
        goals.extend(["IMPLEMENTATION_STRATEGY", "NON_STOP_IMPLEMENTATION", "RISK_ANALYSIS"])
    elif features.get("asks_implementation_strategy"):
        goals.extend(["IMPLEMENTATION_STRATEGY", "RISK_ANALYSIS"])
    if features.get("asks_phased_plan"):
        goals.append("PHASED_PLAN")
    if features.get("asks_risk"):
        goals.append("RISK_ANALYSIS")
    if features.get("asks_explanation"):
        goals.append("FACTUAL_EXPLANATION")
    # The business plan may carry acceptance ideas for later turns; only compile
    # them into this customer answer when the current request asks for them.
    if features.get("asks_acceptance"):
        goals.append("ACCEPTANCE_CRITERIA")
    if features.get("asks_future_roadmap"):
        goals.append("FUTURE_ROADMAP")
    if answer_type == "PHASED_PLAN" and approved.get("future_options"):
        goals.append("FUTURE_ROADMAP")
    if features.get("asks_feasibility"):
        goals.append("FEASIBILITY_BOUNDARY")
    if (
        answer_type in {"PHASED_PLAN", "IMPLEMENTATION_ADVICE", "FOLLOW_UP_ADVISORY"}
        and decision.get("decision_type") in {"FOLLOW_UP", "RECOMMEND"}
        and bool(approved.get("scope_boundary"))
    ):
        goals.append("BOUNDARY_STATEMENT")
    if features.get("asks_alternatives"):
        goals.append("ALTERNATIVES")
    if features.get("asks_schedule_adjustment"):
        goals.extend(["SCHEDULE_ADJUSTMENT", "PHASE_IMPACT", "NON_STOP_IMPLEMENTATION", "IMPLEMENTATION_STRATEGY", "RISK_ANALYSIS"])
    if features.get("asks_scope_adjustment"):
        goals.extend(["SCOPE_PRIORITIZATION", "FACTUAL_EXPLANATION"])
    if features.get("asks_business_followup"):
        goals.append("BUSINESS_FOLLOW_UP")
    if features.get("asks_media_coverage"):
        goals.append("MEDIA_COVERAGE")
    if features.get("requires_budget") and answer_type != "SUMMARY":
        goals.append("BUDGET_SCOPE")
    if features.get("requires_non_stop") and answer_type != "SUMMARY":
        goals.append("NON_STOP_IMPLEMENTATION")
    if features.get("requires_time_target") and answer_type != "SUMMARY":
        goals.append("FEASIBILITY_BOUNDARY")
    if features.get("requires_pending_data") and answer_type != "SUMMARY":
        goals.append("DATA_REQUIREMENT")
    # A planner may suggest an optional relationship move, but that does not
    # make a follow-up question mandatory in every answer. Require one only
    # when the user's current request explicitly asks for the next action.
    if answer_type not in {"META_RESPONSE", "ENTERPRISE_INTRO", "INFORM_ACK"} and features.get("asks_next_action"):
        goals.append("NEXT_ACTION")
    # If the policy withholds advisory authorization, no plan/risk claims are
    # licensed. Keep the user request type, but only require a bounded decision
    # explanation and clarification action.
    authority_explicitly_withheld = (
        "advisory_allowed" in decision and "formal_recommendation_allowed" in decision
        and not decision.get("advisory_allowed") and not decision.get("formal_recommendation_allowed")
    )
    if decision.get("decision_type") in {"ABSTAIN", "CLARIFY"} or authority_explicitly_withheld:
        goals = [goal for goal in goals if goal in {"DIRECT_ANSWER", "CLARIFICATION", "NEXT_ACTION", "META_RUNTIME_INFO", "ENTERPRISE_FACTS", "PRODUCT_BOUNDARY", "CAPABILITY_BOUNDARY", "INFORM_ACKNOWLEDGEMENT"}]
        if decision.get("decision_type") == "CLARIFY":
            factual_evidence_answer = (
                answer_type == "FACTUAL_ANSWER" and intent == "INDUSTRY_QA"
                and (
                    has_grounded_claims
                    or features.get("asks_industry_explanation")
                    or features.get("asks_knowledge_qa")
                )
            )
            if factual_evidence_answer:
                goals = [goal for goal in goals if goal != "CLARIFICATION"]
                if "DIRECT_ANSWER" not in goals:
                    goals.insert(0, "DIRECT_ANSWER")
            else:
                goals = [goal for goal in goals if goal != "DIRECT_ANSWER"]
                goals.append("CLARIFICATION")
        elif "DIRECT_ANSWER" not in goals and answer_type not in {"META_RESPONSE", "ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO", "INFORM_ACK"}:
            goals.insert(0, "DIRECT_ANSWER")
    return list(dict.fromkeys(goal for goal in goals if goal in _RESPONSE_GOALS))


def _add_explicit_requirements(requirements: tuple[ResponseRequirement, ...], explicit: list[str], state: dict[str, Any]) -> tuple[ResponseRequirement, ...]:
    """Turn user-named content requirements into request-scoped coverage gates."""
    state = state or {}
    output = list(requirements)
    constraints = [str(item) for item in state.get("constraints") or []]
    site_facts = [str(value) for value in (state.get("site_facts") or {}).values() if value]
    pending = [str(value) for value in state.get("pending_data") or [] if value]
    specs = {
        "BUDGET": ("SUMMARY_BUDGET", tuple(value for value in constraints if "预算" in value) + ("预算待核验", "预算尚待确认")),
        "NON_STOP": ("SUMMARY_NON_STOP", tuple(value for value in constraints if "不能停产" in value or "不停产" in value) + ("不能停产", "不停产")),
        "TIME_TARGET": ("SUMMARY_TIME_TARGET", tuple(value for value in constraints if "周期" in value or "半年" in value) + ("半年", "阶段性验证")),
        "PENDING_DATA": ("SUMMARY_PENDING_DATA", tuple(pending + [value for value in site_facts if any(token in value for token in ("不完整", "待核验", "不统一", "没有完整"))]) + ("待核验", "需核验", "尚需补齐")),
        "WORK_WINDOW": ("SUMMARY_WORK_WINDOW", tuple(value for value in constraints if any(token in value for token in ("换班窗口", "不能停电"))) or ("施工窗口", "换班窗口")),
        "POSITIONING_COVERAGE": ("SUMMARY_POSITIONING_COVERAGE", tuple(value for value in site_facts if "定位" in value) or ("定位覆盖", "稳定上传位置")),
        "RISK": ("SUMMARY_RISK", tuple(str(value) for value in state.get("risks") or []) or ("主要风险", "风险")),
        "ACCEPTANCE": ("SUMMARY_ACCEPTANCE", tuple(str(value) for value in state.get("acceptance_dimensions") or []) or ("验收维度", "验收条件")),
        "COMMERCIAL_NEXT_STEP": ("SUMMARY_COMMERCIAL_NEXT_STEP", tuple(str(value) for value in (state.get("commercial_next_step") or {}).values() if isinstance(value, str)) or ("现场调研", "商务沟通", "下一步")),
        "PHASE_ONE": ("SUMMARY_PHASE_ONE", tuple(value for value in (state.get("approved_direction"),) if value) or ("一期", "第一阶段")),
        "FUTURE_DIRECTION": ("SUMMARY_FUTURE_DIRECTION", tuple(str(value) for value in state.get("future_direction") or []) or ("后续", "扩展")),
        "NEXT_DECISION": ("SUMMARY_NEXT_DECISION", tuple(value for value in (state.get("next_decision_point"),) if value) or ("下一步", "现场调研")),
    }
    for key in explicit:
        item = specs.get(key)
        if item and not any(row.requirement_id == item[0] for row in output):
            markers = tuple(dict.fromkeys(item[1]))
            groups = ()
            if key == "BUDGET":
                # The detailed summary renders the sourced amount from the
                # field ledger; grounding validation separately checks its value.
                markers = tuple(dict.fromkeys(markers + ("\u9884\u7b97\u4e0a\u9650",)))
            if key == "PENDING_DATA":
                required_data = tuple(dict.fromkeys(pending + [value for value in site_facts if any(token in value for token in ("不完整", "待核验", "不统一", "没有完整"))]))
                groups = tuple((value,) for value in required_data[:6])
                markers = ("待核验数据", "待补数据", "需核验") if not groups else ()
            output.append(ResponseRequirement(item[0], "覆盖用户明确列出的" + key.lower(), markers, "SUMMARY", groups))
    return tuple(output)


def _safe_summary_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    site_facts = value.get("site_facts") if isinstance(value.get("site_facts"), dict) else {}
    allowed_site_facts = {
        str(key)[:64]: _text(item, 140)
        for key, item in site_facts.items()
        if str(key) in {"vehicle_positioning_coverage", "terminal_compatibility", "ledger_status", "dcs_status", "daytime_power_constraint", "implementation_window"} and item
    }
    allowed_customer_fields = {
        "fleet_total", "positioning_terminals_installed", "stable_positioning_vehicles",
        "intermittent_positioning_vehicles", "vehicles_without_terminals", "stable_positioning_share",
        "terminal_a_count", "terminal_a_protocol", "terminal_a_stable_count", "terminal_a_intermittent_count",
        "terminal_b_count", "terminal_b_protocol", "terminal_b_intermittent_count",
        "transport_routes", "loading_points", "unloading_points", "sample_daily_transport_tasks",
        "traceable_sample_tasks", "traceability_sample_rate", "sample_average_queue_minutes", "estimated_main_road_network_coverage",
        "weak_coverage_sections", "budget_cap_cny", "budget_data_governance_cny",
        "budget_terminal_network_cny", "budget_pilot_software_cny", "budget_integration_training_cny",
        "budget_risk_reserve_cny", "target_months", "production_shutdown_allowed",
        "terminal_installation_share", "untraceable_sample_tasks", "untraceable_sample_rate",
        "budget_risk_reserve_share",
        "daytime_power_off_maintenance_allowed", "approved_shift_window_minutes",
        "advance_approval_required", "proposed_traceability_target", "proposed_positioning_effective_target",
    }
    raw_customer_facts = value.get("customer_facts") if isinstance(value.get("customer_facts"), dict) else {}
    customer_facts: dict[str, dict[str, Any]] = {}
    for key, raw in raw_customer_facts.items():
        if str(key) not in allowed_customer_fields or not isinstance(raw, dict):
            continue
        fact_value = raw.get("value")
        if not isinstance(fact_value, (str, int, float, bool)):
            continue
        customer_facts[str(key)] = {
            "value": fact_value if isinstance(fact_value, (int, float, bool)) else _text(fact_value, 120),
            "unit": _text(raw.get("unit"), 24),
            "source_turn": int(raw["source_turn"]) if str(raw.get("source_turn", "")).isdigit() else None,
            "source_kind": _text(raw.get("source_kind"), 40),
            "confirmation_status": _text(raw.get("confirmation_status"), 48),
            "approximate": bool(raw.get("approximate")),
            "scope": _text(raw.get("scope"), 80),
        }
    return {
        "constraints": _strings(value.get("constraints") or [], 10),
        "budget_integrity_status": _text(value.get("budget_integrity_status"), 40) or "UNKNOWN",
        "site_facts": allowed_site_facts,
        "customer_facts": customer_facts,
        "pending_data": _strings(value.get("pending_data") or [], 10),
        "active_solution_scope": _text(value.get("active_solution_scope"), 96),
        "problem_summary": _text(value.get("problem_summary"), 240),
        "approved_direction": _text(value.get("approved_direction"), 180),
        "next_decision_point": _text(value.get("next_decision_point"), 180),
        "commercial_next_step": _safe_json_value(value.get("commercial_next_step") or {}),
        "risks": _strings(value.get("risks") or [], 8),
        "acceptance_dimensions": _strings(value.get("acceptance_dimensions") or [], 8),
        "future_direction": _strings(value.get("future_direction") or [], 6),
        "schedule_adjustment": _safe_json_value(value.get("schedule_adjustment") or {}),
    }


def _has_request_predicate(features: dict[str, Any]) -> bool:
    """Distinguish actual current-turn asks from context facts used for selection."""
    return any(bool(value) for key, value in features.items() if key != "context_has_continuity_constraint")


def _compile_goal_obligations(goals: list[str], answer_type: str, direct: dict[str, Any], approved: dict[str, Any],
                              claims: tuple[dict[str, str], ...], relevant: tuple[str, ...], question: str,
                              decision: dict[str, Any], features: dict[str, Any],
                              current_request_anchors: list[str] | None = None) -> tuple[ResponseRequirement, ...]:
    reqs: list[ResponseRequirement] = []
    direct_text = str(direct.get("direct_answer") or direct.get("answer") or "")
    denied = decision.get("decision_type") in {"ABSTAIN", "CLARIFY"} or not decision.get("advisory_allowed") and not decision.get("formal_recommendation_allowed")
    if "DIRECT_ANSWER" in goals:
        if features.get("asks_general_knowledge"):
            anchors = tuple(str(item) for item in (current_request_anchors or []) if str(item))
            reqs.append(ResponseRequirement(
                "DIRECT_ANSWER", "回应当前通用知识问题", (), "DIRECT_ANSWER",
                (anchors[:3],) if anchors else (),
            ))
        else:
            if denied and answer_type in {"PHASED_PLAN", "YES_NO_ADVISORY", "IMPLEMENTATION_ADVICE", "DATA_REQUIREMENT"}:
                markers = ("现有证据不足", "目前信息不足", "需要先核验", "暂不建议给出")
            else:
                shape_markers = {
                    "PHASED_PLAN": ("建议分阶段", "建议按阶段", "建议分期", "分阶段推进", "不建议一次铺开"),
                    "YES_NO_ADVISORY": ("不建议", "不需要", "不应", "无需", "可以先"),
                    "DATA_REQUIREMENT": ("需要采集", "应采集", "优先采集", "第一阶段需要"),
                    "IMPLEMENTATION_ADVICE": ("建议", "应先", "优先", "可先", "更稳妥"),
                    "FOLLOW_UP_ADVISORY": ("建议", "应先", "优先", "可先", "更稳妥"),
                }.get(answer_type, ("当前", "目前", "建议", "可以"))
                markers = tuple(dict.fromkeys(_markers(direct_text, ()) + list(shape_markers)))
            reqs.append(ResponseRequirement("DIRECT_ANSWER", "直接回应当前请求", markers, "DIRECT_ANSWER"))
    if "CLARIFICATION" in goals:
        clarification_markers = ([question[:36]] if question else []) + [
            "先对齐", "先了解", "先确认", "下一步", "接下来",
            "接下来需要确认", "需要先确认", "关键问题", "目前缺少",
            "确认一个问题", "下一步：", "请说明", "请确认", "还需要确认",
            "我想先确认", "为了继续", "需要补充",
        ]
        reqs.append(ResponseRequirement(
            "CLARIFICATION", "说明需要补充信息并推进确认",
            tuple(marker for marker in clarification_markers if marker), "CLARIFICATION",
        ))
    if "PHASED_PLAN" in goals:
        phases = list(approved.get("phases") or [])
        for index, phase in enumerate(phases, 1):
            title = str(phase.get("name") or f"阶段{index}")
            reqs.append(ResponseRequirement(f"PHASE_{index}", "说明获准实施阶段", (title, f"阶段{index}"), "PHASED_PLAN"))
        if not phases and not denied:
            reqs.append(ResponseRequirement("PHASED_PLAN", "说明阶段计划", ("阶段", "一期", "后续"), "PHASED_PLAN"))
    if "CURRENT_PHASE" in goals and approved.get("phases"):
        reqs.append(ResponseRequirement("CURRENT_PHASE", "说明当前阶段", ("一期", "第一阶段", "Phase 1"), "CURRENT_PHASE"))
    if "FUTURE_ROADMAP" in goals and approved.get("phases"):
        later_markers = tuple(str(phase.get("name")) for phase in list(approved.get("phases") or [])[1:] if isinstance(phase, dict) and phase.get("name"))
        reqs.append(ResponseRequirement("FUTURE_ROADMAP", "说明后续路线", later_markers + ("后续", "下一阶段", "扩展", "Phase 2", "Phase 3", "第二阶段"), "FUTURE_ROADMAP"))
    if "DATA_REQUIREMENT" in goals:
        reqs.append(ResponseRequirement("DATA_REQUIREMENT", "回答数据要求", ("车辆", "定位", "任务", "台账", "数据"), "DATA_REQUIREMENT"))
        for group in (direct.get("data_groups") or [])[:4]:
            items = tuple(str(x) for x in group.get("items") or [] if x)
            if items:
                reqs.append(ResponseRequirement(str(group.get("priority") or f"DATA_GROUP_{len(reqs)}"), "说明该类数据", items[:4], "CORE_DATA"))
    goal_markers = {
        "BUDGET_SCOPE": ("预算", "投入范围", "投入边界", "控制范围", "有限投入"),
        "SCOPE_PRIORITIZATION": ("优先", "先做", "小范围", "不宜铺开", "控制范围", "范围收敛", "代表性车辆", "不按全矿", "不直接扩大"),
        "NON_STOP_IMPLEMENTATION": ("分批实施", "并行验证", "旁路接入", "换班窗口", "低影响施工", "错峰施工"),
        "RISK_ANALYSIS": tuple(str(x) for x in (approved.get("risks") or [])[:6]) or ("风险", "核验", "兼容", "数据质量", "施工窗口"),
        "ACCEPTANCE_CRITERIA": tuple(str(x) for x in (approved.get("acceptance_dimensions") or [])[:6]) or ("验收", "可追溯", "完整性", "稳定性", "数据质量"),
        "IMPLEMENTATION_STRATEGY": ("实施", "分批", "试点", "并行", "换班"),
        # These goals certify that the answer expresses a boundary, not that a
        # renderer copies Layer 8's full boundary paragraph verbatim. Specific
        # budget/continuity/period effects remain independently enforced by
        # their own compositional obligations.
        "FEASIBILITY_BOUNDARY": (
            "待现场核验", "需现场核验", "需要现场核验", "现场核验后", "现场安全评估",
            "现场确认后", "现场安全负责人确认", "需结合现场", "条件成熟后", "数据核验后",
        ),
        "BOUNDARY_STATEMENT": (
            "待现场核验", "需现场核验", "需要现场核验", "现场核验后", "方向性建议", "方向性路线",
            "方向性咨询", "需结合现场", "不预设", "负责人核验", "负责人确认",
            "不是正式项目承诺", "不构成正式承诺", "不作为正式方案",
        ),
        "ALTERNATIVES": ("方案", "方向", "选择", "比较"),
        "FACTUAL_EXPLANATION": ("资料看", "依据", "因为", "原因", "主要", "考虑到", "现有", "兼容", "复用", "条件", "核验"),
        "PROBLEM_JUDGEMENT": tuple(_markers(str(approved.get("problem_judgement") or ""), ("当前问题", "核心问题"))),
        # An acknowledgement is a speech act, not a verbatim rendering of the
        # full state update. Requiring a long prefix of Layer 8's summary made
        # natural DeepSeek paraphrases fail coverage even when the answer
        # correctly acknowledged and retained the supplied facts.
        "INFORM_ACKNOWLEDGEMENT": tuple(dict.fromkeys(
            ("收到", "已记下", "已经记下", "我记下了", "明白", "已纳入")
            + tuple(_markers(str(direct_text or approved.get("problem_judgement")), ()))
        )),
    }
    if direct.get("asset_decision_criteria"):
        criteria_markers = []
        for item in direct.get("asset_decision_criteria") or []:
            if isinstance(item, dict):
                criteria_markers.extend([str(item.get("action") or ""), str(item.get("criterion") or "")[:24]])
        goal_markers["FACTUAL_EXPLANATION"] = tuple(x for x in criteria_markers if x) + goal_markers["FACTUAL_EXPLANATION"]
    if features.get("asks_feasibility"):
        goal_markers["FEASIBILITY_BOUNDARY"] = (
            "待现场核验", "需现场核验", "需要现场核验", "现场核验后", "现场安全评估",
            "现场确认后", "现场安全负责人确认", "需结合现场", "数据核验后",
            "范围待核验", "方向性判断",
        )
    requirement_ids = {
        "BUDGET_SCOPE": "BUDGET_EFFECT", "SCOPE_PRIORITIZATION": "SCOPE_PRIORITIZATION",
        "NON_STOP_IMPLEMENTATION": "IMPLEMENTATION_CONTINUITY_STRATEGY", "RISK_ANALYSIS": "RISKS",
        "ACCEPTANCE_CRITERIA": "ACCEPTANCE_DIMENSIONS", "IMPLEMENTATION_STRATEGY": "IMPLEMENTATION_STRATEGY",
        "FEASIBILITY_BOUNDARY": "FEASIBILITY_BOUNDARY", "BOUNDARY_STATEMENT": "BOUNDARY_STATEMENT", "ALTERNATIVES": "ALTERNATIVES",
        "FACTUAL_EXPLANATION": "RATIONALE", "PROBLEM_JUDGEMENT": "PROBLEM_JUDGEMENT",
        "INFORM_ACKNOWLEDGEMENT": "CURRENT_UPDATE_ACK",
    }
    for goal in goals:
        if goal in requirement_ids:
            markers = goal_markers.get(goal, ())
            if goal == "ALTERNATIVES" and approved.get("alternatives"):
                names = tuple(str(item.get("name") or item.get("direction") or "") for item in approved["alternatives"] if isinstance(item, dict))
                markers = tuple(name for name in names if name) + tuple(markers)
            if markers:
                match_groups: tuple[tuple[str, ...], ...] = ()
                if goal == "BUDGET_SCOPE":
                    match_groups = (
                        ("预算", "投入", "总额", "限额"),
                        ("优先", "控制范围", "小范围", "暂缓", "不宜铺开", "不铺开", "收窄"),
                    )
                    markers = ()
                elif goal == "NON_STOP_IMPLEMENTATION":
                    match_groups = (tuple(markers),)
                    markers = ()
                elif goal == "RISK_ANALYSIS" and approved.get("risks"):
                    risks = [str(item) for item in approved.get("risks") or [] if item][:6]
                    # Coverage is about the approved risk dimensions, not verbatim
                    # repetition of the AdvisoryPlan wording. Keep each selected
                    # risk as a separate obligation while allowing grounded
                    # paraphrases for common risk dimensions.
                    risk_groups = []
                    risk_patterns = (
                        (("数据", "完整", "连续", "质量"), ("数据连续性", "数据的连续性", "数据完整性", "数据的完整性", "数据质量", "数据质量是否稳定", "数据缺失", "数据可用性", "关键记录是否齐全", "记录完整性")),
                        (("终端", "接口", "协议", "兼容"), ("终端兼容", "接口兼容", "协议兼容", "接口和协议兼容", "终端型号不统一", "终端型号是否统一", "适配风险", "协议不一致", "协议是否一致")),
                        (("网络", "覆盖", "通信"), ("网络覆盖", "通信覆盖", "信号覆盖", "上传稳定性")),
                        (("施工", "窗口", "停产", "现场"), ("施工窗口", "作业窗口", "现场施工", "停产影响", "安装窗口")),
                        (("安全", "生产"), ("现场安全", "生产安全", "安全条件", "安全风险")),
                    )
                    for risk in risks[:min(2, len(risks))]:
                        matched = next((alternatives for needles, alternatives in risk_patterns
                                        if sum(1 for needle in needles if needle in risk) >= 2), None)
                        risk_groups.append(tuple(matched) if matched else (risk,))
                    match_groups = tuple(risk_groups)
                    markers = ()
                elif goal == "ACCEPTANCE_CRITERIA" and (approved.get("acceptance_dimensions") or (answer_type == "SUMMARY" and direct.get("summary_state", {}).get("acceptance_dimensions"))):
                    summary_dimensions = direct.get("summary_state", {}).get("acceptance_dimensions") if answer_type == "SUMMARY" else []
                    dimensions = [str(item) for item in (summary_dimensions or approved.get("acceptance_dimensions") or []) if item][:6]
                    match_groups = tuple((item,) for item in dimensions[:min(2, len(dimensions))])
                    markers = ()
                reqs.append(ResponseRequirement(
                    requirement_ids[goal], goal.replace("_", " ").lower(), markers, goal, match_groups,
                ))
        elif goal == "SCHEDULE_ADJUSTMENT":
            schedule = (approved.get("constraints_effect") or {}).get("schedule_adjustment") or {}
            groups = (
                ("白天盘点", "白天可完成", "离线配置", "资料与台账"),
                ("换班窗口", "获批窗口", "窗口内分批"),
                ("拆小批次", "分批实施", "单批接入", "分批"),
                ("预留", "验证和回退", "联调验证", "回退时间"),
                ("风险", "作业许可", "窗口时长", "安全负责人核验"),
            )
            if schedule:
                reqs.append(ResponseRequirement("SCHEDULE_ADJUSTMENT", "覆盖施工分流、分批、排期和风险", (), goal, groups))
            else:
                reqs.append(ResponseRequirement("SCHEDULE_ADJUSTMENT", "说明施工窗口对排期的调整", ("排期", "安排", "顺序", "窗口")))
        elif goal == "PHASE_IMPACT":
            reqs.append(ResponseRequirement("PHASE_IMPACT", "说明施工约束对阶段范围的影响", ("一期", "阶段", "分批", "先")))
        elif goal == "BUSINESS_FOLLOW_UP":
            reqs.extend((
                ResponseRequirement("BUSINESS_MEETING_GOAL", "说明商务沟通目标", ("沟通目标", "决策范围", "确认项目边界", "商务沟通")),
                ResponseRequirement("SITE_SURVEY_PARTICIPANTS", "说明调研参与角色", ("生产/调度负责人", "生产负责人", "安全管理负责人", "设备负责人", "信息化接口负责人")),
                ResponseRequirement("SITE_SURVEY_PREPARATION", "说明调研前资料准备", ("车辆与终端清单", "运输任务台账", "定位数据样例", "预算与施工窗口")),
                ResponseRequirement("SITE_SURVEY_SCOPE", "说明运输场景现场调研范围", ("车辆总量", "稳定定位覆盖", "终端型号", "运输路线", "装卸点")),
                ResponseRequirement("SITE_SURVEY_OUTPUT", "说明调研输出和下一决策点", ("现状与数据缺口清单", "一期试点边界", "验收维度", "下一步决策")),
            ))
    # Claims are an allow-list for grounding, not a wholesale customer-answer
    # checklist. Require fact coverage only for answer types whose explicit
    # task is to introduce verified enterprise/product/capability facts.
    # Otherwise every retrieved claim became a RATIONALE obligation, making an
    # unrelated procedural answer fail merely because it did not quote RAG.
    if answer_type in {"ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO"} and claims:
        # Keep one evidence-use obligation for deterministic local fallback.
        # DeepSeek may paraphrase these facts; the controller treats this
        # literal marker as advisory for cloud output and independently checks
        # current-turn relevance and unsupported generated claims.
        reqs.append(ResponseRequirement(
            "QUALIFIED_EVIDENCE", "使用至少一项本轮核验事实",
            (), "ENTERPRISE_FACTS" if answer_type == "ENTERPRISE_INTRO" else "FACTUAL_EXPLANATION",
            (tuple(claim["claim_text"][:24] for claim in claims[:4]),),
        ))
        if "MEDIA_COVERAGE" in goals:
            reqs.append(ResponseRequirement(
                "MEDIA_SOURCE_BOUNDARY", "区分媒体来源并说明证据边界",
                ("独立媒体", "媒体报道", "媒体来源", "当前已核验资料主要支持企业基本情况"),
                "MEDIA_COVERAGE",
            ))
    if answer_type in {"PRODUCT_INFO", "CAPABILITY_INFO"} and not claims:
        reqs.append(ResponseRequirement("GROUNDING_BOUNDARY", "说明资料核验边界", ("没有可核验", "资料不足", "不能确认"), "PRODUCT_BOUNDARY"))
    if answer_type == "META_RESPONSE" and "META_RUNTIME_INFO" in goals:
        reqs.append(ResponseRequirement("RUNTIME_METADATA", "回答当前运行模型信息", ("当前", "本地", "DeepSeek", "模型", "表达层"), "META_RUNTIME_INFO"))
    if question and "NEXT_ACTION" in goals:
        reqs.append(ResponseRequirement("NEXT_ACTION", "给出下一步行动", (question[:36], "下一步", "建议先", "可先", "还需要确认", "接下来确认", "接下来核对"), "NEXT_ACTION"))
    elif "NEXT_ACTION" in goals and not denied:
        reqs.append(ResponseRequirement("NEXT_ACTION", "给出下一步行动", ("下一步", "建议先", "可先", "确认后"), "NEXT_ACTION"))
    return tuple(reqs)


def _coverage_requirements(answer_type: str, direct: dict[str, Any], approved: dict[str, Any], claims: tuple[dict[str, str], ...], relevant: tuple[str, ...], question: str, decision_type: str = "FOLLOW_UP") -> tuple[ResponseRequirement, ...]:
    reqs: list[ResponseRequirement] = []
    direct_text = str(direct.get("direct_answer") or direct.get("answer") or "")
    if answer_type == "SUMMARY":
        if direct_text:
            reqs.append(ResponseRequirement("SUMMARY_CUSTOMER_SITUATION", "总结已确认客户情况", (direct_text[:30],)))
        confirmed = [str(item) for item in (approved.get("constraints_effect") or {}).get("confirmed") or [] if item]
        if confirmed:
            reqs.append(ResponseRequirement("SUMMARY_CONFIRMED_CONSTRAINTS", "总结已确认限制条件", ("已确认限制条件", *confirmed[:4])))
        directions = [str(item) for item in approved.get("solution_directions") or [] if item]
        if directions:
            reqs.append(ResponseRequirement("SUMMARY_APPROVED_PATH", "概述获准建议路径", ("建议路径", *directions[:3])))
        if approved.get("next_action"):
            reqs.append(ResponseRequirement("SUMMARY_NEXT_STEP", "给出下一步", ("下一步", "接下来需要确认", "现场核实")))
        facts = (direct.get("summary_state") or {}).get("customer_facts") or {}
        groups: list[tuple[tuple[str, ...], ...]] = []

        def value(name: str):
            row = facts.get(name) or {}
            return row.get("value") if isinstance(row, dict) else None

        def require(*markers: str | tuple[str, ...]) -> None:
            normalized = tuple((item,) if isinstance(item, str) else tuple(item) for item in markers)
            if normalized and all(any(value for value in group) for group in normalized):
                groups.append(normalized)

        fleet, installed = value("fleet_total"), value("positioning_terminals_installed")
        stable, intermittent, uninstalled = (
            value("stable_positioning_vehicles"), value("intermittent_positioning_vehicles"),
            value("vehicles_without_terminals"),
        )
        if isinstance(fleet, int): require("车队", f"{fleet}辆")
        if isinstance(installed, int): require((f"已装定位终端", f"已安装终端"), f"{installed}辆")
        if isinstance(fleet, int) and fleet > 0 and isinstance(installed, int):
            installation_share = value("terminal_installation_share")
            installation_share = installation_share if isinstance(installation_share, (int, float)) else installed / fleet
            require("终端安装覆盖率", f"{installed}/{fleet}", f"{installation_share:.1%}")
        if isinstance(stable, int): require(("稳定上传", "稳定定位"), f"{stable}辆")
        if isinstance(fleet, int) and fleet > 0 and isinstance(stable, int):
            stable_share = value("stable_positioning_share")
            stable_share = stable_share if isinstance(stable_share, (int, float)) else stable / fleet
            require("稳定上传占全队", f"{stable}/{fleet}", f"{stable_share:.1%}")
        if isinstance(intermittent, int): require("间歇上传", f"{intermittent}辆")
        if isinstance(uninstalled, int): require("未安装", f"{uninstalled}辆")
        for kind, count, protocol in (
            ("A型", value("terminal_a_count"), value("terminal_a_protocol")),
            ("B型", value("terminal_b_count"), value("terminal_b_protocol")),
        ):
            if isinstance(count, int): require(kind, f"{count}台")
            if protocol: require(kind, str(protocol))
        for name, label, unit in (
            ("transport_routes", "线路", "条"), ("loading_points", "装载点", "个"),
            ("unloading_points", "卸载点", "个"), ("sample_daily_transport_tasks", "抽样日", "趟"),
            ("traceable_sample_tasks", "完整可追溯", "趟"), ("sample_average_queue_minutes", "排队", "分钟"),
            ("weak_coverage_sections", "弱覆盖", "处"),
        ):
            number = value(name)
            if isinstance(number, int): require(label, f"{number}{unit}")
        network = value("estimated_main_road_network_coverage")
        if isinstance(network, (int, float)):
            require("主要运输路段", f"{network:.0%}", ("估计", "客户估计"))
        tasks, traceable = value("sample_daily_transport_tasks"), value("traceable_sample_tasks")
        if isinstance(tasks, int) and tasks > 0 and isinstance(traceable, int) and 0 <= traceable <= tasks:
            sample_rate = value("traceability_sample_rate")
            sample_rate = sample_rate if isinstance(sample_rate, (int, float)) else traceable / tasks
            untraceable = value("untraceable_sample_tasks")
            untraceable = untraceable if isinstance(untraceable, int) else tasks - traceable
            untraceable_rate = value("untraceable_sample_rate")
            untraceable_rate = untraceable_rate if isinstance(untraceable_rate, (int, float)) else untraceable / tasks
            require("可追溯率", f"{traceable}/{tasks}", f"{sample_rate:.1%}")
            require("未完整追溯", f"{untraceable}/{tasks}", f"{untraceable_rate:.1%}")
        cap = value("budget_cap_cny")
        if isinstance(cap, int): require("预算上限", f"{cap / 10000:g}万元")
        for name, label in (
            ("budget_data_governance_cny", "数据治理"), ("budget_terminal_network_cny", "终端"),
            ("budget_pilot_software_cny", "软件"), ("budget_integration_training_cny", "集成"),
            ("budget_risk_reserve_cny", "风险预备费"),
        ):
            amount = value(name)
            if isinstance(amount, int): require(label, f"{amount / 10000:g}万元")
        reserve, budget_cap = value("budget_risk_reserve_cny"), value("budget_cap_cny")
        if isinstance(reserve, int) and isinstance(budget_cap, int) and budget_cap > 0:
            reserve_share = value("budget_risk_reserve_share")
            reserve_share = reserve_share if isinstance(reserve_share, (float, int)) else reserve / budget_cap
            require("风险预备费", f"{reserve / 10000:g}万元", "占上限", f"{reserve_share:.0%}")
        months = value("target_months")
        if isinstance(months, int): require("阶段", f"{months}个月")
        window = value("approved_shift_window_minutes")
        if isinstance(window, int): require("换班窗口", f"{window}分钟")
        if value("production_shutdown_allowed") is False: require("不能停产")
        if value("advance_approval_required") is True: require("提前审批")
        if isinstance(value("proposed_traceability_target"), (float, int)):
            require("任务可追溯率拟议目标", f"{value('proposed_traceability_target'):.0%}")
        if isinstance(value("proposed_positioning_effective_target"), (float, int)):
            require("试点车定位有效率拟议目标", f"{value('proposed_positioning_effective_target'):.0%}")
        for name in ("proposed_traceability_target", "proposed_positioning_effective_target"):
            target = value(name)
            if isinstance(target, (float, int)):
                require("拟议", f"{target:.0%}")
        if groups:
            reqs.append(ResponseRequirement(
                "SUMMARY_CUSTOMER_DATA_CLOSURE", "逐项覆盖会话中已取得的客户数据及其单位", (), "SUMMARY", tuple(groups),
            ))
    elif answer_type == "PHASED_PLAN":
        phases = list(approved.get("phases") or [])
        if phases:
            reqs.append(ResponseRequirement("DIRECT_ANSWER", "直接回答阶段路线", tuple(_markers(direct_text, ("分阶段", "分期", "阶段推进")))))
        else:
            # The user asked for a plan, but the business-control plane may
            # withhold plan authorization. In that case the answer contract
            # requires a direct, explicit boundary and next action rather than
            # fabricating phases to satisfy coverage.
            reqs.append(ResponseRequirement("DIRECT_ANSWER", "说明当前不能给出阶段方案的边界", ("现有证据不足", "目前信息不足", "需要先核验", "暂不建议给出")))
        for index, phase in enumerate(phases, 1):
            title = str(phase.get("name") or f"阶段{index}")
            reqs.append(ResponseRequirement(f"PHASE_{index}", "说明获准实施阶段", (title,)))
    elif answer_type == "DATA_REQUIREMENT":
        reqs.append(ResponseRequirement("DIRECT_ANSWER", "直接回答所需数据", tuple(_markers(direct_text, ("数据", "采集", "字段")))))
        for group in (direct.get("data_groups") or [])[:4]:
            items = tuple(str(x) for x in group.get("items") or [] if x)
            if items:
                reqs.append(ResponseRequirement(str(group.get("priority") or f"DATA_GROUP_{len(reqs)}"), "说明该类数据", items[:4]))
    elif answer_type == "YES_NO_ADVISORY":
        position = _markers(direct_text, ("不建议", "不需要", "建议", "不应", "可以", "不能"))
        reqs.append(ResponseRequirement("YES_NO_POSITION", "明确回答立场", tuple(position)))
        if direct.get("asset_decision_criteria"):
            for item in direct["asset_decision_criteria"]:
                action = str(item.get("action") or "")
                if action:
                    reqs.append(ResponseRequirement("ASSET_" + action, "说明资产处置条件", (action + "：", action + "：")))
    elif answer_type in {"ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO"}:
        if claims:
            for claim in claims[:3]:
                reqs.append(ResponseRequirement("CLAIM:" + claim["claim_id"], "保留核验事实", (claim["claim_text"][:24],)))
        else:
            reqs.append(ResponseRequirement("GROUNDING_BOUNDARY", "说明当前资料核验边界", ("没有可核验", "资料不足", "不能确认")))
    elif answer_type == "META_RESPONSE":
        reqs.append(ResponseRequirement("RUNTIME_METADATA", "回答当前运行模型信息", ("当前", "本地", "DeepSeek", "模型", "表达层")))
    elif answer_type == "INFORM_ACK":
        text = str(direct_text or approved.get("problem_judgement") or "")
        acknowledgement_markers = ("收到", "已记下", "已经记下", "我记下了", "明白", "已纳入")
        direct_markers = tuple(_markers(text, ()))
        reqs.append(ResponseRequirement(
            "CURRENT_UPDATE_ACK", "确认当前补充信息（自然确认或直接回应当前更新）",
            tuple(dict.fromkeys(acknowledgement_markers + direct_markers)),
        ))
    elif direct_text:
        reqs.append(ResponseRequirement("DIRECT_ANSWER", "先回答当前问题", (direct_text[:36],)))
    else:
        semantic_text = approved.get("problem_judgement") or approved.get("business_objective")
        reqs.append(ResponseRequirement("DIRECT_ANSWER", "回应当前业务请求", tuple(_markers(str(semantic_text or ""), ("建议", "可以", "目前", "当前", "需要", "先")))))
    constraint_markers = (
        ("BUDGET_EFFECT", ("预算", "万元", "万")),
        ("NON_STOP_EFFECT", ("不能停产", "不停产", "不可停产")),
        ("TARGET_PERIOD_EFFECT", ("半年", "六个月", "6个月")),
    )
    if answer_type == "SUMMARY":
        summary_state = direct.get("summary_state") or {}
        state_constraints = list(summary_state.get("constraints") or [])
        state_facts = list((summary_state.get("site_facts") or {}).values())
        pending = list(summary_state.get("pending_data") or [])
        if state_constraints or state_facts or pending:
            required_state = tuple(dict.fromkeys(state_constraints + state_facts + pending))[:12]
            reqs.append(ResponseRequirement("SUMMARY_STATE_FIDELITY", "摘要应使用当前确认状态", (), "SUMMARY", tuple((item,) for item in required_state)))
    for key, markers in constraint_markers:
        if answer_type in {"PHASED_PLAN", "IMPLEMENTATION_ADVICE", "FOLLOW_UP_ADVISORY"} and any(
            marker in item for marker in markers for item in relevant
        ):
            reqs.append(ResponseRequirement(key, "结合相关约束说明范围", markers))
    if answer_type in {"PHASED_PLAN", "DATA_REQUIREMENT", "YES_NO_ADVISORY", "IMPLEMENTATION_ADVICE", "FOLLOW_UP_ADVISORY", "CLARIFICATION", "INFORM_ACK"}:
        if question:
            reqs.append(ResponseRequirement("NEXT_ACTION", "给出下一步行动", (question[:36], "下一步", "建议先", "可先")))
        else:
            reqs.append(ResponseRequirement("BOUNDARY_OR_NEXT_ACTION", "给出边界或下一步", ("需要现场", "待核验", "下一步", "建议先")))
    return tuple(reqs)


def _approved_solution(plan: dict[str, Any], direct: dict[str, Any], decision: dict[str, Any], solution_context: dict[str, Any], answer_type: str) -> dict[str, Any]:
    allow = decision["decision_type"] in {"FOLLOW_UP", "RECOMMEND"} and decision["advisory_allowed"] or decision["formal_recommendation_allowed"]
    source = plan if plan else {}
    include_plan = allow and answer_type in {"FOLLOW_UP_ADVISORY", "PHASED_PLAN", "IMPLEMENTATION_ADVICE", "COMPARISON", "SUMMARY"}
    include_data = answer_type == "DATA_REQUIREMENT"
    include_risks = answer_type in {"PHASED_PLAN", "IMPLEMENTATION_ADVICE", "YES_NO_ADVISORY", "CLARIFICATION", "FOLLOW_UP_ADVISORY"}
    return {
        "directions": _strings(solution_context.get("directions") or [], 5) if decision["formal_recommendation_allowed"] else [],
        "problem_judgement": _text(source.get("problem_judgement"), 180),
        "business_objective": _text(source.get("business_objective"), 120),
        "solution_directions": _strings(source.get("approved_solution_direction") or source.get("capabilities") or [], 6) if include_plan else [],
        "phases": _safe_json_value(source.get("phases") or direct.get("phases") or []) if allow and answer_type == "PHASED_PLAN" else [],
        "implementation_strategy": _safe_json_value(source.get("implementation_strategy") or direct.get("advisory_actions") or []) if allow and answer_type in {"FOLLOW_UP_ADVISORY", "IMPLEMENTATION_ADVICE", "PHASED_PLAN"} else [],
        "required_data": _strings(source.get("required_data") or [], 8) if include_data else [],
        "risks": _strings(source.get("risks") or direct.get("risk_summary") or [], 8) if include_risks else [],
        "acceptance_dimensions": _strings(source.get("acceptance_dimensions") or [], 8) if allow else [],
        "alternatives": _safe_json_value(source.get("alternatives") or []) if allow else [],
        "deferred_options": _safe_json_value(source.get("deferred_options") or []) if allow else [],
        "next_action": _text(source.get("next_action"), 180),
        "constraints_effect": _safe_json_value(source.get("constraints_effect") or {}) if allow else {},
        "scope_priority": _safe_json_value(source.get("constraints_effect", {}).get("budget_scope") or {}) if allow else {},
        "future_options": _safe_json_value(source.get("deferred_options") or []) if allow else [],
        "active_scope_advisory": _safe_json_value(source.get("scope_advisory") or {}) if allow else {},
        "scope_boundary": _text(direct.get("scope_boundary") or source.get("scope_boundary"), 240) if allow else "",
        "advisory": _safe_json_value(direct) if allow and answer_type in {"FOLLOW_UP_ADVISORY", "PHASED_PLAN", "DATA_REQUIREMENT", "YES_NO_ADVISORY", "IMPLEMENTATION_ADVICE"} else {},
    }


def _selected_unknowns(answer_type: str, plan: dict[str, Any], direct: dict[str, Any], context: dict[str, Any]) -> list[str]:
    if answer_type == "CLARIFICATION":
        values = list(plan.get("unknowns") or []) + list(context.get("required_data") or []) + list(context.get("risks") or [])
    elif answer_type in {"PHASED_PLAN", "IMPLEMENTATION_ADVICE", "YES_NO_ADVISORY"}:
        values = list(plan.get("unknowns") or []) + list(direct.get("risk_summary") or [])
    else:
        values = []
    return _unique(values)[:8]


def _compile_claims(context: dict[str, Any], *, active_scope: str = "",
                    request_features: dict[str, Any] | None = None,
                    current_topic: str = "") -> tuple[dict[str, str], ...]:
    rows = context.get("grounded_claims") or []
    if not rows:
        rows = [{"claim_text": text, "evidence_relation": "DIRECT"} for text in context.get("grounded_findings") or []]
    result = []
    if context.get("evidence_status") != "GROUNDED":
        return ()
    for index, item in enumerate(rows, 1):
        if not isinstance(item, dict) or item.get("evidence_relation") not in {"DIRECT", "ENTERPRISE_DIRECT"}:
            continue
        text = _text(item.get("claim_text") or item.get("text"), 120)
        if not text:
            continue
        if not _claim_relevant(text, active_scope, current_topic, request_features or {}):
            continue
        result.append({
            "claim_id": _text(item.get("claim_id"), 16) or f"C{index:02d}",
            "claim_text": text,
            "claim_type": _text(item.get("claim_type"), 48) or "GROUNDED_FACT",
            "evidence_relation": str(item["evidence_relation"]),
            "evidence_source_ref": _text(item.get("evidence_source_ref"), 96) or "approved-evidence",
            "source_organization": _text(item.get("source_organization"), 96),
            "review_status": _text(item.get("review_status"), 40) or "approved",
            "allowed_usage": _text(item.get("allowed_usage"), 48) or "SUPPORT_DIRECTION",
            "source_ids": tuple(_unique(item.get("source_ids") or [])[:4]),
            "support_status": _text(item.get("support_status"), 24) or "SUPPORTED",
            "scope": _text(item.get("scope"), 160),
            "validity": _text(item.get("validity"), 160),
        })
        if len(result) >= 5:
            break
    return tuple(result)


def _claim_relevant(text: str, active_scope: str, current_topic: str,
                    request_features: dict[str, Any]) -> bool:
    # Procedural answers draw on the approved AdvisoryPlan; external snippets
    # are neither needed nor promoted to customer claims on those turns.
    if request_features.get("asks_schedule_adjustment") or request_features.get("asks_business_followup"):
        return False
    if not str(current_topic).startswith("ENTERPRISE") and (active_scope == "MINING_TRANSPORT_DISPATCH" or str(current_topic).startswith("MINING_TRANSPORT")):
        return any(marker in text for marker in ("矿车", "运矿", "运输", "调度", "车辆", "定位", "运输任务"))
    return True


def _canonical_answer_type(value: str, intent: str, dialog_act: str = "") -> str:
    candidate = str(value or "").upper()
    # A current-turn act is authoritative over a stale Layer 8 request type.
    # This prevents a summary/metadata turn from inheriting advisory obligations
    # and constraints from the previous business request.
    if str(dialog_act or "").upper() == "REQUEST_SUMMARY" or str(intent or "").upper() == "HISTORY_SUMMARY":
        return "SUMMARY"
    if str(dialog_act or "").upper() == "INFORM" and candidate in {"", "ADVISORY", "FOLLOW_UP_ADVISORY", "DIRECT_ANSWER"}:
        return "INFORM_ACK"
    if candidate in _ANSWER_TYPE_MAP:
        return _ANSWER_TYPE_MAP[candidate]
    if candidate in _KNOWN_ANSWER_TYPES:
        return candidate
    intent_map = {
        "ENTERPRISE_INTRODUCTION": "ENTERPRISE_INTRO", "PRODUCT_INTRODUCTION": "PRODUCT_INFO",
        "CAPABILITY_INTRODUCTION": "CAPABILITY_INFO", "HISTORY_SUMMARY": "SUMMARY",
        "MODEL_INFO_QUERY": "META_RESPONSE", "SYSTEM_META_QUERY": "META_RESPONSE",
        "IDENTITY_QUERY": "META_RESPONSE", "ARCHITECTURE_QUERY": "META_RESPONSE",
        "CAPABILITY_QUERY": "CAPABILITY_INFO", "SAFETY_REQUEST": "CLARIFICATION",
    }
    return intent_map.get(intent, "FOLLOW_UP_ADVISORY")


def _relevant_constraints(answer_type: str, constraints: list[str], features: dict[str, Any] | None = None) -> list[str]:
    request = features or {}
    if answer_type == "PHASED_PLAN":
        return constraints
    if answer_type == "YES_NO_ADVISORY":
        return constraints
    if answer_type == "SUMMARY":
        return constraints
    selected: list[str] = []
    for value in constraints:
        budget = "预算" in value or "投入" in value
        continuity = any(marker in value for marker in ("不能停产", "不停产", "不影响生产", "生产连续"))
        period = any(marker in value for marker in ("半年", "六个月", "6个月"))
        if budget and (request.get("asks_budget_scope") or request.get("requires_budget") or request.get("asks_scope_adjustment") or request.get("asks_business_followup")):
            selected.append(value)
        elif continuity and (request.get("asks_non_stop_implementation") or request.get("asks_risk") or request.get("asks_acceptance") or request.get("asks_schedule_adjustment") or request.get("asks_scope_adjustment") or request.get("asks_business_followup") or request.get("requires_non_stop")):
            selected.append(value)
        elif period and (request.get("asks_feasibility") or request.get("requires_time_target")):
            selected.append(value)
        elif any(marker in value for marker in ("换班窗口", "不能停电")) and (request.get("asks_schedule_adjustment") or request.get("asks_scope_adjustment") or request.get("asks_business_followup") or answer_type == "SUMMARY"):
            selected.append(value)
    if answer_type == "FOLLOW_UP_ADVISORY" and not any(request.values()):
        return constraints
    if answer_type == "DATA_REQUIREMENT":
        return [x for x in selected if any(word in x for word in ("停产", "不停产", "换班", "施工"))]
    return selected


def _direct_semantic_code(answer_type: str) -> str:
    return {
        "PHASED_PLAN": "PHASED_IMPLEMENTATION_REQUIRED",
        "YES_NO_ADVISORY": "DIRECT_POSITION_REQUIRED",
        "DATA_REQUIREMENT": "DIRECT_DATA_ANSWER_REQUIRED",
        "ENTERPRISE_INTRO": "GROUNDED_ENTERPRISE_FACTS_ONLY",
        "PRODUCT_INFO": "VERIFIED_PRODUCT_FACTS_ONLY",
        "CAPABILITY_INFO": "VERIFIED_CAPABILITY_BOUNDARY",
        "META_RESPONSE": "RUNTIME_METADATA_ONLY",
        "INFORM_ACK": "ACKNOWLEDGE_CURRENT_TURN_INFORMATION",
    }.get(answer_type, "ANSWER_CURRENT_REQUEST")


def _markers(text: str, fallbacks: tuple[str, ...]) -> list[str]:
    value = str(text or "").strip()
    return [value[:36]] if value else list(fallbacks[:2])


def _has_approved_continuity_strategy(approved: dict[str, Any]) -> bool:
    """Only compile a continuity obligation when Layer 8 supplied an approved action."""
    fragments: list[str] = []
    for key in ("implementation_strategy", "phases"):
        values = approved.get(key) or []
        if isinstance(values, dict):
            values = [values]
        for item in values if isinstance(values, (list, tuple)) else []:
            if isinstance(item, dict):
                fragments.extend(str(item.get(field) or "") for field in ("name", "objective", "condition"))
                for field in ("work_items", "entry_conditions", "acceptance"):
                    fragments.extend(str(value) for value in item.get(field) or [] if value)
            else:
                fragments.append(str(item))
    text = " ".join(fragments)
    return any(marker in text for marker in ("不停产", "不能停产", "旁路", "并行", "分批", "换班窗口", "现行生产流程"))


def _answer_label(answer_type: str) -> str:
    return {
        "PHASED_PLAN": "分阶段实施路线", "DATA_REQUIREMENT": "所需数据清单",
        "YES_NO_ADVISORY": "判断及适用条件", "ENTERPRISE_INTRO": "企业公开资料介绍",
        "PRODUCT_INFO": "产品资料与核验边界", "CAPABILITY_INFO": "能力方向介绍",
        "META_RESPONSE": "系统运行信息答复", "SUMMARY": "客户阶段总结",
        "CLARIFICATION": "补充关键信息", "FACTUAL_ANSWER": "当前问题答复", "INFORM_ACK": "确认当前补充信息",
    }.get(answer_type, "工业咨询答复")


def _authorization_scope(decision: str) -> str:
    return {"FOLLOW_UP": "ADVISORY", "RECOMMEND": "FORMAL_RECOMMENDATION"}.get(decision, decision)


def _text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if not text or any(mark in text for mark in (":\\", "http://", "https://", "@")):
        return ""
    return text[:limit]


def _strings(values: Any, limit: int) -> list[str]:
    result = []
    for value in values or []:
        text = _text(value, 160)
        if text and text not in result:
            result.append(text)
        if len(result) >= limit:
            break
    return result


def _unique(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(text for value in values if (text := _text(value, 160))))


def _safe_json_value(value: Any) -> Any:
    """Bound nested plan values and remove paths, URLs, PII, and unknown objects."""
    if isinstance(value, dict):
        output = {}
        for key, item in list(value.items())[:24]:
            if isinstance(item, (str, int, float, bool)) or item is None:
                cleaned = _text(item, 180) if isinstance(item, str) else item
                if cleaned != "":
                    output[str(key)[:48]] = cleaned
            elif isinstance(item, (dict, list, tuple)):
                output[str(key)[:48]] = _safe_json_value(item)
        return output
    if isinstance(value, (list, tuple)):
        return [_safe_json_value(item) for item in value[:16]]
    if isinstance(value, str):
        return _text(value, 180)
    return None
