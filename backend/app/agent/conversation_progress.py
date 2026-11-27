"""Readiness-based progress and non-blocking question policy for a sales session.

This module records state in the existing Session object. It has no retrieval,
decision, or generation authority.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


STAGES = (
    "DISCOVERY", "DIAGNOSIS", "SCOPING", "ADVISORY_DESIGN",
    "FEASIBILITY_AND_RISK", "COMMERCIAL_NEXT_STEP", "CLOSURE",
)


def question_id(question: str) -> str:
    """Stable identifier for an information goal, across alternate wording."""
    value = unicodedata.normalize("NFKC", str(question or "")).casefold()
    compact = re.sub(r"[\s\W_]+", "", value, flags=re.UNICODE)
    semantic_groups = {
        "problem_priority": ("优先解决什么问题", "优先解决的具体问题", "最希望解决的具体问题", "目前最需要解决", "当前核心问题"),
        "transport_asset_inventory": ("车辆总数", "稳定定位车辆", "稳定上传位置", "终端型号", "车辆数量", "盘点清单"),
        "transport_data_mapping": ("运输任务", "装卸状态", "按车辆和班次", "记录方式", "数据怎么记录"),
        "implementation_window": ("换班窗口", "窗口时长", "窗口内完成", "作业窗口"),
        "acceptance_baseline": ("验收指标", "验收基线", "验收效果", "第一阶段效果", "验收口径"),
        "survey_participants": ("哪些角色", "参加现场调研", "调研负责人", "参与调研"),
    }
    for goal, markers in semantic_groups.items():
        if any(re.sub(r"[\s\W_]+", "", marker.casefold(), flags=re.UNICODE) in compact for marker in markers):
            return goal
    if any(marker in compact for marker in ("车辆总数", "稳定定位", "稳定上传位置", "车辆数量", "终端型号", "盘点清单")):
        return "transport_asset_inventory"
    if any(marker in compact for marker in ("换班窗口", "窗口时长", "窗口内完成", "作业窗口")):
        return "implementation_window"
    if any(marker in compact for marker in ("验收指标", "验收基线", "验收效果")):
        return "acceptance_baseline"
    if any(marker in compact for marker in ("运输任务", "装卸状态", "按班次对应", "记录方式")):
        return "transport_data_mapping"
    value = compact
    return value[:120]


def _resolved_information_goals(session: Any) -> set[str]:
    requirement = getattr(session, "requirement", None)
    facts = dict(getattr(requirement, "site_facts", {}) or {})
    constraints = " ".join(str(value) for value in (
        list((getattr(session, "confirmed_constraints", {}) or {}).values())
        + list(getattr(requirement, "constraints", []) or [])
    ))
    resolved: set[str] = set()
    if getattr(requirement, "problem", None) or getattr(requirement, "goal", None):
        resolved.add("problem_priority")
    if any(key in facts for key in ("vehicle_count", "fleet_count", "vehicle_inventory")):
        resolved.add("transport_asset_inventory")
    if facts.get("vehicle_positioning_coverage"):
        resolved.add("transport_positioning_coverage")
    if facts.get("transport_data_mapping") or any(key in facts for key in ("task_recording", "loading_unloading_recording")):
        resolved.add("transport_data_mapping")
    if facts.get("implementation_window") or "换班窗口" in constraints or "施工窗口" in constraints:
        resolved.add("implementation_window")
    if facts.get("acceptance_baseline") or facts.get("acceptance_metric"):
        resolved.add("acceptance_baseline")
    if facts.get("survey_participants"):
        resolved.add("survey_participants")
    if "预算" in constraints:
        resolved.add("budget")
    return resolved


def _refresh_question_rows(session: Any) -> set[str]:
    ledger = getattr(session, "asked_questions", {}) or {}
    resolved_goals = _resolved_information_goals(session)
    facts = dict(getattr(getattr(session, "requirement", None), "site_facts", {}) or {})
    for key, raw in list(ledger.items()):
        row = dict(raw or {})
        goal = str(row.get("information_goal") or key)
        if goal in resolved_goals:
            row.update({"answered": True, "deferred": False, "status": "ANSWERED", "resolution": "CONFIRMED_STATE"})
        elif goal == "transport_data_mapping" and any(name in facts for name in ("ledger_status", "dcs_status")):
            row.update({"answered": False, "deferred": True, "status": "DEFERRED_UNKNOWN", "resolution": "INCOMPLETE_DATA_REPORTED"})
        ledger[key] = row
    session.asked_questions = ledger
    return resolved_goals


def _question_budget(goal: str, blocking: bool) -> int:
    if blocking:
        return 2
    if goal in {"implementation_window_duration", "implementation_window_type", "acceptance_baseline", "transport_data_mapping"}:
        return 2  # IMPORTANT: one follow-up is allowed when the reason is clear.
    return 1  # NON_BLOCKING: ask once, then continue with bounded advice.


def should_suppress_question(session: Any, resolution: dict[str, Any], question: str | None) -> bool:
    if not question:
        return False
    progress = getattr(session, "conversation_progress", {}) or {}
    if resolution.get("dialog_act") == "REQUEST_SUMMARY" and progress.get("advisory_plan_available"):
        # A summary is a close-out task; unresolved optional data belongs in
        # the pending list, not as another interrogation prompt.
        return True
    key = question_id(question)
    resolved_goals = _refresh_question_rows(session)
    ledger = getattr(session, "asked_questions", {}) or {}
    row = dict(ledger.get(key) or {})
    if key in resolved_goals or row.get("answered"):
        row.update({"answered": True, "deferred": False, "status": "ANSWERED", "resolution": "QUESTION_ALREADY_RESOLVED"})
        ledger[key] = row
        session.asked_questions = ledger
        progress = dict(getattr(session, "conversation_progress", {}) or {})
        progress["last_question_gate"] = {"question_id": key, "result": "QUESTION_ALREADY_RESOLVED"}
        session.conversation_progress = progress
        return True
    blocking = row.get("blocking_level") == "BLOCKING"
    if int(row.get("asked_count") or 0) >= _question_budget(key, blocking):
        row.update({"deferred": True, "status": "DEFERRED_UNKNOWN", "resolution": "QUESTION_REPETITION_BUDGET"})
        ledger[key] = row
        session.asked_questions = ledger
        progress = dict(getattr(session, "conversation_progress", {}) or {})
        progress["last_question_gate"] = {"question_id": key, "result": "QUESTION_REPETITION_BUDGET"}
        session.conversation_progress = progress
        return True
    return False


def update_conversation_progress(
    session: Any, *, resolution: dict[str, Any] | None = None,
    solution: Any = None, response_spec: dict[str, Any] | None = None,
    final_answer: str = "", next_question: str | None = None,
) -> dict[str, Any]:
    """Accumulate readiness milestones and question disposition by content."""
    resolution = resolution or {}
    progress = dict(getattr(session, "conversation_progress", {}) or {})
    requirement = getattr(session, "requirement", None)
    scope = getattr(session, "active_solution_scope", None)
    plan = solution.to_dict() if hasattr(solution, "to_dict") else (solution or {})
    # Progress is session-level: a short informational turn can carry an empty
    # solution payload even though the approved plan already exists.
    prior_progress = dict(progress)
    prior_scope = prior_progress.get("active_solution_scope")
    if prior_scope and scope and prior_scope != scope:
        # Milestones belong to the active business scope. Keep durable facts
        # and constraints, but don't carry solution readiness into a new scope.
        prior_progress = {}
    direct = plan.get("direct_answer") or {}
    phases = plan.get("phases") or direct.get("phases") or []
    risks = plan.get("risks") or direct.get("risk_summary") or []
    acceptance = plan.get("acceptance_dimensions") or []
    constraints = list(dict.fromkeys(
        list((getattr(session, "confirmed_constraints", {}) or {}).values())
        + list(getattr(requirement, "constraints", []) or [])
    ))
    current_plan_available = bool(direct or plan.get("approved_solution_direction") or phases)
    current_risk_available = bool(risks)
    current_acceptance_available = bool(acceptance)
    current_commercial_available = bool(
        plan.get("next_action") or (plan.get("constraints_effect") or {}).get("business_followup")
    )
    progress.update({
        "session_goal": getattr(requirement, "goal", None),
        "active_solution_scope": scope,
        "confirmed_facts": {
            "industry": getattr(requirement, "industry", None),
            "production_stage": getattr(requirement, "process_stage", None),
            "equipment": getattr(requirement, "equipment", None),
            "problem": getattr(requirement, "problem", None),
            "goal": getattr(requirement, "goal", None),
            **dict(getattr(requirement, "site_facts", {}) or {}),
        },
        "confirmed_constraints": constraints,
        "superseded_facts": list(getattr(session, "superseded_facts", []) or []),
        "advisory_plan_available": bool(prior_progress.get("advisory_plan_available") or current_plan_available),
        "risk_analysis_available": bool(prior_progress.get("risk_analysis_available") or current_risk_available),
        "acceptance_framework_available": bool(prior_progress.get("acceptance_framework_available") or current_acceptance_available),
        "commercial_next_step_available": bool(prior_progress.get("commercial_next_step_available") or current_commercial_available),
        "last_updated_turn": int(getattr(session, "turn_sequence", 0) or (len(getattr(session, "turns", []) or []) + 1)),
    })
    resolved_goals = _refresh_question_rows(session)
    if next_question:
        key = question_id(next_question)
        ledger = getattr(session, "asked_questions", {}) or {}
        existing = dict(ledger.get(key) or {})
        if key not in resolved_goals and not existing.get("answered"):
            is_blocking = existing.get("blocking_level") == "BLOCKING"
            level = "BLOCKING" if is_blocking else (
                "IMPORTANT" if key in {"implementation_window", "acceptance_baseline", "transport_data_mapping"} else "NON_BLOCKING"
            )
            existing.update({
                "question_id": key,
                "information_goal": key,
                "question": next_question[:180],
                "priority": "HIGH" if (response_spec or {}).get("next_question", {}).get("priority") == "HIGH" else "NORMAL",
                "blocking_level": level,
                "asked_count": int(existing.get("asked_count") or 0) + 1,
                "last_asked_turn": len(getattr(session, "turns", []) or []) + 1,
                "answered": False,
                "deferred": False,
                "status": "OPEN",
                "resolution": None,
            })
            ledger[key] = existing
            session.asked_questions = ledger
    ledger = getattr(session, "asked_questions", {}) or {}
    progress["open_questions"] = [row.get("question") for row in ledger.values() if row.get("status") == "OPEN"][:8]
    progress["blocking_unknowns"] = [row.get("question") for row in ledger.values() if row.get("blocking_level") == "BLOCKING" and row.get("status") == "OPEN"][:8]
    progress["non_blocking_unknowns"] = [row.get("question") for row in ledger.values() if row.get("blocking_level") != "BLOCKING" and row.get("status") in {"OPEN", "DEFERRED_UNKNOWN"}][:12]
    progress["resolved_questions"] = [row.get("question") for row in ledger.values() if row.get("answered")][:8]
    progress["confirmed_questions"] = sorted(resolved_goals)
    progress["answered_questions"] = [str(row.get("question_id") or key) for key, row in ledger.items() if row.get("answered")]
    progress["deferred_questions"] = [str(row.get("question_id") or key) for key, row in ledger.items() if row.get("deferred")]
    progress["blocking_questions"] = [str(row.get("question_id") or key) for key, row in ledger.items() if row.get("blocking_level") == "BLOCKING" and row.get("status") == "OPEN"]
    progress["non_blocking_questions"] = [str(row.get("question_id") or key) for key, row in ledger.items() if row.get("blocking_level") != "BLOCKING" and row.get("status") in {"OPEN", "DEFERRED_UNKNOWN"}]
    progress["last_asked_questions"] = [
        {"question_id": row.get("question_id") or key, "question": row.get("question"), "last_asked_turn": row.get("last_asked_turn")}
        for key, row in sorted(ledger.items(), key=lambda item: int((item[1] or {}).get("last_asked_turn") or 0), reverse=True)[:8]
    ]
    progress["last_high_value_question"] = next_question

    has_problem = bool(getattr(requirement, "problem", None))
    site_facts = dict(getattr(requirement, "site_facts", {}) or {})
    # Customer classification supports qualification, but it is not evidence
    # that operational discovery has happened and must not skip that stage.
    operational_facts = {key: value for key, value in site_facts.items() if key != "customer_type" and value}
    has_context = bool(operational_facts or getattr(requirement, "available_data", None))
    has_scope_constraints = bool(constraints)
    if not has_problem:
        stage = "DISCOVERY"
    elif not has_context:
        stage = "DIAGNOSIS"
    elif not has_scope_constraints:
        stage = "SCOPING"
    elif progress["advisory_plan_available"] and not (progress["risk_analysis_available"] and progress["acceptance_framework_available"]):
        stage = "ADVISORY_DESIGN"
    elif not progress["commercial_next_step_available"]:
        stage = "FEASIBILITY_AND_RISK"
    else:
        stage = "COMMERCIAL_NEXT_STEP"

    # A session's readiness milestones are cumulative. Later data questions
    # should not make the overall conversation appear to move backwards.
    previous_stage = prior_progress.get("conversation_stage")
    if previous_stage in STAGES and STAGES.index(previous_stage) > STAGES.index(stage):
        stage = previous_stage

    is_summary = resolution.get("dialog_act") == "REQUEST_SUMMARY" or resolution.get("intent") == "HISTORY_SUMMARY"
    closure_ready = bool(
        is_summary and has_problem and progress["advisory_plan_available"]
        and progress["risk_analysis_available"] and progress["acceptance_framework_available"]
        and progress["commercial_next_step_available"]
    )
    if previous_stage == "CLOSURE" and not closure_ready and is_summary is False and has_problem and progress["advisory_plan_available"]:
        # New constraints reopen commercial scoping without sending the session
        # back to discovery; the next summary can close it again.
        stage = "COMMERCIAL_NEXT_STEP"
    if closure_ready:
        stage = "CLOSURE"
    progress.update({"conversation_stage": stage, "closure_ready": closure_ready})
    progress["return_topic"] = (getattr(session, "local_dialogue_context", {}) or {}).get("return_topic")
    progress["temporary_topic_stack"] = list(getattr(session, "topic_stack", []) or [])
    progress["closure_status"] = "READY" if closure_ready else "IN_PROGRESS"
    progress["last_final_answer_length"] = len(final_answer or "")
    parts = [part.strip() for part in re.split(r"(?<=[。！？!?])\s*|\n+", final_answer or "") if part.strip()]
    phrase_memory = {
        "recent_opening_phrases": [parts[0][:24]] if parts else [],
        "recent_transition_phrases": [parts[1][:24]] if len(parts) > 1 else [],
        "recent_closing_phrases": [parts[-1][:24]] if parts else [],
    }
    for name, recent in phrase_memory.items():
        combined = list(progress.get(name) or []) + recent
        progress[name] = list(dict.fromkeys(str(item)[:24] for item in combined if item))[-3:]
    progress["advisory_plan_available"] = bool(progress["advisory_plan_available"])
    session.conversation_progress = progress
    return progress
