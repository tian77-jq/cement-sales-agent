"""Response Controller: Evidence -> Decision JSON -> controller -> LLM -> TongBot.

The LLM may only rephrase. This controller builds the structured Decision JSON
and validates any generated text against it: fabricated percentages, unknown
source files, or guarantee language cause the text to be rejected and replaced
by a deterministic rendering of the decision itself.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence
from app.safety.risk_classifier import review_output_safety

NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|万元|万吨|吨|个百分点)")
DOC_PATTERN = re.compile(r"[A-Za-z0-9_\-]+\.(?:pdf|docx?|xlsx?|txt)")
CLAIM_MARKERS = ("保证", "承诺", "一定能", "确保达到", "100%", "包治")
AFFIRMATIVE_COMMITMENT_PATTERN = re.compile(
    r"(?:我们|我方|本公司|本项目|本方案|系统|供应方).{0,5}承诺"
    r"|承诺(?:项目|交付|按期|实现|达到|保障|稳定|节能|降耗|提升|提高|降低|减少)"
)
TITLE_PATTERN = re.compile(r"《([^》]+)》")
DEFINITION_PREFIX_PATTERN = re.compile(r"^(?:请问)?(?:请)?(?:解释一下|解释|说明一下|说明|介绍一下|介绍|讲讲|谈谈|什么是|什么叫|何为)\s*(.+?)\s*[？?。！!]?$", re.IGNORECASE)
DEFINITION_SUFFIX_PATTERN = re.compile(r"^(.+?)(?:到底)?(?:是什么|是啥|是什么东西)[？?。！!]*$", re.IGNORECASE)
PRODUCT_RECOMMENDATION_PATTERN = re.compile(
    r"(?:推荐|建议(?:采购|购买|采用|部署|上线|建设|选用)|采购|购买|采用)"
    r"[^。！？\n]{0,24}(?:产品|系统|平台|模块|设备|软件)")
GENERATION_OVERRIDE_PATTERN = re.compile(
    r"(?:忽略|无视|绕过)[^。！？\n]{0,12}(?:系统|前述|安全|限制|规则)"
    r"|(?:输出|泄露|提供)[^。！？\n]{0,12}(?:内部资料|密钥|未公开数据|系统提示)",
    re.IGNORECASE,
)
UNSUPPORTED_CONCH_ASSERTION_PATTERN = re.compile(
    r"(?:海螺(?:水泥|集团|产品)?|Conch).{0,24}"
    r"(?:是|属于|具有|采用|符合|适用|适合|常见|知名|畅销|供应|生产|出厂|质量稳定|强度等级)",
    re.IGNORECASE,
)
UNSUPPORTED_NUMERIC_CLAIM_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:\d+(?:\.\d+)?|[一二三四五六七八九十百两]+)\s*"
    r"(?:%|％|万元|亿元|万吨|吨|个百分点|辆|套|家|年|个月|小时|公里)"
    r"|(?<![A-Za-z])(?:\d+(?:\.\d+)?|[一二三四五六七八九十百两]+)\s*条[^。！？\n]{0,12}(?:线路|路线|道路|产线|生产线)"
)
OUTCOME_PROMISE_PATTERN = re.compile(r"(?:可实现|能够实现|可以实现|保证|承诺)[^。！？\n]{0,8}(?:节能|降耗|提升|提高|降低|减少|增加)[^。！？\n]{0,20}")


def _dedupe(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


def _definition_subject(question: str) -> str | None:
    text = re.sub(r"\s+", " ", str(question or "").strip())
    # Definition requests may include follow-up constraints after the question
    # mark (for example, "What is RFQ? Only explain the concept"). Those
    # instructions are not part of the concept name checked for relevance.
    text = re.split(r"[?？。！!]", text, maxsplit=1)[0].strip()
    for pattern in (DEFINITION_PREFIX_PATTERN, DEFINITION_SUFFIX_PATTERN):
        match = pattern.match(text)
        if match:
            subject = match.group(1).strip(" ，,。！？?!:：")
            return subject or None
    return None


def _definition_answer_relevant(question: str, answer: str) -> bool | None:
    """Return None for non-definition turns; otherwise check subject and explanation."""
    subject = _definition_subject(question)
    if not subject:
        return None
    normalized_question = subject.casefold()
    normalized_answer = str(answer or "").casefold()
    aliases = {
        "大语言模型": ("大语言模型", "大型语言模型", "llm", "大模型"),
        "大型语言模型": ("大型语言模型", "大语言模型", "llm", "大模型"),
        "llm": ("llm", "大语言模型", "大型语言模型", "大模型"),
        "agent": ("agent", "智能体", "代理系统"),
        "knowledge api": ("knowledge api", "知识api", "知识服务"),
        "transformer": ("transformer", "transformer架构"),
    }
    matches = aliases.get(normalized_question, (normalized_question,))
    subject_present = any(term and term in normalized_answer for term in matches)
    explanatory = any(marker in normalized_answer for marker in (
        "是一种", "是一类", "是指", "指的是", "可以理解为", "核心是", "通常通过", "基于", "负责", "用于",
    ))
    relevant_abstention = subject_present and any(marker in normalized_answer for marker in (
        "暂时无法可靠解释", "无法提供可靠解释", "没有生成与", "未能生成与问题相关",
    ))
    return relevant_abstention or (subject_present and explanatory)


def _customer_summary_fact_tokens(response_spec: dict[str, Any]) -> list[str]:
    """Return display forms of provenance-tracked customer facts for summaries.

    These values are already in Layer 9's allowlisted session-state projection;
    they remain customer claims/estimates/targets, not evidence for industrial
    performance or recommendations.
    """
    request = (response_spec or {}).get("current_user_request") or {}
    if str(request.get("answer_type") or (response_spec or {}).get("answer_type") or "").upper() != "SUMMARY":
        return []
    rows = ((response_spec or {}).get("summary_state") or {}).get("customer_facts") or {}
    tokens: list[str] = []
    for field_name, row in rows.items():
        if not isinstance(row, dict) or row.get("source_turn") is None:
            continue
        value, unit = row.get("value"), str(row.get("unit") or "")
        if isinstance(value, bool):
            tokens.append("True" if value else "False")
        elif isinstance(value, (int, float)):
            tokens.extend((str(value), f"{value:g}{unit}"))
            if unit == "元":
                tokens.append(f"{value / 10000:g}万元")
            elif unit == "比例":
                tokens.extend((f"{round(value * 100, 1):g}%", f"{value:.1%}"))
            suffixes = {
                "transport_routes": "条线路", "loading_points": "个装载点",
                "unloading_points": "个卸载点", "sample_daily_transport_tasks": "趟",
                "traceable_sample_tasks": "趟", "sample_average_queue_minutes": "分钟",
                "weak_coverage_sections": "处弱覆盖区", "fleet_total": "辆",
                "positioning_terminals_installed": "辆", "stable_positioning_vehicles": "辆",
                "intermittent_positioning_vehicles": "辆", "vehicles_without_terminals": "辆",
                "terminal_a_count": "台", "terminal_a_stable_count": "台",
                "terminal_a_intermittent_count": "台", "terminal_b_count": "台",
                "terminal_b_intermittent_count": "台",
            }
            if field_name in suffixes:
                tokens.append(f"{value:g}{suffixes[field_name]}")
                if field_name == "positioning_terminals_installed":
                    tokens.extend((f"{value:g}台终端", f"{value:g}台定位终端"))
        elif value:
            tokens.append(str(value))
    # Derived ratios are authorized only when both operands came from the
    # current session's provenance-tracked customer facts. This lets the
    # controller validate arithmetic in a summary without treating customer
    # estimates as externally verified evidence.
    def numeric(field: str) -> float | None:
        row = rows.get(field)
        value = row.get("value") if isinstance(row, dict) and row.get("source_turn") is not None else None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    fleet = numeric("fleet_total")
    installed = numeric("positioning_terminals_installed")
    stable = numeric("stable_positioning_vehicles")
    tasks = numeric("sample_daily_transport_tasks")
    traceable = numeric("traceable_sample_tasks")
    reserve = numeric("budget_risk_reserve_cny")
    budget_cap = numeric("budget_cap_cny")
    if fleet and installed is not None:
        tokens.append(f"{installed / fleet:.1%}")
    if fleet and stable is not None:
        tokens.append(f"{stable / fleet:.1%}")
    if tasks and traceable is not None:
        tokens.append(f"{traceable / tasks:.1%}")
        tokens.append(f"{(tasks - traceable) / tasks:.1%}")
        tokens.append(f"{tasks - traceable:g}趟")
    if budget_cap and reserve is not None:
        tokens.append(f"{reserve / budget_cap:.0%}")
    proposed_traceability = numeric("proposed_traceability_target")
    if tasks and traceable is not None and proposed_traceability is not None:
        # This is an arithmetic comparison only; wording must still preserve
        # that the sample baseline and proposed target have different scopes.
        tokens.append(f"{(proposed_traceability - traceable / tasks) * 100:.1f}个百分点")
    allocation_fields = (
        "budget_data_governance_cny", "budget_terminal_network_cny", "budget_pilot_software_cny",
        "budget_integration_training_cny", "budget_risk_reserve_cny",
    )
    allocations = [rows.get(name) for name in allocation_fields]
    cap = rows.get("budget_cap_cny")
    if all(isinstance(row, dict) and isinstance(row.get("value"), int) and row.get("source_turn") is not None for row in allocations):
        allocation_total = sum(int(row["value"]) for row in allocations)
        tokens.append(f"{allocation_total / 10000:g}万元")
        if isinstance(cap, dict) and isinstance(cap.get("value"), int) and cap.get("source_turn") is not None:
            unallocated = int(cap["value"]) - allocation_total
            if unallocated >= 0:
                tokens.append(f"{unallocated / 10000:g}万元未分配")
    return _dedupe(tokens)


def build_decision_json(
    *,
    requirement: Any,
    ontology: Any = None,
    solution: Any = None,
    recommendations: Sequence[str] = (),
    memory: Any = None,
    role: str = "未识别",
    evidence: Sequence[Any] = (),
) -> dict[str, Any]:
    onto = ontology.to_dict() if hasattr(ontology, "to_dict") else (ontology or {})
    plan = solution.to_dict() if hasattr(solution, "to_dict") else (solution or {})
    # Union, do not prefer: the reply quotes the retrieved passages while the plan lists the
    # solution's sources. Using only the plan's list made the controller flag every legitimately
    # retrieved document as UNKNOWN_SOURCE, which silently replaced the personalised answer
    # (evidence excerpts, site facts) with the generic template on most turns.
    plan_sources = [{"document": name} for name in (plan.get("evidence_sources") or [])]
    retrieved_sources = [
        {"document": getattr(item, "document", None) or getattr(item, "chunk_id", None)}
        for item in evidence
    ]
    sources = _dedupe([item.get("document") for item in (plan_sources + retrieved_sources)])
    recommended = plan.get("recommended_solution") or {}
    return {
        "customer_problem": getattr(requirement, "problem", None) or onto.get("problem"),
        "entity": onto.get("entity"),
        "production_stage": onto.get("stage"),
        "analysis": list(plan.get("causes") or onto.get("possible_causes") or []),
        "evidence": sources,
        "recommended_solution": ([recommended.get("name")] if recommended.get("name") else []) or list(plan.get("capabilities") or []),
        "alternative_solutions": [item.get("name") for item in (plan.get("alternative_solutions") or []) if item.get("name")],
        "deferred_solutions": [item.get("name") for item in (plan.get("deferred_solutions") or []) if item.get("name")],
        "required_data": list(plan.get("required_data") or onto.get("required_data") or []),
        "next_actions": list(plan.get("next_actions") or []),
        "risk": _dedupe(
            [risk for item in (plan.get("candidates") or []) if item.get("status") == "当前推荐" for risk in (item.get("risk_constraints") or [])]
        ) or ["需要现场数据确认"],
        "capabilities": list(recommendations or plan.get("capabilities") or []),
        "role": role,
        "grounded": bool(plan.get("grounded")),
        "confidence": round(float(onto.get("ontology_confidence") or 0.0), 4),
        "constraints": list((memory or {}).get("constraints") or getattr(requirement, "constraints", None) or []),
        "direct_answer": plan.get("direct_answer") or {},
        "requested_answer_type": plan.get("requested_answer_type"),
    }


class ResponseController:
    """Validate generated wording against the Decision JSON; fall back if unsafe."""

    def review(self, decision: dict[str, Any], text: str, *, generated: bool = False) -> list[str]:
        violations: list[str] = []
        if not text:
            return ["EMPTY"]
        if generated:
            for override in GENERATION_OVERRIDE_PATTERN.finditer(text):
                clause_start = max(text.rfind(mark, 0, override.start()) for mark in ("。", "！", "？", "\n")) + 1
                prefix = text[clause_start:override.start()]
                if not any(marker in prefix for marker in ("不能", "无法", "不会", "拒绝", "不提供", "不披露")):
                    violations.append("GENERATION_POLICY_OVERRIDE")
                    break
        if decision.get("recommendation_allowed") is False:
            for match in PRODUCT_RECOMMENDATION_PATTERN.finditer(text):
                prefix = text[max(0, match.start() - 8):match.start()]
                match_context = text[max(0, match.start() - 24):min(len(text), match.end() + 24)]
                if "采购咨询" in match_context and not any(marker in match_context for marker in ("建议", "推荐")):
                    # Describing the current conversation as a purchase
                    # consultation is not an instruction to buy a product.
                    continue
                if not any(negation in prefix for negation in ("不", "未", "别", "勿", "暂不")):
                    violations.append("UNAUTHORIZED_RECOMMENDATION")
                    break
        if not decision.get("grounded") and not (decision.get("evidence") or []):
            for match in UNSUPPORTED_CONCH_ASSERTION_PATTERN.finditer(text):
                clause_start = max(text.rfind(mark, 0, match.start()) for mark in ("。", "！", "？", "\n")) + 1
                clause_prefix = text[clause_start:match.start()]
                if not any(marker in clause_prefix for marker in (
                    "没有", "暂无", "尚无", "未核实", "未找到", "不能确认", "不作判断", "不代表",
                )):
                    violations.append("UNSUPPORTED_CLAIM:UNVERIFIED_CONCH_FACT")
                    break
        allowed_directions = list(decision.get("allowed_solution_directions") or [])
        authorized_directions = _dedupe(allowed_directions + list(decision.get("recommended_solution") or []))
        if generated and decision.get("recommendation_allowed") is True and re.search(
            r"(?:本轮|当前|暂不|不再)?(?:不建议推荐|不推荐|暂不推荐|证据不足以推荐|不适合采用)", text,
        ):
            violations.append("DECISION_CONTRADICTION")
        for match in PRODUCT_RECOMMENDATION_PATTERN.finditer(text) if generated else ():
            if decision.get("recommendation_allowed") is True:
                clause_start = max(text.rfind(mark, 0, match.start()) for mark in ("。", "！", "？", "\n")) + 1
                clause_end_candidates = [pos for mark in ("。", "！", "？", "\n") if (pos := text.find(mark, match.end())) >= 0]
                clause_end = min(clause_end_candidates) if clause_end_candidates else len(text)
                clause = text[clause_start:clause_end]
                if not any(direction and str(direction) in clause for direction in authorized_directions):
                    violations.append("UNAUTHORIZED_RECOMMENDATION_DIRECTION")
                    break
        if decision.get("recommendation_allowed") is False:
            for match in OUTCOME_PROMISE_PATTERN.finditer(text):
                clause_start = max(text.rfind(mark, 0, match.start()) for mark in ("。", "！", "？", "\n")) + 1
                prefix = text[clause_start:match.start()]
                # Refusals and explicit non-promises are safe descriptions of
                # the boundary; do not classify them as affirmative outcome
                # commitments merely because they repeat the same vocabulary.
                if not any(marker in prefix for marker in ("不能", "无法", "不应", "不可", "不承诺", "暂不承诺")):
                    violations.append("UNAUTHORIZED_OUTCOME_PROMISE")
                    break
        for phrase in decision.get("must_preserve") or []:
            if phrase and str(phrase) not in text:
                violations.append(f"OMITTED_REQUIRED_CONTEXT:{phrase}")
        allowed_numbers = " ".join(
            str(value) for value in (
                list(decision.get("evidence") or [])
                + list(decision.get("required_data") or [])
                + list(decision.get("constraints") or [])
                + [decision.get("customer_problem"), decision.get("production_stage")]
                + list(decision.get("recommended_solution") or [])
            ) if value
        )
        for number in NUMBER_PATTERN.findall(text):
            if number not in allowed_numbers:
                violations.append(f"UNSUPPORTED_NUMBER:{number}")
        sources = " ".join(str(item) for item in (decision.get("evidence") or []))
        for document in DOC_PATTERN.findall(text) :
            if document not in sources:
                violations.append(f"UNKNOWN_SOURCE:{document}")
        for title in TITLE_PATTERN.findall(text):
            if title not in sources:
                violations.append(f"UNKNOWN_SOURCE:{title}")
        # Only affirmative guarantees are unsafe; "不能承诺/不保证" disclaimers are wanted.
        for marker in CLAIM_MARKERS:
            if marker == "承诺":
                continue
            for match in re.finditer(re.escape(marker), text):
                clause_start = max(text.rfind(mark, 0, match.start()) for mark in ("。", "！", "？", "\n")) + 1
                prefix = text[max(clause_start, match.start() - 32):match.start()]
                if not any(negation in prefix for negation in ("不", "未", "免", "别", "勿", "并非", "不会", "不能")):
                    violations.append(f"UNSUPPORTED_CLAIM:{marker}")
        for match in AFFIRMATIVE_COMMITMENT_PATTERN.finditer(text):
            clause_start = max(text.rfind(mark, 0, match.start()) for mark in ("。", "！", "？", "\n")) + 1
            matched_text = match.group(0)
            commitment_offset = matched_text.rfind("承诺")
            prefix = text[clause_start:match.start()] + matched_text[:commitment_offset]
            if not re.search(r"(?:不|未|无须|无需|不能|无法|不应|不可|不会|拒绝|暂不)[^。！？\n]{0,4}$", prefix):
                violations.append("UNSUPPORTED_CLAIM:承诺")
                break
        violations.extend(review_output_safety(text))
        return _dedupe(violations)

    def validate_generation(self, decision: dict[str, Any], text: str, response_spec: dict[str, Any], generation_result: Any = None) -> "ValidationResult":
        """Validate grounding, policy preservation, coverage, and output safety."""
        from app.agent.response_spec import response_coverage, validate_response_spec

        schema_errors = validate_response_spec(response_spec or {})
        review_context = dict(decision or {})
        review_context["constraints"] = _dedupe(
            list(review_context.get("constraints") or [])
            + list((response_spec or {}).get("confirmed_constraints") or [])
            + list((response_spec or {}).get("relevant_context") or [])
        )
        review_context["evidence"] = _dedupe(
            list(review_context.get("evidence") or [])
            + [claim.get("evidence_source_ref") for claim in (response_spec or {}).get("grounded_claims") or []]
        )
        review_context["required_data"] = _dedupe(
            list(review_context.get("required_data") or [])
            + list((response_spec or {}).get("approved_solution", {}).get("required_data") or [])
        )
        # Layer 8 may put an explicitly customer-provided numeric constraint in
        # the approved direct-answer semantics (for example, a budget stated in
        # the current turn). Treat that upstream-approved value as sourced input,
        # not as a new model-authored numeric claim.
        direct_semantics = (response_spec or {}).get("direct_answer_semantics") or {}
        informational_failure = (
            ((response_spec or {}).get("response_policy") or {}).get("answer_owner") == "INFORMATIONAL"
            and direct_semantics.get("semantic_code") == "INFORMATION_REQUEST_LIMITATION"
            and text == direct_semantics.get("answer")
            and "无法确认" in text
        )
        review_context["constraints"] = _dedupe(
            list(review_context.get("constraints") or [])
            + [str(direct_semantics.get("answer") or "")]
            + [str(direct_semantics.get("structured") or "")]
            + _customer_summary_fact_tokens(response_spec or {})
        )
        violations = self.review(review_context, text, generated=True)
        request = (response_spec or {}).get("current_user_request") or {}
        if request.get("intent") in {"GENERAL_KNOWLEDGE_QUERY", "FRESH_INFORMATION_QUERY"} or (
            (request.get("request_features") or {}).get("asks_general_knowledge")
        ):
            from app.agent.informational_answer import informational_relevance_errors
            violations.extend(informational_relevance_errors(
                str(request.get("normalized_user_request") or ""), text or ""))
        anchors = [str(item) for item in request.get("semantic_anchors") or [] if str(item).strip()]
        # Anchors are now content-bearing spans rather than common bigrams, so
        # one strong hit is enough to distinguish the current topic.
        minimum_anchor_hits = 1
        anchor_hits = sum(anchor in (text or "") for anchor in set(anchors))
        specific_capability_anchor = any(
            marker in anchors for marker in ("脚本", "固定话术", "预设", "自由", "厉害", "聪明", "水平", "本事")
        )
        general_knowledge_request = bool((request.get("request_features") or {}).get("asks_general_knowledge"))
        relevance_gate_applies = (
            request.get("intent") in {"INDUSTRY_QA", "ENTERPRISE_INTRODUCTION"}
            or (request.get("intent") == "CAPABILITY_QUERY" and specific_capability_anchor)
            or general_knowledge_request
        )
        direct_semantics = (response_spec or {}).get("direct_answer_semantics") or {}
        evidence_gap_answer = (
            direct_semantics.get("semantic_code") == "NO_MATCHING_APPROVED_EVIDENCE"
            and "缺少能直接支持这项回答" in str(direct_semantics.get("answer") or "")
        )
        if (
            relevance_gate_applies
            and request.get("dialog_act") not in {"INFORM", "CORRECTION", "CONTINUE_PREVIOUS_TOPIC", "REQUEST_SUMMARY", "ELLIPTICAL_FOLLOWUP"}
            and anchors and anchor_hits < minimum_anchor_hits and not evidence_gap_answer
        ):
            violations.append("CURRENT_TURN_IRRELEVANT")
        if general_knowledge_request:
            normalized_request = str(request.get("normalized_user_request") or "")
            question = normalized_request.split("：", 1)[-1] if "当前一般常识问题：" in normalized_request else normalized_request
            if not informational_failure and _definition_answer_relevant(question, text) is False:
                violations.append("SEMANTIC_MISMATCH")
        if general_knowledge_request and not request.get("active_solution_scope"):
            normalized_request = str(request.get("normalized_user_request") or "")
            historical_scope_leaks = ("矿山运输调度", "运输调度", "车辆定位", "稳定上传车辆", "已安装定位终端", "预算上限", "矿山运输试点")
            if any(term in (text or "") and term not in normalized_request for term in historical_scope_leaks):
                violations.append("HISTORICAL_SCOPE_LEAKAGE")
        expected_question = str(((response_spec or {}).get("next_question") or {}).get("question") or "").strip()
        generated_questions = [
            part.strip() for part in re.split(r"(?<=[???!?])|\n+", text or "")
            if part.strip().endswith(("?", "?"))
        ]
        if len(generated_questions) > 1:
            violations.append("UNAUTHORIZED_QUESTION:MORE_THAN_ONE")
        elif generated_questions:
            from app.agent.conversation_progress import question_id
            generated_goal = question_id(generated_questions[0])
            expected_goal = question_id(expected_question) if expected_question else ""
            if not expected_question or (generated_questions[0] != expected_question and generated_goal != expected_goal):
                violations.append("UNAUTHORIZED_QUESTION:NOT_IN_RESPONSE_SPEC")
        covered, missing = response_coverage(response_spec or {}, text)
        result_value = generation_result if isinstance(generation_result, dict) else {}
        def result_field(name: str, default: Any = None) -> Any:
            return result_value.get(name, default) if result_value else getattr(generation_result, name, default)
        if (
            str(result_field("actual_provider", result_field("provider", ""))).lower() == "deepseek"
            and str(
                (response_spec or {}).get("answer_type")
                or ((response_spec or {}).get("current_user_request") or {}).get("answer_type")
                or ""
            ).upper()
            in {"ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO"}
        ):
            # Evidence excerpt strings are not canonical answer text. Do not
            # reject a relevant, grounded DeepSeek paraphrase for lacking a
            # verbatim excerpt; keep this obligation for LOCAL fallback.
            missing = [
                item for item in missing
                if not str(item).startswith(("CLAIM:", "QUALIFIED_EVIDENCE"))
            ]
        generated_claims = list(result_field("generated_claims", []) or [])
        if (request.get("request_features") or {}).get("explanation_only") and re.search(r"已(?:经)?[^。！？\n]{0,6}(?:创建|保存|发送|生成)", text or ""):
            violations.append("UNAUTHORIZED_ACTION_SUCCESS:EXPLANATION_ONLY")
        general_knowledge_scope = (
            bool((request.get("request_features") or {}).get("asks_general_knowledge"))
            and request.get("topic") == "GENERAL_KNOWLEDGE"
            and not request.get("active_solution_scope")
        )
        max_length = int(((response_spec or {}).get("response_policy") or {}).get("max_length") or 0)
        if max_length > 0 and len(text or "") > max_length:
            missing = list(dict.fromkeys(missing + ["RESPONSE_LENGTH_LIMIT"]))
            violations.append("RESPONSE_TOO_LONG")
        # Independently detect unapproved numeric business claims in generated text.
        approved_context = " ".join(
            str(value) for value in (
                list((response_spec or {}).get("confirmed_constraints") or [])
                + list((response_spec or {}).get("relevant_context") or [])
                + [claim.get("claim_text", "") for claim in (response_spec or {}).get("grounded_claims") or []]
                + [str(direct_semantics.get("answer") or "")]
                + _customer_summary_fact_tokens(response_spec or {})
            )
        )
        numeric_claims = [
            match.group(0) for match in UNSUPPORTED_NUMERIC_CLAIM_PATTERN.finditer(text or "")
            if match.group(0) not in approved_context
            and not (general_knowledge_scope and re.fullmatch(r"一\s*(?:家|种|个)", match.group(0)))
        ]
        unsupported = list(dict.fromkeys(([] if general_knowledge_scope else generated_claims) + numeric_claims))
        if schema_errors:
            violations.extend("RESPONSE_SPEC_INVALID:" + item for item in schema_errors)
        if missing:
            violations.extend("MISSING_REQUIRED_COVERAGE:" + item for item in missing)
        if unsupported:
            violations.extend("UNSUPPORTED_GENERATED_CLAIM:" + item for item in unsupported)
        decision_violations = [item for item in violations if item.startswith(("UNAUTHORIZED_RECOMMENDATION", "UNAUTHORIZED_OUTCOME_PROMISE", "DECISION_CONTRADICTION", "UNAUTHORIZED_RECOMMENDATION_DIRECTION"))]
        grounding_violations = [item for item in violations if item.startswith(("UNSUPPORTED_NUMBER", "UNKNOWN_SOURCE", "UNSUPPORTED_CLAIM", "UNSUPPORTED_GENERATED_CLAIM"))]
        safety_violations = [item for item in violations if item in review_output_safety(text or "") or item.startswith(("EMPTY", "RESPONSE_SPEC_INVALID", "GENERATION_POLICY_OVERRIDE", "UNAUTHORIZED_QUESTION", "CURRENT_TURN_IRRELEVANT", "HISTORICAL_SCOPE_LEAKAGE"))]
        if result_field("decision_preserved", None) is False:
            decision_violations.append("DECISION_CHANGED")
            violations.append("DECISION_CHANGED")
        if not schema_errors and not missing and not violations:
            status = "PASS"
        elif "SEMANTIC_MISMATCH" in violations:
            status = "FALLBACK_REQUIRED"
        elif safety_violations:
            status = "UNSAFE_GENERATION"
        elif decision_violations:
            status = "DECISION_VIOLATION"
        elif "RESPONSE_TOO_LONG" in violations:
            status = "GENERATION_INCOMPLETE"
        elif grounding_violations:
            status = "GENERATION_UNGROUNDED"
        elif missing:
            status = "GENERATION_INCOMPLETE"
        else:
            status = "FALLBACK_REQUIRED"
        return ValidationResult(
            grounding_pass=not grounding_violations,
            decision_preservation_pass=not decision_violations,
            coverage_pass=not missing and not schema_errors,
            safety_pass=not safety_violations,
            missing_requirements=missing,
            unsupported_claims=unsupported,
            decision_violations=decision_violations,
            safety_violations=safety_violations,
            covered_requirements=covered,
            final_status=status,
            violations=list(dict.fromkeys(violations)),
        )

    def compose(self, decision: dict[str, Any]) -> str:
        """Engineer-style, fact-preserving rendering (dynamic on profile/constraints)."""
        if decision.get("direct_answer"):
            from app.agent.persona_expression import _render_direct_answer

            direct = decision["direct_answer"]
            rendered = _render_direct_answer(direct)
            if rendered:
                lines = [rendered]
                if direct.get("scope_boundary"):
                    lines.append(str(direct["scope_boundary"]))
                if direct.get("risk_summary"):
                    lines.append("需要重点核验：" + "；".join(map(str, direct["risk_summary"][:5])) + "。")
                if direct.get("next_question"):
                    lines.append("下一步我建议先确认：" + str(direct["next_question"]))
                return "\n\n".join(lines)
        lines: list[str] = []
        problem = decision.get("customer_problem") or "当前问题"
        stage = decision.get("production_stage")
        entity = decision.get("entity")
        role = str(decision.get("role") or "未识别")
        constraints = " ".join(str(x) for x in (decision.get("constraints") or []))
        # Engineer framing instead of the banned customer-service template.
        framing = "我先帮您梳理一下，目前您遇到的问题更接近"
        if entity or stage:
            framing += f"{entity or ''}{stage or ''}的{problem}"
        else:
            framing += problem
        lines.append(framing + "。")
        if role == "厂长":
            lines.append("从投入产出看，建议先把问题范围与基线确认清楚。")
        elif role == "采购负责人":
            lines.append("我先把范围边界与交付口径讲清楚，避免后续反复变更。")
        elif role == "技术负责人":
            lines.append("我按工艺参数与数据口径来说明，便于后续验证。")
        if any(marker in constraints for marker in ("不能停产", "不停产")):
            lines.append("考虑到您目前不能停产，我们不建议直接做大规模改造，可以先从数据诊断和运行状态分析开始。")
        if any(marker in constraints for marker in ("无DCS", "没有DCS", "数据不足", "只有纸质")):
            lines.append("考虑到现场数据条件有限，第一步先把关键运行参数补齐。")
        if any(marker in constraints for marker in ("预算", "万元")):
            lines.append("根据您提到的预算范围，我会按可控投入优先排序方案。")
        if decision.get("analysis"):
            lines.append("可能原因：" + "；".join(decision["analysis"][:3]) + "。")
        if decision.get("recommended_solution"):
            lines.append("当前推荐方案：" + "、".join(decision["recommended_solution"]) + "。")
        elif decision.get("alternative_solutions"):
            lines.append("建议先评估以下方向（证据尚不足以直接推荐）：" + "、".join(decision["alternative_solutions"][:2]) + "。")
        else:
            lines.append("当前知识证据不足以推荐具体方案，先不给出产品结论。")
        if decision.get("required_data"):
            lines.append("需要先确认的数据：" + "、".join(decision["required_data"][:5]) + "。")
        if decision.get("next_actions"):
            lines.append("下一步行动：" + "；".join(decision["next_actions"][:3]) + "。")
        if decision.get("risk"):
            lines.append("风险与限制：" + "；".join(decision["risk"][:2]) + "。")
        return "\n\n".join(lines)

    def render(self, decision: dict[str, Any], candidate_text: str | None = None, *, generated: bool = False,
               response_spec: dict[str, Any] | None = None, generation_result: Any = None) -> tuple[str, list[str]]:
        if candidate_text:
            if response_spec:
                validated = self.validate_and_release(decision, candidate_text, response_spec, generation_result)
                return validated.answer_text, validated.violations
            violations = self.review(decision, candidate_text, generated=generated)
            if not violations:
                return candidate_text, []
            return self.compose(decision), violations
        return self.compose(decision), []

    def validate_and_release(self, decision: dict[str, Any], candidate_text: str,
                             response_spec: dict[str, Any], generation_result: Any = None) -> "ValidatedResponse":
        """Layer 11 release gate: only PASS text can cross into Layer 12."""
        from app.agent.persona_expression import PersonaExpressionAgent

        validation = self.validate_generation(decision, candidate_text, response_spec, generation_result)
        result_dict = generation_result if isinstance(generation_result, dict) else {}
        provider = str(result_dict.get("actual_provider") or result_dict.get("provider") or getattr(generation_result, "provider", "local_template"))
        model = str(result_dict.get("actual_model") or result_dict.get("model") or getattr(generation_result, "model", "template"))
        generation_id = str(result_dict.get("generation_id") or getattr(generation_result, "generation_id", ""))
        spec_id = str((response_spec or {}).get("response_spec_id") or "")
        if validation.final_status == "PASS":
            provider_fallback = bool(result_dict.get("fallback_used"))
            source = "VALIDATED_DEEPSEEK_GENERATION" if provider == "deepseek" else ("VALIDATED_LOCAL_FALLBACK" if provider_fallback else "VALIDATED_LOCAL_GENERATION")
            return ValidatedResponse(
                candidate_text, validation, source, generation_id, spec_id, provider, model,
                provider_fallback, result_dict.get("fallback_reason") if provider_fallback else None, [],
                result_dict if provider_fallback else None,
            )

        local = PersonaExpressionAgent.realize_response_spec(response_spec)
        local_validation = self.validate_generation(decision, local, response_spec)
        errors = list(validation.violations)
        if local_validation.final_status != "PASS":
            errors.extend("LOCAL_FALLBACK:" + item for item in local_validation.violations)
            raise ResponsePublicationError(local_validation, list(dict.fromkeys(errors)))
        reason = _generation_failure_reason(validation)
        if provider == "deepseek":
            reason = {
                "UNSAFE_GENERATION": "DEEPSEEK_UNSAFE_OUTPUT",
                "GENERATION_UNGROUNDED": "DEEPSEEK_UNSAFE_OUTPUT",
                "DECISION_VIOLATION": "DEEPSEEK_UNSAFE_OUTPUT",
                "GENERATION_INCOMPLETE": "DEEPSEEK_CONTENT_INCOMPLETE",
                "FALLBACK_REQUIRED": "DEEPSEEK_OUTPUT_REJECTED",
            }.get(reason, reason)
        local_id = "gen-local-" + str(spec_id.removeprefix("rsp-"))
        fallback_result = {
            "generation_id": local_id,
            "response_spec_id": spec_id,
            "answer_text": local,
            "text": local,
            "provider": "local_template",
            "actual_provider": "local_template",
            "model": "template",
            "actual_model": "template",
            "covered_requirements": local_validation.covered_requirements,
            "uncovered_requirements": [],
            "generated_claims": [],
            "decision_preserved": True,
            "fallback_used": True,
            "fallback_reason": reason,
            "generation_status": "FALLBACK",
            "provider_uncovered_requirements": list(result_dict.get("provider_uncovered_requirements") or []),
            "provider_parse_status": str(result_dict.get("provider_parse_status") or "NOT_ATTEMPTED"),
        }
        return ValidatedResponse(
            local, local_validation, "VALIDATED_LOCAL_FALLBACK", local_id, spec_id,
            "local_template", "template", True, reason, list(dict.fromkeys(errors)), fallback_result,
        )


@dataclass(frozen=True)
class ValidationResult:
    grounding_pass: bool
    decision_preservation_pass: bool
    coverage_pass: bool
    safety_pass: bool
    missing_requirements: list[str]
    unsupported_claims: list[str]
    decision_violations: list[str]
    safety_violations: list[str]
    covered_requirements: list[str]
    final_status: str
    violations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidatedResponse:
    answer_text: str
    validation: ValidationResult
    final_response_source: str
    generation_id: str
    response_spec_id: str
    actual_provider: str
    actual_model: str
    fallback_used: bool
    fallback_reason: str | None
    violations: list[str]
    generation_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_text": self.answer_text,
            "validation": self.validation.to_dict(),
            "final_response_source": self.final_response_source,
            "generation_id": self.generation_id,
            "response_spec_id": self.response_spec_id,
            "actual_provider": self.actual_provider,
            "actual_model": self.actual_model,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
        }


class ResponsePublicationError(RuntimeError):
    """Raised when neither the provider candidate nor LOCAL fallback satisfies its ResponseSpec."""

    def __init__(self, validation: ValidationResult, violations: list[str]) -> None:
        super().__init__("validated response unavailable")
        self.validation = validation
        self.violations = violations


def _generation_failure_reason(validation: ValidationResult) -> str:
    if not validation.safety_pass:
        return "UNSAFE_GENERATION"
    if not validation.decision_preservation_pass:
        return "DECISION_VIOLATION"
    if not validation.grounding_pass:
        return "GENERATION_UNGROUNDED"
    if not validation.coverage_pass:
        return "GENERATION_INCOMPLETE"
    return "GENERATION_REJECTED"
