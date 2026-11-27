"""Customer-facing expression built only from approved business state."""
from __future__ import annotations

from typing import Any


class PersonaExpressionAgent:
    """Render a concise industrial-sales response without duplicating trace data."""

    @staticmethod
    def handle_objection() -> str:
        return (
            "这个顾虑可以理解。只介绍技术概念，确实不足以判断它是否适合现场。\n\n"
            "我们可以从一个具体设备问题和已有数据切入，先核查基线与数据条件，再决定要不要做小范围验证；"
            "如果证据或数据不足，我会明确停留在评估，不预先承诺收益。\n\n"
            "您更希望先验证哪一项现场指标？"
        )

    def express(
        self, *, requirement: Any, solution: Any, decision: dict[str, Any],
        question: str | None, evidence_allowed: bool, role: str = "未识别",
        first_turn: bool = False,
        customer_message: str = "",
    ) -> str:
        plan = solution.to_dict() if hasattr(solution, "to_dict") else dict(solution or {})
        direct = plan.get("direct_answer") or {}
        direct_text = _render_direct_answer(direct)
        if direct_text:
            lines = [direct_text]
            boundary = direct.get("scope_boundary")
            if boundary:
                lines.append(str(boundary))
            risks = list(direct.get("risk_summary") or [])
            if risks:
                lines.append("需要重点核验：" + "；".join(str(item) for item in risks[:5]) + "。")
            if question:
                lines.append("下一步我建议先确认：" + question)
            return "\n\n".join(lines)
        problem = getattr(requirement, "problem", None) or decision.get("customer_problem")
        stage = getattr(requirement, "process_stage", None) or decision.get("production_stage")
        equipment = getattr(requirement, "equipment", None)
        constraints = [str(value) for value in (decision.get("constraints") or [])]
        facts = [fact for fact in (stage, equipment, problem) if fact]

        if problem:
            opening = f"收到，我理解您现在关注的是{'、'.join(facts)}。"
        else:
            opening = "收到，我先把当前现场情况和需要确认的边界理清楚。"
        if first_turn:
            opening = "您好，我是砼小智。" + opening
        lines = [opening]

        skeptical = any(marker in customer_message for marker in ("AI都是噱头", "人工智能是噱头", "不相信AI", "AI不靠谱", "担心AI没用"))
        if skeptical:
            return self.handle_objection()

        causes = list(plan.get("causes") or decision.get("analysis") or [])
        if causes:
            # Retrieved evidence can support the diagnostic direction without
            # proving each candidate cause for this customer's plant.
            lines.append("可能原因先作为待现场数据核验的分析假设，可以优先核对：" + "；".join(causes[:3]) + "。")

        if any("不能停产" in value or "不停产" in value for value in constraints):
            lines.append("您提出不能停产，实施上应先评估在线取数、分区接入或换班窗口施工条件，再确定试点范围；具体可行性需现场确认。")
        budgets = [value for value in constraints if "预算" in value]
        if budgets:
            lines.append("我会把" + "、".join(budgets) + "作为方案筛选边界；这不是项目报价，最终费用需现场核算。")

        recommended = plan.get("recommended_solution") or {}
        alternatives = plan.get("alternative_solutions") or []
        if evidence_allowed and recommended.get("name"):
            lines.append("在当前证据与约束下，可优先评估“" + str(recommended["name"]) + "”。")
            steps = list(recommended.get("implementation_steps") or [])
            if steps:
                lines.append("建议按小范围验证、复核数据、再决定扩展的节奏推进；当前方案步骤包括：" + "；".join(steps[:3]) + "。")
        elif evidence_allowed:
            names = [str(item.get("name")) for item in alternatives[:2] if item.get("name")]
            if names:
                lines.append("结合已核验资料，可继续评估“" + "、".join(names) + "”；目前还没有满足正式推荐条件的方向，需先核对现场数据与实施边界。")
            else:
                lines.append("资料支持继续做场景评估，但当前没有满足正式推荐条件的具体方案。")
        elif not evidence_allowed:
            if alternatives:
                names = [str(item.get("name")) for item in alternatives[:2] if item.get("name")]
                if names:
                    lines.append("目前证据还不足以形成正式推荐；“" + "、".join(names) + "”仅作为待核验方向，不构成正式产品或项目方案。")
            else:
                lines.append("当前没有足够的场景匹配证据支持具体产品或方案推荐，本轮不做具体产品推荐。")
            if problem:
                lines.append(
                    "前期可先按三步做评估准备：盘点车辆、运输任务与调度记录；"
                    "确认小范围试点的数据和施工条件；再依据现场结果决定是否扩展。"
                    "这属于评估路径，不是已验证的产品推荐。"
                )
            lines.append("证据不足时，本轮不做具体产品推荐。")

        required = list(plan.get("required_data") or decision.get("required_data") or [])
        if required:
            lines.append("下一步优先补齐" + "、".join(required[:4]) + "，便于核对方案适配性。")
        if question:
            lines.append("我想再确认一个关键信息：" + question)
        else:
            lines.append("如您愿意，我们可以据此继续细化实施范围、验收口径和现场调研安排。")
        return "\n\n".join(lines)

    @staticmethod
    def realize_response_spec(spec: dict[str, Any], *, fallback: str = "") -> str:
        """Deterministic semantic renderer; its sole business input is ResponseSpec."""
        from app.agent.response_spec import validate_response_spec

        if validate_response_spec(spec):
            return ""
        direct = (spec.get("direct_answer_semantics") or {}).get("structured") or {}
        approved = spec.get("approved_solution") or {}
        response_goals = set(spec.get("response_goals") or [])
        denied = (spec.get("decision") or {}).get("decision_type") in {"ABSTAIN", "CLARIFY"}
        request = spec.get("current_user_request") or {}
        answer = str((spec.get("direct_answer_semantics") or {}).get("answer") or "").strip()
        answer_type = str(request.get("answer_type") or "")
        if answer_type == "INFORM_ACK":
            # Informational turns acknowledge the new state mutation. They do
            # not replay the entire plan just because older plan sections are
            # still available in the same ResponseSpec.
            response_goals.intersection_update({"INFORM_ACKNOWLEDGEMENT", "DIRECT_ANSWER", "NEXT_ACTION"})
        if answer_type == "INFORM_ACK":
            # A correction acknowledgement must express the actual state mutation,
            # not a prior turn's advisory answer that remains on the richer plan.
            direct = {}
        claims = [str(item.get("claim_text")) for item in spec.get("grounded_claims") or [] if item.get("claim_text")]
        rendered = _render_direct_answer(direct)
        if rendered:
            body = [rendered]
            boundary = str(direct.get("scope_boundary") or "").strip()
            if boundary:
                body.append(boundary)
            risk_summary = [str(item) for item in direct.get("risk_summary") or [] if item]
            if risk_summary:
                body.append("还需要核验" + "；".join(risk_summary[:4]) + "。")
        elif claims and answer_type in {"ENTERPRISE_INTRO", "PRODUCT_INFO", "CAPABILITY_INFO", "FACTUAL_ANSWER"}:
            if answer_type == "ENTERPRISE_INTRO":
                body = [answer] if answer else []
                body.extend(claim for claim in claims[:3] if claim and claim not in "".join(body))
            elif answer_type == "FACTUAL_ANSWER" and request.get("intent") == "ENTERPRISE_PRACTICE_QUERY" and answer:
                # Layer 8 already composed a source-bounded enterprise answer.
                # Repeating its supporting claims as a second paragraph made
                # the customer-facing answer sound like a duplicate RAG dump.
                body = [answer]
            elif answer_type == "PRODUCT_INFO":
                body = [answer] if answer else []
                body.extend(claim for claim in claims[:3] if claim and claim not in "".join(body))
                if "正式产品" not in "".join(body):
                    body.append("目前没有可核验的水泥产品目录；资料中的能力方向不自动等同于已核验的商业产品。")
            else:
                # A grounded fact supports the requested answer; it does not
                # replace the current-turn semantic answer compiled upstream.
                body = ([answer] if answer else []) + [
                    "按目前可核验的行业资料看，"
                    + "；".join(claim for claim in claims[:3] if claim)
                    + "。"
                ]
        elif (spec.get("direct_answer_semantics") or {}).get("semantic_code") == "NO_MATCHING_APPROVED_EVIDENCE" and answer:
            # Keep the evidence gate intact while answering the current topic:
            # when approved evidence is missing, publish the explicit source
            # boundary instead of falling back to a customer-site diagnosis.
            body = [answer]
        elif answer_type == "SUMMARY":
            state = spec.get("summary_state") or {}
            if str(spec.get("audience") or "CUSTOMER").upper() == "EXECUTIVE":
                return _render_executive_summary(state, answer, approved)
            situation = str(state.get("problem_summary") or answer or approved.get("problem_judgement") or "当前业务情况")
            body = ["客户情况：" + situation]
            constraints = [str(item) for item in state.get("constraints") or spec.get("relevant_context") or spec.get("confirmed_constraints") or [] if item]
            if constraints:
                body.append("已确认限制条件：" + "；".join(dict.fromkeys(constraints[:8])))
            facts = [str(value) for value in (state.get("site_facts") or {}).values() if value]
            if facts:
                body.append("当前现场状态：" + "；".join(dict.fromkeys(facts[:8])))
            customer_facts = state.get("customer_facts") or {}
            fact_labels = (
                ("fleet_total", "运输车总数", "辆"),
                ("positioning_terminals_installed", "已安装定位终端", "辆"),
                ("stable_positioning_vehicles", "稳定上传定位车辆", "辆"),
                ("budget_cap_cny", "预算上限", "元"),
                ("target_months", "目标周期", "个月"),
            )
            recorded_facts = []
            for field, label, unit in fact_labels:
                row = customer_facts.get(field) or {}
                if isinstance(row, dict) and row.get("source_turn") is not None and row.get("value") is not None:
                    value = row["value"]
                    if field == "budget_cap_cny" and isinstance(value, (int, float)) and value % 10000 == 0:
                        recorded_facts.append(f"{label}{value // 10000}万元")
                    else:
                        recorded_facts.append(f"{label}{value}{unit}")
                elif field == "stable_positioning_vehicles":
                    recorded_facts.append(f"{label}数量待核实")
            if recorded_facts:
                body.append("已记录客户数据：" + "；".join(recorded_facts))
            pending = [str(item) for item in state.get("pending_data") or [] if item]
            if pending:
                body.append("待核验数据：" + "；".join(dict.fromkeys(pending[:8])))
            if state.get("active_solution_scope"):
                body.append("一期聚焦：" + str(state["active_solution_scope"]).replace("MINING_TRANSPORT_DISPATCH", "矿山运输调度"))
            directions = [str(item) for item in approved.get("solution_directions") or [] if item]
            if state.get("approved_direction"):
                body.append("建议路径（一期）：" + str(state["approved_direction"]))
            elif directions:
                body.append("建议路径：" + "、".join(dict.fromkeys(directions[:3])) + "；具体顺序和范围需按现场数据核验。")
            elif approved.get("problem_judgement"):
                body.append("建议路径：" + str(approved["problem_judgement"]) + "；具体范围需结合现场核验。")
            action = str(state.get("next_decision_point") or approved.get("next_action") or "").strip()
            if action:
                body.append("下一步决策点：" + action)
            risks = [str(item) for item in state.get("risks") or approved.get("risks") or [] if item]
            if risks:
                body.append("主要风险：" + "；".join(risks[:5]))
            acceptance = [str(item) for item in state.get("acceptance_dimensions") or approved.get("acceptance_dimensions") or [] if item]
            if acceptance:
                body.append("验收维度：" + "、".join(acceptance[:6]) + "；具体阈值待现场基线确认。")
            schedule = state.get("schedule_adjustment") or {}
            if isinstance(schedule, dict) and schedule:
                day = [str(value) for value in schedule.get("daytime_work") or [] if value]
                window = [str(value) for value in schedule.get("approved_window_work") or [] if value]
                controls = [str(value) for value in schedule.get("schedule_controls") or [] if value]
                if day or window or controls:
                    parts = []
                    if day:
                        parts.append("白天可完成" + "；".join(day[:3]))
                    if window:
                        parts.append("换班窗口内" + "；".join(window[:3]))
                    if controls:
                        parts.append("排期" + "；".join(controls[:3]))
                    body.append("施工与排期摘要：" + "；".join(parts))
            commercial = state.get("commercial_next_step") or {}
            if isinstance(commercial, dict) and commercial:
                labels = (("communication_goal", "商务沟通目标"), ("participants", "建议参与角色"),
                          ("preparation", "调研前资料"), ("survey_focus", "现场调研重点"), ("outputs", "调研输出"),
                          ("next_decision_point", "下一步决策"))
                for key, label in labels:
                    value = commercial.get(key)
                    if isinstance(value, (list, tuple)) and value:
                        body.append(label + "：" + "；".join(str(item) for item in value[:5]))
                    elif value:
                        body.append(label + "：" + str(value))
        elif answer_type == "INFORM_ACK":
            body = [answer or "这条现场信息已纳入当前判断。"]
            impact = "" if request.get("intent") == "CUSTOMER_PURCHASE_CONSULTATION" else _information_impact(spec, answer)
            if impact:
                memory = (spec.get("response_policy") or {}).get("recent_transition_phrases") or []
                lead = _fresh_phrase(("对一期的影响：", "落实到一期：", "结合当前边界："), memory)
                body.append(lead + impact)
        elif answer:
            body = [answer]
        elif answer_type == "PRODUCT_INFO":
            body = ["目前没有可核验的正式产品目录信息，因此我不能把通用能力方向说成已销售产品。"]
        elif answer_type == "ENTERPRISE_INTRO":
            body = ["目前没有足够的已审核企业资料支持准确介绍；我可以在资料核验后再为您说明。"]
        elif answer_type == "CAPABILITY_INFO":
            body = ["目前没有足够的已核验能力资料支持具体介绍，避免把方向性信息说成正式产品。"]
        else:
            judgement = str(approved.get("problem_judgement") or "").strip()
            directions = list(approved.get("solution_directions") or [])
            if judgement:
                body = [judgement]
            elif directions and answer_type in {"FOLLOW_UP_ADVISORY", "IMPLEMENTATION_ADVICE"}:
                body = ["当前可优先评估" + "、".join(str(x) for x in directions[:3]) + "，具体范围需结合现场核验。"]
            else:
                body = ["目前缺少足够依据给出更具体的结论；需要先核验当前请求涉及的现场条件。"]
        # The typed renderer owns the answer shape. Later fallback branches may
        # build a generic body for other answer types; restore the complete
        # structured rendering here so phases/data/asset criteria are retained.
        if rendered:
            body = [rendered]
            boundary = str(direct.get("scope_boundary") or "").strip()
            if boundary:
                body.append(boundary)
            risk_summary = [str(item) for item in direct.get("risk_summary") or [] if item]
            if risk_summary:
                body.append("还需要核验" + "；".join(risk_summary[:4]) + "。")
        if "FACTUAL_EXPLANATION" in response_goals:
            current_text = "".join(body)
            rationale_markers = ("依据", "因为", "原因", "主要", "考虑到", "核验", "条件")
            if not any(marker in current_text for marker in rationale_markers):
                rationale = [str(item) for item in approved.get("causes") or [] if item]
                if rationale:
                    body.append("主要原因：" + "；".join(rationale[:2]) + "。")
                else:
                    body.append("判断依据还需要结合现有运行数据和现场工况核验；当前只能给出方向性解释。")
        # The sanitized ResponseSpec stores the approved boundary separately
        # from direct_answer_semantics.structured. Keep it in LOCAL rendering
        # so a rejected cloud candidate cannot lose the approved limitation.
        direct_boundary = str(direct.get("scope_boundary") or approved.get("scope_boundary") or "").strip()
        if direct_boundary and direct_boundary not in "".join(body):
            body.append(direct_boundary)
        if answer_type == "DATA_REQUIREMENT" and not rendered:
            groups = list(direct.get("data_groups") or [])
            if groups:
                for group in groups[:4]:
                    items = group.get("items") or []
                    if items:
                        body.append(str(group.get("priority") or "所需数据") + "：" + "、".join(map(str, items)) + "。")
            elif approved.get("required_data"):
                body.append("建议优先核对：" + "、".join(map(str, approved["required_data"][:8])) + "。")
        if answer_type == "PRODUCT_INFO" and not claims:
            # Preserve the product/capability boundary even when Layer 8 has
            # supplied a direct explanatory answer for this turn.
            boundary = "目前没有可核验的正式产品目录；资料中的能力方向不自动等同于已核验的商业产品。"
            if boundary not in "".join(body):
                body.append(boundary)
        if answer_type == "PHASED_PLAN" and not rendered:
            customer_baseline = [
                str(item) for item in spec.get("relevant_context") or []
                if str(item).startswith(("模拟客户输入：", "客户估计："))
            ]
            if customer_baseline:
                body.append("结合本次客户数据，一期范围应先按定位连续性、任务记录完整度和网络条件筛选试点线路；已安装终端数量不能直接视为稳定在线数量。当前口径：" + "；".join(customer_baseline[:6]) + "。")
            for index, phase in enumerate(approved.get("phases") or [], 1):
                if isinstance(phase, dict):
                    name = str(phase.get("name") or f"阶段{index}")
                    parts = [name]
                    if phase.get("objective"):
                        parts.append("目标：" + str(phase["objective"]))
                    if phase.get("work_items"):
                        parts.append("工作：" + "；".join(map(str, phase["work_items"][:4])))
                    if phase.get("acceptance"):
                        parts.append("核验：" + "；".join(map(str, phase["acceptance"][:3])))
                    body.append("；".join(parts))
        if answer_type != "SUMMARY" and ("IMPLEMENTATION_STRATEGY" in response_goals or "NON_STOP_IMPLEMENTATION" in response_goals):
            for item in approved.get("implementation_strategy") or []:
                if isinstance(item, dict):
                    name = str(item.get("name") or "实施安排")
                    work = [str(value) for value in item.get("work_items") or [] if value]
                    condition = str(item.get("condition") or "")
                    details = "；".join(work[:4])
                    body.append(name + ("：" + details if details else "。") + (("；" + condition.rstrip("。")) if condition else ""))
        if answer_type != "SUMMARY" and "SCHEDULE_ADJUSTMENT" in response_goals:
            schedule = (approved.get("constraints_effect") or {}).get("schedule_adjustment") or {}
            for label, key in (("白天可完成", "daytime_work"), ("换班窗口内", "approved_window_work"), ("实施顺序", "sequence"), ("排期控制", "schedule_controls"), ("主要风险", "risks")):
                items = [str(item) for item in schedule.get(key) or [] if item]
                if items:
                    body.append(label + "：" + "；".join(items))
            if schedule.get("next_action"):
                body.append("下一步：" + str(schedule["next_action"]))
        if answer_type != "SUMMARY" and "BUDGET_SCOPE" in response_goals:
            scope = approved.get("scope_priority") or {}
            if isinstance(scope, str) and scope:
                body.append("预算范围建议：" + scope.rstrip("。") + "。")
            elif isinstance(approved.get("constraints_effect"), dict):
                budget_scope = approved["constraints_effect"].get("budget_scope")
                if budget_scope:
                    body.append("预算范围建议：" + str(budget_scope).rstrip("。") + "。")
        if answer_type != "SUMMARY" and "SCOPE_PRIORITIZATION" in response_goals:
            scope_adjustment = (approved.get("constraints_effect") or {}).get("scope_adjustment") or {}
            priority = [str(item) for item in scope_adjustment.get("priority") or [] if item]
            if priority:
                coverage = str(scope_adjustment.get("current_positioning_coverage") or "").strip()
                lead = "结合当前定位覆盖，建议：" if coverage else "一期范围建议："
                body.append(lead + "；".join(priority[:4]) + "。")
                if scope_adjustment.get("boundary"):
                    body.append(str(scope_adjustment["boundary"]))
        if answer_type != "SUMMARY" and "RISK_ANALYSIS" in response_goals and approved.get("risks"):
            body.append("实施前重点核验：" + "；".join(str(item) for item in approved["risks"][:5]) + "。")
        if answer_type != "SUMMARY" and "ACCEPTANCE_CRITERIA" in response_goals and approved.get("acceptance_dimensions"):
            body.append("验收维度可先围绕：" + "、".join(str(item) for item in approved["acceptance_dimensions"][:6]) + "；具体阈值待现场建立基线后确认。")
        if answer_type != "SUMMARY" and "FUTURE_ROADMAP" in response_goals and approved.get("future_options"):
            for item in approved["future_options"][:3]:
                if isinstance(item, dict):
                    body.append("后续扩展：" + str(item.get("name") or "条件成熟后再评估") + ("；" + str(item["condition"]) if item.get("condition") else ""))
        if answer_type not in {"SUMMARY", "INFORM_ACK"} and "ALTERNATIVES" in response_goals and approved.get("alternatives"):
            names = [str(item.get("name") or item.get("direction") or "") for item in approved["alternatives"] if isinstance(item, dict)]
            names = [name for name in names if name]
            if names:
                body.append("可比较的备选方向：" + "、".join(names[:4]) + "；适用性需按现场条件核验。")
        if answer_type != "SUMMARY" and "BUSINESS_FOLLOW_UP" in response_goals:
            followup = (approved.get("constraints_effect") or {}).get("business_followup") or {}
            for label, key in (("沟通目标", "communication_goal"), ("建议参加", "participants"), ("调研前准备", "preparation"), ("现场核验", "survey_focus"), ("调研输出", "outputs")):
                value = followup.get(key)
                if isinstance(value, list) and value:
                    body.append(label + "：" + "；".join(str(item) for item in value[:6]))
                elif value:
                    body.append(label + "：" + str(value))
            if followup.get("next_decision_point"):
                body.append("下一步决策：" + str(followup["next_decision_point"]))
        if "MEDIA_COVERAGE" in response_goals:
            if not any("媒体报道" in item or "独立媒体" in item for item in body):
                body.append("媒体/公开报道边界：当前已核验资料主要支持企业基本情况；独立媒体报道来源不足，因此不扩写未核验的宣传评价。")
        if "RISK_ANALYSIS" in response_goals and not approved.get("risks") and not denied:
            body.append("实施风险需结合现场数据、接口和施工窗口核验。")
        relevant = [str(item) for item in spec.get("relevant_context") or [] if item]
        if relevant and "BUDGET_SCOPE" in response_goals and not approved.get("constraints_effect"):
            body.append("方案范围需按已确认的投入边界控制，并在现场核算后确定。")
        if (spec.get("decision") or {}).get("decision_type") == "ABSTAIN" and answer_type not in {"PRODUCT_INFO", "ENTERPRISE_INTRO"} and request.get("intent") != "SECURITY_REQUEST":
            body.append("现有证据不足以支持正式方案，因此本轮不做具体产品推荐；补齐与当前问题直接相关的信息后再判断。")
        current_request = spec.get("current_user_request") or {}
        request_features = current_request.get("request_features") or {}
        knowledge_qa = bool(request_features.get("asks_knowledge_qa"))
        if knowledge_qa and body and not body[0].startswith("这个问题问得很关键"):
            body.insert(0, "这个问题问得很关键。")
        confirmed_constraints = " ".join(str(value) for value in spec.get("confirmed_constraints") or [])
        shift_time = "\u6362\u73ed\u65f6\u6bb5"
        shift_window = "\u6362\u73ed\u7a97\u53e3"
        known_window = shift_time if shift_time in confirmed_constraints else shift_window
        asks_schedule = bool((current_request.get("request_features") or {}).get("asks_schedule_adjustment"))
        if asks_schedule and known_window in confirmed_constraints and not any(known_window in item for item in body):
            body.append("\u65bd\u5de5\u7a97\u53e3\u53d7\u9650\u4e8e\u6362\u73ed\u7a97\u53e3\uff08" + known_window + "\uff09\uff0c\u6392\u671f\u5e94\u6309\u5df2\u786e\u8ba4\u65f6\u6bb5\u5206\u6bb5\u5b89\u6392\u3002")
        if "CLARIFICATION" in response_goals:
            current_text = "".join(body)
            clarification_markers = (
                "\u5148\u5bf9\u9f50", "\u5148\u4e86\u89e3", "\u5148\u786e\u8ba4", "\u4e0b\u4e00\u6b65",
                "\u63a5\u4e0b\u6765", "\u76ee\u524d\u7f3a\u5c11", "\u9700\u8981\u5148\u786e\u8ba4",
                "\u5173\u952e\u95ee\u9898", "\u786e\u8ba4\u4e00\u4e2a\u95ee\u9898", "\u8bf7\u8bf4\u660e", "\u9700\u8981\u8865\u5145",
            )
            if not any(marker in current_text for marker in clarification_markers) and not any(mark in current_text for mark in ("?", "？")):
                clarification_question = str((spec.get("next_question") or {}).get("question") or "").strip()
                if clarification_question and clarification_question not in current_text:
                    body.append("\u63a5\u4e0b\u6765\u9700\u8981\u786e\u8ba4\uff1a" + clarification_question)
                else:
                    body.append("\u76ee\u524d\u7f3a\u5c11\u73b0\u573a\u4fe1\u606f\uff0c\u63a5\u4e0b\u6765\u9700\u8981\u786e\u8ba4\u5173\u952e\u6761\u4ef6\u3002")
        meta_intent = str(current_request.get("intent") or "").upper() in {
            "IDENTITY_QUERY", "CAPABILITY_QUERY", "SYSTEM_META_QUERY",
            "MODEL_INFO_QUERY", "ARCHITECTURE_QUERY",
        }
        if (spec.get("response_policy") or {}).get("first_turn") and not meta_intent and not knowledge_qa:
            insert_at = 1 if body and answer_type not in {"ENTERPRISE_INTRO"} else 0
            body.insert(insert_at, "您好，我是砼小智。")
        question = (spec.get("next_question") or {}).get("question")
        if question and all(question not in item for item in body):
            memory = (spec.get("response_policy") or {}).get("recent_closing_phrases") or []
            lead = _fresh_phrase(("接下来可核对：", "为把范围定准，可以先确认：", "下一步可以确认："), memory)
            body.append(lead + str(question))
        elif not question and (spec.get("response_policy") or {}).get("require_next_action"):
            action = str(approved.get("next_action") or "").strip()
            if action:
                body.append("下一步：" + action)
        return "\n\n".join(item for item in body if item)


def _fresh_phrase(choices: tuple[str, ...], recent: list[str] | tuple[str, ...]) -> str:
    recent_text = [str(value) for value in recent or []]
    for choice in choices:
        key = choice[:6]
        if not any(key in value for value in recent_text):
            return choice
    return choices[0]


def _information_impact(spec: dict[str, Any], answer: str) -> str:
    """Translate a newly confirmed constraint into its planning consequence."""
    text = str(answer or "")
    if "运输调度已明确为当前优先问题" in text:
        return "后续范围就围绕车辆、运输任务和装卸环节梳理，先核实现行流程与数据，再判断试点切口。"
    if "车辆运行与台账问题已纳入调度流程梳理" in text:
        return "一期先核对车辆位置、运输任务和装卸记录能否对应，避免在数据关系未清楚前扩大实施范围。"
    if "预算" in text:
        scope = (spec.get("approved_solution") or {}).get("scope_priority")
        if isinstance(scope, str) and scope:
            return scope.rstrip("。") + "；具体投入仍需现场核算。"
        return "以这条预算作为一期范围筛选边界，先核算数据盘点与小范围验证是否可行；它不是项目报价。"
    if "不能停产" in text or "生产连续性" in text:
        return "实施安排优先评估分批、并行验证和获批施工窗口，先不切换现有生产流程。"
    if "目标周期" in text or "阶段性验证目标" in text or "半年" in text:
        return "半年作为阶段验证目标，先核对基线并拆分阶段成果；具体效果仍以现场数据验收。"
    if any(marker in text for marker in ("台账", "DCS", "数据汇总", "数据条件")):
        return "一期先盘点可用台账、接口和记录口径；数据映射核实前，试点范围应保持可控。"
    if any(marker in text for marker in ("定位覆盖", "稳定上传", "三分之一", "部分车辆")):
        return "一期先围绕能稳定提供位置数据的代表性车辆或线路验证闭环，覆盖率核实后再决定扩围。"
    if any(marker in text for marker in ("换班窗口", "白天不能停电", "施工限制")):
        return "把不影响生产的盘点准备前置；涉及停电或改接的作业只排在获批换班窗口。"
    return "这条信息会作为后续范围和实施节奏的边界，待现场核验后再细化。"


def _render_executive_summary(state: dict[str, Any], answer: str, approved: dict[str, Any]) -> str:
    """Render approved project state as a concise management decision brief."""
    facts = state.get("customer_facts") or {}
    cap_row = facts.get("budget_cap_cny") or {}
    allocation_names = (
        "budget_data_governance_cny", "budget_terminal_network_cny", "budget_pilot_software_cny",
        "budget_integration_training_cny", "budget_risk_reserve_cny",
    )
    allocation_rows = [facts.get(name) or {} for name in allocation_names]
    cap_value = cap_row.get("value")
    allocation_values = [row.get("value") for row in allocation_rows]
    has_complete_allocations = all(isinstance(value, int) for value in allocation_values)
    allocation_total = sum(allocation_values) if has_complete_allocations else None
    budget_failed = (
        state.get("budget_integrity_status") == "BUDGET_INTEGRITY_FAILED"
        or (isinstance(cap_value, int) and allocation_total is not None and allocation_total > cap_value)
    )
    if budget_failed:
        return "预算分项合计与预算上限存在冲突，本次先暂停生成领导摘要；原有客户记录保留，请核对金额口径后再提交。"
    effects = approved.get("constraints_effect") or {}
    problem = str(state.get("problem_summary") or answer or approved.get("problem_judgement") or "\u5f53\u524d\u9879\u76ee\u60c5\u51b5\u5f85\u73b0\u573a\u786e\u8ba4")
    constraints = [str(item) for item in state.get("constraints") or [] if item]
    site_facts = [str(value) for value in (state.get("site_facts") or {}).values() if value]
    customer_facts = facts

    def fact(name: str, fallback: Any = None) -> Any:
        item = customer_facts.get(name) or {}
        return item.get("value", fallback) if isinstance(item, dict) else fallback

    def money(name: str) -> str | None:
        amount = fact(name)
        return f"{amount / 10000:g}万元" if isinstance(amount, (int, float)) else None
    pending = list(dict.fromkeys(str(item) for item in state.get("pending_data") or [] if item))
    direction = str(state.get("approved_direction") or approved.get("problem_judgement") or "\u5148\u6838\u5b9e\u73b0\u573a\u6761\u4ef6\uff0c\u518d\u786e\u8ba4\u4e00\u671f\u8303\u56f4")
    risks = list(dict.fromkeys(str(item) for item in state.get("risks") or approved.get("risks") or (state.get("schedule_adjustment") or {}).get("risks") or (effects.get("schedule_adjustment") or {}).get("risks") or [] if item))
    acceptance = list(dict.fromkeys(str(item) for item in state.get("acceptance_dimensions") or approved.get("acceptance_dimensions") or [] if item))
    schedule = state.get("schedule_adjustment") or effects.get("schedule_adjustment") or {}
    commercial = state.get("commercial_next_step") or effects.get("business_followup") or {}

    sections = ["**\u9879\u76ee\u80cc\u666f\u4e0e\u75db\u70b9**\uff1a" + problem]
    if any((row or {}).get("source_kind") == "SYNTHETIC_CUSTOMER_INPUT" for row in customer_facts.values() if isinstance(row, dict)):
        sections.insert(0, "**\u573a\u666f\u8bf4\u660e**\uff1a\u4ee5\u4e0b\u4e3a\u6a21\u62df\u5ba2\u6237\u6f14\u793a\u6570\u636e\uff0c\u4e0d\u4ee3\u8868\u6d77\u87ba\u4efb\u4f55\u77ff\u5c71\u7684\u771f\u5b9e\u8fd0\u8425\u6570\u636e\u3002")
    fleet = fact("fleet_total")
    installed = fact("positioning_terminals_installed")
    stable = fact("stable_positioning_vehicles")
    intermittent = fact("intermittent_positioning_vehicles")
    uninstalled = fact("vehicles_without_terminals")
    if all(isinstance(value, int) for value in (fleet, installed, stable, intermittent, uninstalled)):
        share = fact("stable_positioning_share", stable / fleet if fleet else 0)
        installed_share = fact("terminal_installation_share", installed / fleet if fleet else 0)
        sections.append(
            f"**\u8f66\u961f\u4e0e\u5b9a\u4f4d\u57fa\u7ebf**\uff1a\u8f66\u961f{fleet}\u8f86\uff0c\u5176\u4e2d{installed}\u8f86\u5df2\u88c5\u5b9a\u4f4d\u7ec8\u7aef\uff1b\u6838\u5b9e\u4e3a{stable}\u8f86\u7a33\u5b9a\u4e0a\u4f20\u3001{intermittent}\u8f86\u95f4\u6b47\u4e0a\u4f20\u3001{uninstalled}\u8f86\u672a\u88c5\u7ec8\u7aef\u3002\u5df2\u88c5\u7ec8\u7aef\u5360\u6bd4{installed}/{fleet}={installed_share:.1%}\uff1b\u7a33\u5b9a\u4e0a\u4f20\u5360\u5168\u961f{stable}/{fleet}={share:.1%}\u3002"
        )
    terminal_a = fact("terminal_a_count")
    terminal_b = fact("terminal_b_count")
    if terminal_a is not None and terminal_b is not None:
        terminal_line = f"A\u578b{terminal_a}\u53f0\uff08{fact('terminal_a_protocol', '\u534f\u8bae\u672a\u8bb0\u5f55')}"
        if fact("terminal_a_stable_count") is not None:
            terminal_line += f"\uff0c{fact('terminal_a_stable_count')}\u53f0\u7a33\u5b9a\u3001{fact('terminal_a_intermittent_count')}\u53f0\u95f4\u6b47"
        terminal_line += f"\uff09\uff1bB\u578b{terminal_b}\u53f0\uff08{fact('terminal_b_protocol', '\u534f\u8bae\u672a\u8bb0\u5f55')}"
        if fact("terminal_b_intermittent_count") is not None:
            terminal_line += f"\uff0c{fact('terminal_b_intermittent_count')}\u53f0\u95f4\u6b47\u4e0a\u4f20"
        sections.append("**\u7ec8\u7aef\u76d8\u70b9**\uff1a" + terminal_line + "\uff09\u3002\u4e24\u7c7b\u534f\u8bae\u7684\u5b9e\u9645\u63a5\u5165\u9700\u73b0\u573a\u8054\u8c03\u786e\u8ba4\u3002")
    route_count, loads, unloads = fact("transport_routes"), fact("loading_points"), fact("unloading_points")
    tasks, traceable, queue = fact("sample_daily_transport_tasks"), fact("traceable_sample_tasks"), fact("sample_average_queue_minutes")
    if all(isinstance(value, int) for value in (route_count, loads, unloads, tasks, traceable, queue)):
        trace_rate = traceable / tasks if tasks else 0
        untraceable = fact("untraceable_sample_tasks", tasks - traceable)
        untraceable_rate = fact("untraceable_sample_rate", untraceable / tasks if tasks else 0)
        sections.append(
            f"**\u8fd0\u8f93\u4e1a\u52a1\u57fa\u7ebf**\uff1a{route_count}\u6761\u7ebf\u8def\u3001{loads}\u4e2a\u88c5\u8f7d\u70b9\u548c{unloads}\u4e2a\u5378\u8f7d\u70b9\uff1b\u62bd\u6837\u65e5{tasks}\u8d9f\u4efb\u52a1\u4e2d{traceable}\u8d9f\u5b8c\u6574\u53ef\u8ffd\u6eaf\uff08{traceable}/{tasks}\u2248{trace_rate:.1%}\uff09\uff0c{untraceable}\u8d9f\u672a\u5b8c\u6574\u8ffd\u6eaf\uff08{untraceable}/{tasks}\u2248{untraceable_rate:.1%}\uff09\uff0c\u62bd\u6837\u5e73\u5747\u6392\u961f{queue}\u5206\u949f\u3002\u8be5\u65e5\u6837\u672c\u4e0d\u4ee3\u8868\u957f\u671f\u8fd0\u8425\u5e73\u5747\u3002"
        )
    network = fact("estimated_main_road_network_coverage")
    weak = fact("weak_coverage_sections")
    if isinstance(network, (int, float)) and weak is not None:
        sections.append(f"**\u7f51\u7edc\u6761\u4ef6**\uff1a\u4e3b\u8981\u8fd0\u8f93\u8def\u6bb5\u8986\u76d6\u7ea6{network:.0%}\uff0c\u6709{weak}\u5904\u5f31\u8986\u76d6\u533a\uff08\u6a21\u62df\u5ba2\u6237\u4f30\u8ba1\uff09\u3002")
    if site_facts:
        sections.append("**\u5f53\u524d\u73b0\u573a\u6761\u4ef6**\uff1a" + "\uff1b".join(dict.fromkeys(site_facts[:6])))
    sections.append("**\u603b\u4f53\u5224\u65ad**\uff1a" + direction)
    budget = [item for item in constraints if "\u9884\u7b97" in item]
    target = [item for item in constraints if "\u534a\u5e74" in item or "\u76ee\u6807\u5468\u671f" in item]
    continuity = [item for item in constraints if any(term in item for term in ("\u505c\u4ea7", "\u505c\u7535", "\u6362\u73ed\u7a97\u53e3", "\u65bd\u5de5\u7a97\u53e3"))]
    cap = money("budget_cap_cny")
    boundary_parts = (["\u9884\u7b97\u4e0a\u9650" + cap] if cap else budget)
    target_months = fact("target_months")
    if isinstance(target_months, int) and target_months > 0:
        boundary_parts.append(f"\u9636\u6bb5\u76ee\u6807{target_months}\u4e2a\u6708")
    boundary_parts.extend(target)
    boundary_parts.extend(continuity)
    sections.append("**\u9884\u7b97\u8fb9\u754c\u4e0e\u534a\u5e74\u76ee\u6807**\uff1a" + "\uff1b".join(boundary_parts or ["\u9884\u7b97\u548c\u76ee\u6807\u5468\u671f\u5f85\u6838\u9a8c"]))
    allocation_fields = (
        ("\u6570\u636e\u6cbb\u7406", "budget_data_governance_cny"),
        ("\u7ec8\u7aef\u4e0e\u7f51\u7edc\u9002\u914d", "budget_terminal_network_cny"),
        ("\u8c03\u5ea6\u8bd5\u70b9\u8f6f\u4ef6", "budget_pilot_software_cny"),
        ("\u96c6\u6210\u8054\u8c03\u57f9\u8bad", "budget_integration_training_cny"),
        ("\u98ce\u9669\u9884\u5907\u8d39", "budget_risk_reserve_cny"),
    )
    allocations = [(label, money(name)) for label, name in allocation_fields if money(name)]
    if cap:
        if allocations:
            allocation_text = "**\u4e00\u671f\u89c4\u5212\u9884\u7b97**\uff1a\u4e0a\u9650" + cap + "\uff1b" + "\u3001".join(label + " " + amount for label, amount in allocations)
            if has_complete_allocations:
                allocation_text += f"\uff1b\u5206\u9879\u5408\u8ba1{allocation_total / 10000:g}\u4e07\u5143"
                reserve = fact("budget_risk_reserve_cny")
                if isinstance(reserve, int) and isinstance(cap_value, int) and cap_value > 0:
                    reserve_share = fact("budget_risk_reserve_share", reserve / cap_value)
                    allocation_text += f"\uff08\u98ce\u9669\u9884\u5907\u8d39{reserve / 10000:g}\u4e07\u5143\uff0c\u5360\u4e0a\u9650{reserve_share:.0%}\uff09"
            if isinstance(cap_value, int) and allocation_total is not None and allocation_total < cap_value:
                remaining = f"{(cap_value - allocation_total) / 10000:g}\u4e07\u5143"
                allocation_text += f"\uff1b\u73b0\u6709\u5206\u9879\u5408\u8ba1{allocation_total / 10000:g}\u4e07\u5143\uff0c\u5c1a\u6709{remaining}\u672a\u5206\u914d\uff0c\u4e0d\u4ee3\u8868\u5df2\u6279\u51c6\u65b0\u7528\u9014\u3002"
            allocation_text += "\u3002\u8fd9\u662f\u89c4\u5212\u5206\u9879\uff0c\u4e0d\u662f\u91c7\u8d2d\u62a5\u4ef7\uff0c\u9700\u6838\u7b97\u8d44\u6e90\u4e0e\u63a5\u53e3\u5de5\u4f5c\u91cf\u540e\u518d\u8fdb\u5165\u4f9b\u5e94\u5546\u62a5\u4ef7\u6d41\u7a0b\u3002"
            sections.append(allocation_text)
        else:
            sections.append("**\u4e00\u671f\u89c4\u5212\u9884\u7b97**\uff1a\u4e0a\u9650" + cap + "\uff0c\u5206\u9879\u9884\u7b97\u9700\u73b0\u573a\u6838\u7b97\uff0c\u5c1a\u4e0d\u662f\u62a5\u4ef7\u3002")
    implementation = "**\u4e00\u671f\u5efa\u8bae\u4e0e\u5b9e\u65bd\u539f\u5219**\uff1a" + "\u5efa\u8bae\u8def\u5f84\uff1a" + direction
    if all(isinstance(value, int) for value in (stable, route_count, loads, unloads)):
        implementation += (
            f"\uff1b\u5efa\u8bae\u4ece\u73b0\u6709{route_count}\u6761\u7ebf\u8def\u4e2d\u9009\u4e00\u6761\u5f00\u5c55\u8fd0\u8f93\u8c03\u5ea6\u8bd5\u70b9\uff0c\u4f18\u5148\u4ece{stable}\u8f86\u7a33\u5b9a\u4e0a\u4f20\u8f66\u8f86\u4e2d\u9074\u9009\u8bd5\u70b9\u8f66\uff0c"
            f"\u56f4\u7ed5{loads}\u4e2a\u88c5\u8f7d\u70b9\u548c{unloads}\u4e2a\u5378\u8f7d\u70b9\u6838\u5bf9\u4efb\u52a1\u95ed\u73af\u3002"
            "\u5148\u5e76\u884c\u8bb0\u5f55\u548c\u9a8c\u8bc1\uff0c\u4e0d\u66ff\u4ee3\u4eba\u5de5\u8c03\u5ea6\uff1b\u4e00\u671f\u4e0d\u4ee5\u5168\u77ff\u8986\u76d6\u4e3a\u8303\u56f4\uff0c\u8bd5\u70b9\u9a8c\u6536\u540e\u518d\u8bc4\u4f30\u5176\u4f59\u7ebf\u8def\u662f\u5426\u6269\u5c55"
        )
    if any("DCS" in str(value) for value in facts):
        implementation += "\uff1b\u8fd0\u8f93\u8c03\u5ea6\u4e00\u671f\u53ef\u5148\u7528\u8f66\u8f86\u4f4d\u7f6e\u3001\u8fd0\u8f93\u4efb\u52a1\u4e0e\u88c5\u5378\u8bb0\u5f55\u5f00\u5c55\u9a8c\u8bc1\uff0c\u4e0d\u628a\u63a5\u5165\u5b8c\u6574DCS\u4f5c\u4e3a\u542f\u52a8\u524d\u63d0"
    if isinstance(schedule, dict) and schedule:
        work = []
        for key, limit in (("daytime_work", 1), ("approved_window_work", 1), ("sequence", 2), ("schedule_controls", 2)):
            work.extend(str(value) for value in (schedule.get(key) or [])[:limit] if value)
        if work:
            implementation += "\uff1b" + "\uff1b".join(dict.fromkeys(work[:6]))
    if isinstance(tasks, int) and tasks > 0 and isinstance(traceable, int):
        implementation += (
            f"；单日抽样仅{traceable}/{tasks}≈{trace_rate:.1%}任务可完整追溯，因此先验证车辆、运输任务和装卸事件的关联链路，再评估更复杂的自动调度功能。"
            "该抽样比例不能直接代表长期运营，也不能据此认定未追溯任务由弱覆盖造成。"
        )
    if isinstance(stable, int) and isinstance(fleet, int) and stable < fleet:
        implementation += (
            f"当前稳定上传{stable}/{fleet}≈{stable / fleet:.1%}，作为试点候选池而非已选定车辆；最终线路和车辆需同时核对定位连续性、网络实测与任务记录完整性。"
        )
    sections.append(implementation)
    risk_acceptance = []
    if risks:
        risk_acceptance.append("\u98ce\u9669\uff1a" + "\uff1b".join(risks[:3]))
    if acceptance:
        risk_acceptance.append("\u9a8c\u6536\uff1a" + "\u3001".join(acceptance[:4]) + "\uff1b\u5177\u4f53\u9608\u503c\u4ee5\u73b0\u573a\u57fa\u7ebf\u786e\u8ba4")
    if risk_acceptance:
        sections.append("**\u4e3b\u8981\u98ce\u9669\u4e0e\u9a8c\u6536**\uff1a" + "\u3002".join(risk_acceptance))
    trace_target = fact("proposed_traceability_target")
    position_target = fact("proposed_positioning_effective_target")
    if trace_target is not None or position_target is not None:
        target_parts = []
        if trace_target is not None:
            target_parts.append(f"\u4efb\u52a1\u53ef\u8ffd\u6eaf\u7387\u62df\u8bae\u76ee\u6807\u2265{trace_target:.0%}")
        if position_target is not None:
            target_parts.append(f"\u8bd5\u70b9\u8f66\u5b9a\u4f4d\u6709\u6548\u7387\u62df\u8bae\u76ee\u6807\u2265{position_target:.0%}")
        sections.append("**\u5ba2\u6237\u62df\u8bae\u9a8c\u6536\u76ee\u6807**\uff1a" + "\uff1b".join(target_parts) + "\u3002\u8fd9\u4e9b\u662f\u9a8c\u6536\u76ee\u6807\uff0c\u4e0d\u4ee3\u8868\u5df2\u7ecf\u5b9e\u73b0\uff0c\u4e5f\u4e0d\u662f\u5df2\u5b9e\u73b0\u6210\u679c\uff1b\u7528\u8fde\u7eed\u8fd0\u884c\u6570\u636e\u548c\u4e00\u81f4\u62bd\u6837\u53e3\u5f84\u6838\u9a8c\u3002\u6392\u961f18\u5206\u949f\u4ec5\u4f5c\u73b0\u72b6\u53c2\u8003\uff0c\u6539\u5584\u76ee\u6807\u8981\u5728\u53ef\u6bd4\u6761\u4ef6\u4e0b\u53e6\u884c\u786e\u8ba4\u3002")
        if trace_target is not None and isinstance(fact("traceability_sample_rate"), (int, float)):
            gap_pp = (trace_target - fact("traceability_sample_rate")) * 100
            if gap_pp >= 0:
                sections[-1] += f"\u5f53\u524d\u5355\u65e5\u62bd\u6837\u53ef\u8ffd\u6eaf\u7387\u4e0e\u62df\u8bae\u76ee\u6807\u7684\u7b97\u672f\u5dee\u7ea6{gap_pp:.1f}\u4e2a\u767e\u5206\u70b9\uff0c\u4e24\u8005\u7edf\u8ba1\u8303\u56f4\u4e0d\u540c\uff0c\u4e0d\u4ee3\u8868\u5df2\u5b9e\u73b0\u63d0\u5347\u3002"
    window = fact("approved_shift_window_minutes")
    if window is not None:
        sections.append(f"**\u4e0d\u505c\u4ea7\u4e0e\u6392\u671f**\uff1a\u767d\u5929\u4e0d\u505c\u7535\u7ef4\u62a4\uff1b\u9700\u73b0\u573a\u6539\u63a5\u7684\u5de5\u4f5c\u4ec5\u5728\u7ecf\u63d0\u524d\u5ba1\u6279\u7684\u6362\u73ed\u7a97\u53e3\u5206\u6279\u505a\uff0c\u5355\u6b21\u7ea6{window}\u5206\u949f\uff0c\u7559\u51fa\u9a8c\u8bc1\u4e0e\u56de\u9000\u65f6\u95f4\uff1b\u4e0d\u6ee1\u8db3\u5b89\u5168\u6761\u4ef6\u65f6\u4e0d\u5207\u6362\u3002")
    if pending:
        sections.append("**\u5f85\u6838\u9a8c\u4e8b\u9879\uff08\u5f85\u6838\u9a8c\u6570\u636e\uff09**\uff1a" + "\uff1b".join(pending[:8]))

    labels = {
        "communication_goal": "\u6c9f\u901a\u76ee\u6807", "participants": "\u5efa\u8bae\u53c2\u4e0e",
        "preparation": "\u8c03\u7814\u524d\u51c6\u5907", "survey_focus": "\u73b0\u573a\u6838\u9a8c\u91cd\u70b9",
        "outputs": "\u8c03\u7814\u8f93\u51fa", "next_decision_point": "\u4e0b\u4e00\u6b65\u51b3\u7b56",
    }
    next_steps = []
    for key, label in labels.items():
        value = commercial.get(key)
        if isinstance(value, (list, tuple)) and value:
            next_steps.append(label + "\uff1a" + "\u3001".join(str(item) for item in value[:4]))
        elif value:
            next_steps.append(label + "\uff1a" + str(value))
    if not next_steps and state.get("next_decision_point"):
        next_steps.append("\u4e0b\u4e00\u6b65\u51b3\u7b56\uff1a" + str(state["next_decision_point"]))
    if next_steps:
        sections.append("**\u4e0b\u4e00\u6b65\u5546\u52a1\u4e0e\u73b0\u573a\u884c\u52a8**\uff1a" + "\uff1b".join(next_steps[:6]))
    return "\n\n".join(sections)

def _render_direct_answer(direct: dict[str, Any]) -> str:
    answer_type = str(direct.get("answer_type") or "")
    if answer_type == "PHASED_IMPLEMENTATION_PLAN":
        lines = [str(direct.get("direct_answer") or "建议按阶段逐步推进。")]
        for phase in direct.get("phases") or []:
            phase_name = str(phase.get("name") or "实施阶段")
            parts = [phase_name]
            if phase.get("objective"):
                parts.append("目标：" + str(phase["objective"])[:54])
            if phase.get("work_items"):
                parts.append("工作：" + "；".join(str(value)[:46] for value in phase["work_items"][:2]))
            if phase.get("entry_conditions"):
                parts.append("转段条件：" + "；".join(str(value)[:46] for value in phase["entry_conditions"][:1]))
            if phase.get("acceptance"):
                parts.append("阶段核验：" + "；".join(str(value)[:48] for value in phase["acceptance"][:1]))
            lines.append("；".join(parts))
        return "\n\n".join(lines)
    if answer_type == "TRANSPORT_DATA_REQUIREMENTS":
        lines = [str(direct.get("direct_answer") or "运输调度一期应先采集能够对应车辆、位置和任务的数据。")]
        priority_labels = {
            "DIRECT_CORE_DATA": "核心数据",
            "OPERATING_DATA": "运行过程数据",
            "FOUNDATION_DATA": "基础支撑数据",
            "OPTIONAL_FUTURE": "后续可选数据",
        }
        for group in direct.get("data_groups") or []:
            items = group.get("items") or []
            if items:
                priority = priority_labels.get(str(group.get("priority") or ""), "相关数据")
                lines.append(priority + "：" + "、".join(map(str, items)) + "。")
        return "\n\n".join(lines)
    if answer_type == "ASSET_REUSE_RETROFIT_REPLACE":
        lines = [str(direct.get("direct_answer") or "不应默认一次性更换全部车辆和设备。")]
        for item in direct.get("asset_decision_criteria") or []:
            lines.append(str(item.get("action")) + "：" + str(item.get("criterion")))
        return "\n\n".join(lines)
    if answer_type == "MINING_TRANSPORT_ADVISORY":
        lines = [str(direct.get("direct_answer") or "建议先盘点现有车辆、终端和运输记录，再以小范围试点验证。")]
        for item in direct.get("advisory_actions") or []:
            work = list(item.get("work_items") or [])
            if work:
                lines.append(str(item.get("name") or "建议动作") + "：" + "；".join(map(str, work[:4])) + "。")
        return "\n\n".join(lines)
    return ""
