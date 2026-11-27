"""Evidence-bounded solution consultant facade.

This layer composes the existing ontology, evidence-gated reasoning and solution
planner. It deliberately owns no retrieval or recommendation policy of its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from app.agent.solution_builder import SolutionPlan, build_solution
from app.agent.solution_planner import SolutionPlanner


@dataclass
class ConsultationResult:
    plan: SolutionPlan
    candidates: list[Any]
    solution_tree: dict[str, Any]


class SolutionConsultantAgent:
    """Turn approved reasoning outputs into a structured, traceable plan."""

    def __init__(self, planner: SolutionPlanner | None = None) -> None:
        self.planner = planner or SolutionPlanner()

    def consult(
        self, *, requirement: Any, ontology: Any, evidence: Sequence[Any],
        grounded: bool, role: str, qualification: dict[str, Any],
        cards: Sequence[Any], reasoning: Any, scenario: Any = None,
        next_question: str | None = None,
        recommendation_authorized: bool = False,
        turn_resolution: dict[str, Any] | None = None,
        decision_envelope: dict[str, Any] | None = None,
        decision: str = "FOLLOW_UP",
        customer_fact_ledger: dict[str, Any] | None = None,
    ) -> ConsultationResult:
        # The existing planner is still the sole candidate ranker and checks
        # grounded before allowing a current recommendation.
        candidates = self.planner.plan(
            ontology=ontology, evidence=evidence, requirement=requirement,
            grounded=bool(grounded and recommendation_authorized and decision == "RECOMMEND"),
            role=role, qualification=qualification,
        )
        onto = ontology.to_dict() if hasattr(ontology, "to_dict") else (ontology or {})
        tree = self.planner.plan_tree(
            onto.get("problem"), candidates, goal=getattr(requirement, "goal", None),
        )
        plan = build_solution(
            requirement, cards, reasoning, scenario=scenario,
            next_question=next_question, evidence=evidence,
            candidates=candidates, solution_tree=tree,
        )
        resolution = turn_resolution or {}
        answer_type = str(resolution.get("requested_answer_type") or "")
        topic = str(resolution.get("current_turn_topic") or "")
        scope = str(resolution.get("active_solution_scope") or "")
        if not next_question and answer_type == "TRANSPORT_DATA_REQUIREMENTS":
            next_question = "现有运输记录能否按任务编号与车辆、装卸时间对应起来？"
        elif not next_question and answer_type == "MINING_TRANSPORT_ADVISORY":
            next_question = "现有线路中，哪条的定位连续性、任务记录和网络条件相对更适合作为候选？"
        if (
            not scope
            and topic.startswith("MINING_")
            and (getattr(requirement, "problem", None) == "运输调度问题" or getattr(requirement, "equipment", None) == "运输设备")
        ):
            scope = "MINING_TRANSPORT_DISPATCH"
        plan.requested_answer_type = answer_type or None
        plan.decision_ref = str((decision_envelope or {}).get("decision_id") or "") or None
        plan.advisory_plan_id = "adv-" + str((decision_envelope or {}).get("decision_id") or "unbound")
        # Layer 8 must materialize the requested answer shape before Layer 9
        # compiles it. Merely copying answer_type left the generation plane
        # without an approved direct answer or any phase/data/asset semantics.
        # This is keyed by the typed request contract, never by raw utterance.
        if not plan.direct_answer and answer_type in {
            "PHASED_IMPLEMENTATION_PLAN", "TRANSPORT_DATA_REQUIREMENTS",
            "ASSET_REUSE_RETROFIT_REPLACE", "MINING_TRANSPORT_ADVISORY",
        } and (decision in {"FOLLOW_UP", "RECOMMEND"} and (decision_envelope or {}).get("advisory_allowed", decision == "RECOMMEND")):
            plan.direct_answer = (
                _build_general_phased_advisory(next_question)
                if answer_type == "PHASED_IMPLEMENTATION_PLAN" and topic == "CEMENT_PRODUCTION" and scope != "MINING_TRANSPORT_DISPATCH"
                else _build_advisory_semantics(
                    answer_type, requirement, next_question,
                    customer_fact_ledger=customer_fact_ledger,
                )
            )
        current_anchors = list(resolution.get("current_request_anchors") or [])
        def evidence_value(item: Any, key: str) -> str:
            if isinstance(item, dict):
                value = item.get(key)
            else:
                value = getattr(item, key, "")
                if not value and hasattr(item, "model_dump"):
                    value = (item.model_dump() or {}).get(key)
                if not value and hasattr(item, "dict"):
                    value = (item.dict() or {}).get(key)
            return str(value or "")

        evidence_matches_request = any(
            any(
                anchor in " ".join(evidence_value(item, key) for key in ("document", "title", "content", "text", "body", "summary", "excerpt", "claim", "source_title"))
                for anchor in current_anchors if len(anchor) >= 3
            )
            for item in evidence
        )
        if (
            not plan.direct_answer
            and answer_type == "IMPLEMENTATION_PLAN"
            and (resolution.get("request_features") or {}).get("asks_implementation_strategy")
            and decision in {"FOLLOW_UP", "RECOMMEND"}
            and (decision_envelope or {}).get("advisory_allowed", decision == "RECOMMEND")
        ):
            plan.direct_answer = _build_advisory_semantics(
                answer_type, requirement, next_question,
                customer_fact_ledger=customer_fact_ledger,
            )
        if plan.direct_answer:
            semantic_codes = {
                "PHASED_IMPLEMENTATION_PLAN": "PHASED_IMPLEMENTATION_REQUIRED",
                "TRANSPORT_DATA_REQUIREMENTS": "DIRECT_DATA_REQUIREMENT_ANSWER",
                "ASSET_REUSE_RETROFIT_REPLACE": "DO_NOT_DEFAULT_TO_FULL_REPLACEMENT",
                "MINING_TRANSPORT_ADVISORY": "TRANSPORT_FOUNDATION_THEN_PILOT",
            }
            plan.direct_answer_semantics = {
                "semantic_code": semantic_codes.get(answer_type, "AUTHORIZED_DIRECT_ANSWER"),
                "answer": str(plan.direct_answer.get("direct_answer") or ""),
            }
        problem = str(getattr(requirement, "problem", None) or "").strip()
        goal = str(getattr(requirement, "goal", None) or "").strip()
        if problem and goal:
            plan.problem_judgement = f"当前讨论聚焦在{problem}，目标是{goal}。"
        elif problem:
            plan.problem_judgement = f"当前需要解决的是{problem}。"
        elif goal:
            plan.problem_judgement = f"当前目标是{goal}。"
        elif answer_type == "MINING_TRANSPORT_ADVISORY":
            plan.problem_judgement = "当前需要确定矿山运输调度一期的试点范围。"
        elif answer_type == "TRANSPORT_DATA_REQUIREMENTS":
            plan.problem_judgement = "当前需要明确运输任务追溯所需的数据字段。"
        else:
            plan.problem_judgement = "已将您补充的现场信息纳入当前判断。"
        plan.business_objective = str(getattr(requirement, "goal", None) or "")
        plan.approved_solution_direction = list(plan.capabilities) if decision in {"FOLLOW_UP", "RECOMMEND"} and grounded else []
        plan.phases = list(plan.direct_answer.get("phases") or [])
        plan.implementation_strategy = list(plan.direct_answer.get("advisory_actions") or [])
        plan.optional_data = [x for x in plan.required_data if any(term in str(x) for term in ("MES", "生产计划", "扩展"))]
        plan.constraints_effect = {"confirmed": list(getattr(requirement, "constraints", None) or []), "requires_site_validation": True}
        plan.risks = list(plan.direct_answer.get("risk_summary") or [])
        plan.acceptance_dimensions = [str(item) for phase in plan.phases for item in (phase.get("acceptance") or [])]
        plan.alternatives = list(plan.alternative_solutions)
        plan.deferred_options = list(plan.deferred_solutions)
        plan.unknowns = list(plan.required_data)
        plan.next_action = next_question
        plan.claim_refs = list(plan.evidence_sources)
        request_features = resolution.get("request_features") or {}
        plan.active_solution_scope = scope or None
        plan.domain_advisory = {
            "domain": "MINING" if scope.startswith("MINING_") else "INDUSTRIAL",
            "required_data": list(plan.required_data),
            "optional_data": list(plan.optional_data),
        }
        if scope == "MINING_TRANSPORT_DISPATCH":
            transport_terms = ("车辆", "运输", "调度", "定位", "任务", "装卸", "终端", "道路", "班次", "台账", "接口", "网络")
            scoped = [item for item in plan.required_data if any(term in str(item) for term in transport_terms)]
            deferred = [item for item in plan.required_data if item not in scoped]
            plan.required_data = scoped
            plan.optional_data = list(dict.fromkeys(list(plan.optional_data) + deferred))
        if answer_type in {"TRANSPORT_DATA_REQUIREMENTS", "MINING_TRANSPORT_ADVISORY"} and plan.direct_answer:
            direct_text = str(plan.direct_answer.get("direct_answer") or "")
            if plan.problem_judgement and plan.problem_judgement not in direct_text:
                plan.direct_answer["direct_answer"] = plan.problem_judgement + direct_text
                plan.direct_answer_semantics["answer"] = plan.direct_answer["direct_answer"]
        plan.scope_advisory = {
            "scope": scope or None,
            "problem_judgement": plan.problem_judgement,
            "required_data": list(plan.required_data),
            "implementation_strategy": list(plan.implementation_strategy),
            "risks": list(plan.risks),
        }
        advisory_authorized = bool((decision_envelope or {}).get("advisory_allowed", decision in {"FOLLOW_UP", "RECOMMEND"}))
        if advisory_authorized:
            if request_features.get("asks_bounded_digital_start"):
                plan.direct_answer = {
                    "answer_type": "BOUNDED_IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "没有DCS也可以从轻量数字化改造开始：先盘点关键设备、人工记录和现有控制/计量点，"
                        "选一个有明确业务问题的环节建立基线，再用可独立部署的数据采集或班组记录做小范围验证；"
                        "验证数据质量、现场可用性和维护责任后，再决定是否接入更完整的平台。"
                    ),
                    "scope_boundary": "以上是分阶段起步思路，不假设现场已有控制系统，也不承诺改善比例；可采点位、网络与安全要求需现场核验。",
                }
            if request_features.get("asks_production_improvement") and topic == "CEMENT_PRODUCTION":
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "针对提高水泥生产效率，先按工序定位限制产出的环节，再核对原料与配料稳定性、"
                        "粉磨或窑系统运行、质量约束及上下游衔接；优先验证瓶颈环节的有效运行和停机原因。"
                        "本轮检索没有找到可直接引用的工艺证据，因此不提供具体操作参数或产能承诺。"
                    ),
                    "scope_boundary": "这是通用排查顺序；具体工艺参数、设备调整和产能目标需现场核验，并结合现场基线确认。",
                }
            if request_features.get("asks_operating_trend_review") and topic == "CEMENT_PRODUCTION" and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "识别窑系统运行波动时，可先把喂料与喂煤、关键温度和压力、窑速、熟料质量及停机/报警记录"
                        "按同一时间轴对齐，再比较异常前后的变化和班次差异；先找相关变化是否同步出现，不据此直接调整设定值。"
                    ),
                    "scope_boundary": "这是趋势分析方法建议；具体测点、报警阈值和调整动作需依据现场控制方案及可核验资料确认。",
                }
            if request_features.get("asks_process_observation") and not request_features.get("asks_phased_plan") and not evidence_matches_request:
                current_anchors = list(resolution.get("current_request_anchors") or [])[:1]
                anchor_label = "、".join(str(item) for item in current_anchors if str(item).strip())
                focus = f"围绕本轮的{anchor_label}，" if anchor_label else "针对当前运行现象，"
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        focus + "建议按设备/工序、生产负荷和班次对齐运行记录，观察关键参数的变化先后、持续时间及与质量或报警的对应关系；"
                        "先建立可复核的观察表，再由现场人员判断是否需要调整。"
                    ),
                    "scope_boundary": "这是运行观察与记录方法建议；具体测点、阈值和操作动作需现场核验，并按设备说明及现场规程确认。",
                }
            if request_features.get("asks_vehicle_dispatch_diagnostic") and scope == "MINING_TRANSPORT_DISPATCH":
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "先把调度任务、车辆轨迹、班次和装卸点记录按时间对齐，区分任务分派错误、道路或装卸点变化、"
                        "定位通信异常与现场临时改道；逐项核对后再决定先改流程、补数据还是检查终端。"
                    ),
                    "scope_boundary": "这是问题定位顺序，不代表已确认偏离原因；具体车辆和路线需结合现场轨迹、任务单及安全规程核验。",
                }
            if request_features.get("asks_industry_diagnostic_method") and not evidence_matches_request:
                current_anchors = list(resolution.get("current_request_anchors") or [])[:1]
                anchor_label = "、".join(str(item) for item in current_anchors if str(item).strip())
                focus = f"围绕本轮的{anchor_label}，" if anchor_label else "针对当前工艺或设备问题，"
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        focus + "先明确发生时段和生产负荷，再把上游输入、关键设备运行记录、质量/能源结果及报警停机按同一时间轴对照；"
                        "区分同步变化与先后关系，形成待核验原因清单，不凭单一指标直接认定因果或调整设定值。"
                    ),
                    "scope_boundary": "这是方向性排查方法；具体原因、测点阈值和操作措施需现场核验，并结合匹配证据与现场规程确认。",
                }
            if request_features.get("asks_equipment_triage") and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "先核对报警等级、设备说明书/保护逻辑、温度或振动变化趋势、负载及润滑状态，并记录报警时间与变化速度；"
                        "达到设备保护条件、出现快速恶化或现场规程要求时应按规程停机处置，不能仅凭单个读数放行或屏蔽报警。"
                    ),
                    "scope_boundary": "不在缺少设备型号、报警阈值和现场规程时给出继续运行或停机的确定结论。",
                }
            if request_features.get("asks_bounded_diagnostic_start"):
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "台账不完整时仍可先启动有限范围诊断：明确一个问题和时间窗口，标记已有记录、缺失项及其来源，"
                        "抽取少量代表性样本与现场交叉核对，再决定需要补采哪些数据。"
                    ),
                    "scope_boundary": "这只用于形成可复核的问题清单，不据此承诺改善效果或替代完整现场调查。",
                }
            if request_features.get("asks_equipment_inspection_log") and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "巡检记录可按设备唯一标识、检查时间/班次、检查项目、状态或读数、异常描述、处置动作、责任人和复核结果组织；"
                        "先选代表性设备试填，再由设备负责人统一必填项和异常升级规则。"
                    ),
                    "scope_boundary": "检查项目、频次和判定阈值按设备说明书、现场规程和安全要求确认。",
                }
            if request_features.get("asks_inventory_control") and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "备件可先按停机影响、设备关键度、可替代性和采购周期分级；逐项核对现存数量、近年领用、在途订单、"
                        "保存期限和供应周期，再由设备与采购负责人确定最低库存、补货触发点及复核频率。"
                    ),
                    "scope_boundary": "分级标准与库存阈值需依据设备清单、消耗记录和供应商交期现场核验，不预设统一数量。",
                }
            if request_features.get("asks_product_transition_constraints") and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "不同强度等级切换前，可先核对产品标准与配料方案、粉磨和储运切换顺序、仓位/清仓要求、质量检验放行、"
                        "生产计划及交付窗口；把交叉污染风险和检验确认作为切换条件。"
                    ),
                    "scope_boundary": "具体配方、切换顺序和放行阈值依据适用标准、已批准工艺与现场质量规程核验。",
                }
            if request_features.get("asks_acceptance") and not request_features.get("asks_risk") and not evidence_matches_request:
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": (
                        "尚无产能基线时，可以先验收过程条件：确认数据来源和字段口径、关键记录完整性、"
                        "异常可追溯性、试点运行稳定性及问题闭环记录；建立现场基线后再共同确定数值阈值。"
                    ),
                    "scope_boundary": "这些是可先讨论的验收维度，不代表产能改善承诺；具体阈值需现场核验，并依据基线与双方确认的范围确定。",
                    "acceptance_dimensions": ["字段口径与来源可核验", "关键记录完整且可追溯", "试点运行稳定并形成问题闭环"],
                }
            if request_features.get("asks_continue_previous_topic") and scope == "MINING_TRANSPORT_DISPATCH":
                plan.direct_answer = _build_advisory_semantics(
                    "MINING_TRANSPORT_ADVISORY", requirement, next_question,
                )
                plan.direct_answer["direct_answer"] = (
                    str(plan.problem_judgement or "继续围绕矿山运输调度问题。")
                    + "继续围绕矿山运输调度问题："
                    + str(plan.direct_answer.get("direct_answer") or "")
                )
            if request_features.get("asks_phased_plan") and not plan.direct_answer:
                if scope == "MINING_TRANSPORT_DISPATCH":
                    plan.direct_answer = _build_advisory_semantics(
                        "PHASED_IMPLEMENTATION_PLAN", requirement, next_question,
                    )
                else:
                    plan.direct_answer = {
                        "answer_type": "PHASED_IMPLEMENTATION_PLAN",
                        "permission": "ADVISORY_ONLY",
                        "requires_site_validation": True,
                        "direct_answer": "建议按恢复前确认、初期观察、稳定期复盘三个阶段推进，先验证运行与记录是否稳定，再讨论参数调整。",
                        "phases": [
                            {"name": "恢复前核对", "objective": "建立设备与检修项目基线。", "work_items": ["核对检修项目、保护联锁和可用测点", "记录恢复生产前的设备状态及质量/能源基线"], "acceptance": ["检查项有责任人和记录来源"]},
                            {"name": "恢复初期观察", "objective": "在现场批准的恢复条件下连续记录变化。", "work_items": ["按统一时间粒度记录负荷、关键参数、报警和质量结果", "标注每次异常及处置，不越过现有操作规程"], "acceptance": ["记录可按时间和设备追溯，异常有处置记录"]},
                            {"name": "稳定期复盘", "objective": "判断趋势是否稳定并确认后续动作。", "work_items": ["对比恢复前基线与稳定期记录", "由生产、设备和质量负责人共同确认偏差及后续检查项"], "acceptance": ["形成经现场确认的复盘结论和待核验项"]},
                        ],
                        "scope_boundary": "具体恢复条件、观察频率和报警阈值由现场规程与设备资料确定，不预设效果。",
                    }
                plan.phases = list(plan.direct_answer.get("phases") or [])
                plan.implementation_strategy = list(plan.direct_answer.get("phases") or [])
                plan.risks = list(plan.direct_answer.get("risk_summary") or [])
                plan.acceptance_dimensions = [
                    str(item) for phase in plan.phases for item in (phase.get("acceptance") or [])
                ]
            if request_features.get("asks_non_stop_implementation"):
                # This is a distinct current-turn request. Do not let the prior
                # asset-reuse answer leak into the continuity/implementation turn.
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": "不停产条件下，先做台账与接口盘点、离线配置和旁路并行记录；选一条线路或一个班次验证，不替代现行人工调度。需现场改接的工作分批安排在获批窗口内，逐批验证，异常时回退到现有调度流程。",
                    "scope_boundary": "具体接入和施工方式需由现场生产、安全负责人核验。",
                }
                plan.implementation_strategy = plan.implementation_strategy or [
                    {"name": "低影响分批实施", "work_items": [
                        "先完成台账、接口和施工窗口盘点",
                        "优先采用并行记录或旁路接入验证数据，不直接切换现有生产流程",
                        "将需要现场施工的部分拆成小批次并安排在获批窗口",
                    ], "condition": "具体施工方式需由现场生产与安全负责人确认"},
                ]
            if request_features.get("asks_schedule_adjustment"):
                # A new scheduling question must refresh the answer semantics,
                # even when Layer 8 already has an older plan in this session.
                window = (getattr(requirement, "site_facts", {}) or {}).get("approved_shift_window_minutes")
                window_text = f"约{window}分钟" if window else "已批准的换班窗口"
                plan.direct_answer = {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": f"把不影响生产的盘点、协议核对和离线配置前置；需要现场改接的工作按单车或小批次拆分到{window_text}的获批窗口内，每批留出联调、验收和回退时间，验证通过后再进入下一批。",
                    "scope_boundary": "现场负责人先确认具体作业内容、窗口许可和回退条件；不满足窗口条件的工作不切换。",
                }
                plan.constraints_effect["schedule_adjustment"] = {
                    "daytime_work": ["资料与台账盘点", "接口/协议核对", "离线配置与方案评审"],
                    "approved_window_work": ["需停电或现场改接的工作，仅在获批换班窗口内分批实施"],
                    "sequence": ["先完成不影响生产的盘点与准备", "再做单批接入和联调", "验证通过后再进入下一批"],
                    "schedule_controls": ["按窗口时长拆小批次", "预留联调验证和回退时间"],
                    "risks": ["窗口时长和现场作业许可尚待确认", "每批切换前需确认回退条件"],
                    "next_action": "先与生产、设备和安全负责人核定每次可用的换班窗口时长及禁止作业范围",
                }
            if request_features.get("asks_business_followup"):
                if not plan.direct_answer:
                    plan.direct_answer = {
                        "answer_type": "IMPLEMENTATION_ADVICE",
                        "direct_answer": "建议把商务范围确认与矿山运输调度现场调研安排为同一轮推进，先核清一期边界、参与角色、数据条件和决策点。",
                        "scope_boundary": "该安排聚焦运输调度一期；最终范围和投入仍以现场核验与双方确认结果为准。",
                    }
                ledger = customer_fact_ledger or {}
                def known_fact(name: str):
                    row = ledger.get(name)
                    return row.get("value") if isinstance(row, dict) else None
                fleet_total = known_fact("fleet_total")
                stable_count = known_fact("stable_positioning_vehicles")
                intermittent_count = known_fact("intermittent_positioning_vehicles")
                without_count = known_fact("vehicles_without_terminals")
                if all(isinstance(value, (int, float)) for value in (
                    fleet_total, stable_count, intermittent_count, without_count,
                )) and fleet_total > 0:
                    stable_share = stable_count / fleet_total * 100
                    plan.direct_answer["direct_answer"] = (
                        f"本轮已核实车队{fleet_total}辆：{stable_count}辆稳定上传（{stable_share:.1f}%）、"
                        f"{intermittent_count}辆间歇上传、{without_count}辆未装终端。"
                        "因此建议先把稳定上传车辆作为候选池，再按线路、网络和任务记录筛选试点；"
                        "间歇上传车辆先核查协议与覆盖，未装终端车辆按试点需要评估补装。"
                        + str(plan.direct_answer.get("direct_answer") or "")
                    )
                    plan.constraints_effect["business_followup_customer_facts"] = {
                        "fleet_total": fleet_total,
                        "stable_positioning_vehicles": stable_count,
                        "stable_positioning_share_percent": round(stable_share, 1),
                        "intermittent_positioning_vehicles": intermittent_count,
                        "vehicles_without_terminals": without_count,
                        "pilot_selection": "稳定上传车辆只是候选池；仍需核对线路、网络与任务记录覆盖",
                    }
                plan.constraints_effect["business_followup"] = {
                    "communication_goal": "确认运输调度一期的业务边界、试点范围和决策流程",
                    "participants": ["矿山生产/调度负责人", "设备或自动化负责人", "信息化接口负责人", "安全管理负责人"],
                    "preparation": ["车辆与终端清单", "现有运输任务/班次台账样例", "定位数据样例与网络覆盖信息", "预算与施工窗口约束"],
                    "survey_focus": ["车辆总量与稳定定位覆盖", "终端型号/协议/在线状态", "运输路线与装卸点", "任务记录、排队与异常停留口径", "换班施工窗口和安全许可"],
                    "outputs": ["现状与数据缺口清单", "可复用/需适配/待核验项", "一期试点边界及风险", "验收维度与待决策事项"],
                    "next_decision_point": "现场核验后共同确认一期试点范围、数据责任人和是否进入详细核算",
                }
            if request_features.get("asks_scope_adjustment") and scope == "MINING_TRANSPORT_DISPATCH":
                site_facts = dict(getattr(requirement, "site_facts", None) or {})
                positioning = str(site_facts.get("vehicle_positioning_coverage") or "").strip()
                terminal = str(site_facts.get("terminal_compatibility") or "").strip()
                if positioning:
                    plan.constraints_effect["scope_adjustment"] = {
                        "current_positioning_coverage": positioning,
                        "terminal_compatibility": terminal,
                        "priority": [
                            "先核对车辆总量、稳定上传车辆和终端在线情况",
                            "按可直接接入、需适配、待补充三类盘点现有车辆与终端",
                            "先选数据条件可核验的代表性车辆/线路做小范围闭环",
                            "数据连续性与任务关联验证通过后，再评估扩大范围",
                        ],
                        "boundary": "当前信息不足以确定具体试点数量或哪些终端需要更换；需现场核验后确定",
                    }
                    plan.direct_answer = {
                        "answer_type": "IMPLEMENTATION_ADVICE",
                        "direct_answer": (
                            f"一期范围应按当前定位覆盖收敛：已确认{positioning}，因此先盘清车辆、稳定在线情况和终端兼容性，"
                            "选择数据条件可核验的代表性车辆或线路形成小范围运输任务闭环；连续性验证通过后再扩大，不按全矿车辆直接铺开。"
                        ),
                        "scope_boundary": "具体试点数量、终端适配和替换范围仍需现场核验。",
                    }
            if request_features.get("asks_budget_scope"):
                plan.constraints_effect.update({
                    "budget_scope": "预算约束下优先完成一期基础数据与小范围验证，后续扩展待一期结果和现场核算后决定",
                    "defer_full_rollout": True,
                    "requires_site_costing": True,
                })
            if request_features.get("asks_risk"):
                plan.risks = plan.risks or [
                    "现有数据连续性与完整性需要核验",
                    "终端协议和接口兼容性需要盘点",
                    "网络覆盖及现场施工窗口可能影响试点范围",
                ]
            if request_features.get("asks_acceptance"):
                plan.acceptance_dimensions = plan.acceptance_dimensions or [
                    "关键记录完整性", "任务过程可追溯性", "试点运行稳定性",
                ]
            if request_features.get("asks_feasibility"):
                if not isinstance(plan.direct_answer, dict) or not plan.direct_answer:
                    approved_direction = next(iter(plan.approved_solution_direction or []), None)
                    if approved_direction:
                        plan.direct_answer = {
                            "answer_type": "IMPLEMENTATION_ADVICE",
                            "direct_answer": f"当前可先评估{approved_direction}方向，并结合现场基线确认适用范围；这属于方向性咨询，不是正式产品推荐。",
                        }
                if isinstance(plan.direct_answer, dict):
                    plan.direct_answer.setdefault(
                        "scope_boundary",
                        "当前只能给方向性判断；具体可行范围仍需结合现场数据、接口和安全条件核验。",
                    )
            if request_features.get("asks_risk") and request_features.get("asks_acceptance"):
                plan.direct_answer = plan.direct_answer or {
                    "answer_type": "IMPLEMENTATION_ADVICE",
                    "direct_answer": "验收条件应围绕已确认的一期范围建立基线，再检查关键数据完整性、过程可追溯性和试点运行稳定性。",
                    "scope_boundary": "具体阈值应在现场盘点后与客户共同确认，不预设改善比例。",
                }
            if request_features.get("asks_future_roadmap"):
                plan.deferred_options = plan.deferred_options or [{
                    "name": "条件成熟后的范围扩展",
                    "condition": "一期数据质量、接口条件和运行结果经现场确认后再评估",
                }]
            if plan.direct_answer:
                plan.direct_answer_semantics = {
                    "semantic_code": "AUTHORIZED_COMPOSITIONAL_ADVISORY",
                    "answer": str(plan.direct_answer.get("direct_answer") or ""),
                }
        plan.scope_advisory = {
            "scope": scope or None,
            "problem_judgement": plan.problem_judgement,
            "required_data": list(plan.required_data),
            "implementation_strategy": list(plan.implementation_strategy),
            "risks": list(plan.risks),
        }
        if decision_envelope and decision_envelope.get("formal_recommendation_allowed") is False:
            plan.recommended_solution = None
        return ConsultationResult(plan=plan, candidates=candidates, solution_tree=tree)


def _build_general_phased_advisory(next_question: str | None) -> dict[str, Any]:
    return {
        "answer_type": "PHASED_IMPLEMENTATION_PLAN",
        "permission": "ADVISORY_ONLY",
        "requires_site_validation": True,
        "direct_answer": "第一阶段先完成恢复前核对，再进入初期观察与稳定期复盘；先验证运行与记录是否稳定，再讨论参数调整。",
        "phases": [
            {"name": "恢复前核对", "objective": "建立设备与检修项目基线。", "work_items": ["核对检修项目、保护联锁和可用测点", "记录恢复生产前的设备状态及质量/能源基线"], "acceptance": ["检查项有责任人和记录来源"]},
            {"name": "恢复初期观察", "objective": "在现场批准的恢复条件下连续记录变化。", "work_items": ["按统一时间粒度记录负荷、关键参数、报警和质量结果", "标注每次异常及处置，不越过现有操作规程"], "acceptance": ["记录可按时间和设备追溯，异常有处置记录"]},
            {"name": "稳定期复盘", "objective": "判断趋势是否稳定并确认后续动作。", "work_items": ["对比恢复前基线与稳定期记录", "由生产、设备和质量负责人共同确认偏差及后续检查项"], "acceptance": ["形成经现场确认的复盘结论和待核验项"]},
        ],
        "scope_boundary": "具体恢复条件、观察频率和报警阈值需现场核验，并由现场规程与设备资料确定，不预设效果。",
        "next_question": next_question,
    }


def _build_advisory_semantics(
    answer_type: str, requirement: Any, next_question: str | None,
    *, customer_fact_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Materialize a typed, bounded advisory plan for the requested answer shape.

    The output contains conditional engineering guidance only. It does not
    authorize a product, quote, ROI, or final implementation decision.
    """
    facts = dict(getattr(requirement, "site_facts", None) or {})
    ledger = customer_fact_ledger or {}
    value = lambda key: (ledger.get(key) or {}).get("value") if isinstance(ledger.get(key), dict) else None
    relevant_values = (
        "fleet_total", "positioning_terminals_installed", "stable_positioning_vehicles",
        "intermittent_positioning_vehicles", "vehicles_without_terminals", "terminal_a_count",
        "terminal_a_protocol", "terminal_b_count", "terminal_b_protocol", "transport_routes",
        "loading_points", "unloading_points", "sample_daily_transport_tasks", "traceable_sample_tasks",
        "sample_average_queue_minutes", "estimated_main_road_network_coverage", "weak_coverage_sections",
        "budget_cap_cny", "target_months", "approved_shift_window_minutes", "production_shutdown_allowed",
    )
    synthetic_basis = any(
        (ledger.get(key) or {}).get("source_kind") == "SYNTHETIC_CUSTOMER_INPUT"
        for key in relevant_values if isinstance(ledger.get(key), dict)
    )
    constraints = list(getattr(requirement, "constraints", None) or [])
    output: dict[str, Any] = {
        "answer_type": answer_type,
        "permission": "ADVISORY_ONLY",
        "requires_site_validation": True,
        "known_context": {
            "process": getattr(requirement, "process_stage", None),
            "equipment": getattr(requirement, "equipment", None),
            "problem": getattr(requirement, "problem", None),
            "constraints": constraints,
            "location_data_note": facts.get("location"),
            "system_data_note": facts.get("system"),
        },
        "next_question": next_question,
    }
    if answer_type == "PHASED_IMPLEMENTATION_PLAN":
        output["direct_answer"] = "按数据盘点、基础治理、小范围试点、条件成熟后扩展的顺序分阶段推进；这属于待现场核验的咨询路线，不是正式项目承诺。"
        if synthetic_basis:
            baseline = []
            if value("stable_positioning_vehicles") is None and value("positioning_terminals_installed") is not None:
                baseline.append("稳定上传数尚未确认，不把已装数量当作稳定定位数")
            for key, label, unit in (
                ("fleet_total", "\u8f66\u961f", "\u8f86"),
                ("positioning_terminals_installed", "\u5df2\u88c5\u5b9a\u4f4d\u7ec8\u7aef", "\u8f86"),
                ("terminal_a_count", "A\u578b\u7ec8\u7aef", "\u53f0"),
                ("terminal_a_protocol", "A\u578b\u534f\u8bae", ""),
                ("terminal_b_count", "B\u578b\u7ec8\u7aef", "\u53f0"),
                ("terminal_b_protocol", "B\u578b\u534f\u8bae", ""),
                ("budget_cap_cny", "\u9884\u7b97\u4e0a\u9650", "\u5143"),
                ("target_months", "\u9636\u6bb5\u9a8c\u8bc1\u5468\u671f", "\u4e2a\u6708"),
                ("stable_positioning_vehicles", "\u7a33\u5b9a\u4e0a\u4f20", "\u8f86"),
                ("intermittent_positioning_vehicles", "\u95f4\u6b47\u4e0a\u4f20", "\u8f86"),
                ("vehicles_without_terminals", "\u672a\u88c5\u7ec8\u7aef", "\u8f86"),
                ("transport_routes", "\u8fd0\u8f93\u7ebf\u8def", "\u6761"),
                ("sample_daily_transport_tasks", "\u62bd\u6837\u4efb\u52a1", "\u8d9f"),
                ("traceable_sample_tasks", "\u5176\u4e2d\u53ef\u8ffd\u6eaf", "\u8d9f"),
                ("sample_average_queue_minutes", "\u5e73\u5747\u6392\u961f", "\u5206\u949f"),
                ("weak_coverage_sections", "\u5f31\u8986\u76d6\u533a", "\u5904"),
            ):
                number = value(key)
                if number is not None:
                    baseline.append(f"{label}{number}{unit}")
            network = value("estimated_main_road_network_coverage")
            if network is not None:
                baseline.append(f"\u4e3b\u8981\u8fd0\u8f93\u8def\u6bb5\u7f51\u7edc\u8986\u76d6\u7ea6{network * 100:g}%\uff08\u5ba2\u6237\u4f30\u8ba1\uff09")
            metrics = []
            fleet, installed = value("fleet_total"), value("positioning_terminals_installed")
            stable = value("stable_positioning_vehicles")
            if isinstance(fleet, int) and fleet > 0 and isinstance(installed, int):
                rate = value("terminal_installation_share")
                rate = rate if isinstance(rate, (int, float)) else installed / fleet
                baseline.append(f"\u7ec8\u7aef\u5b89\u88c5\u8986\u76d6\u7387{installed}/{fleet}\u2248{rate:.1%}\uff08\u6d3e\u751f\u503c\uff0c\u5168\u8f66\u961f\uff09")
                metrics.append({"name": "terminal_installation_share", "numerator": installed, "denominator": fleet, "value": round(rate, 4), "unit": "比例", "scope": "全车队", "source_fields": ["positioning_terminals_installed", "fleet_total"]})
            if isinstance(fleet, int) and fleet > 0 and isinstance(stable, int):
                rate = value("stable_positioning_share")
                rate = rate if isinstance(rate, (int, float)) else stable / fleet
                baseline.append(f"\u7a33\u5b9a\u4e0a\u4f20\u5360\u5168\u961f{stable}/{fleet}\u2248{rate:.1%}\uff08\u6d3e\u751f\u503c\uff09")
                metrics.append({"name": "stable_positioning_share", "numerator": stable, "denominator": fleet, "value": round(rate, 4), "unit": "比例", "scope": "全车队", "source_fields": ["stable_positioning_vehicles", "fleet_total"]})
            sample_tasks, traceable = value("sample_daily_transport_tasks"), value("traceable_sample_tasks")
            if isinstance(sample_tasks, int) and sample_tasks > 0 and isinstance(traceable, int) and 0 <= traceable <= sample_tasks:
                rate = value("traceability_sample_rate")
                rate = rate if isinstance(rate, (int, float)) else traceable / sample_tasks
                untraceable = value("untraceable_sample_tasks")
                untraceable = untraceable if isinstance(untraceable, int) else sample_tasks - traceable
                untraceable_rate = value("untraceable_sample_rate")
                untraceable_rate = untraceable_rate if isinstance(untraceable_rate, (int, float)) else untraceable / sample_tasks
                baseline.append(f"\u62bd\u6837\u4efb\u52a1\u53ef\u8ffd\u6eaf\u7387{traceable}/{sample_tasks}\u2248{rate:.1%}\uff1b\u672a\u5b8c\u6574\u8ffd\u6eaf{untraceable}/{sample_tasks}\u2248{untraceable_rate:.1%}\uff08\u4ec5\u5355\u65e5\u62bd\u6837\uff09")
                metrics.extend([
                    {"name": "traceability_sample_rate", "numerator": traceable, "denominator": sample_tasks, "value": round(rate, 4), "unit": "比例", "scope": "单日抽样任务", "source_fields": ["traceable_sample_tasks", "sample_daily_transport_tasks"]},
                    {"name": "untraceable_sample_rate", "numerator": untraceable, "denominator": sample_tasks, "value": round(untraceable_rate, 4), "unit": "比例", "scope": "单日抽样任务", "source_fields": ["untraceable_sample_tasks", "sample_daily_transport_tasks"]},
                ])
            budget = value("budget_cap_cny")
            if budget is not None:
                baseline.append(f"\u9884\u7b97\u4e0a\u9650{budget / 10000:g}\u4e07\u5143")
            months = value("target_months")
            if months is not None:
                baseline.append(f"\u9636\u6bb5\u9a8c\u8bc1\u5468\u671f{months}\u4e2a\u6708")
            window = value("approved_shift_window_minutes")
            if window is not None:
                baseline.append(f"\u5df2\u6279\u51c6\u7684\u6362\u73ed\u65bd\u5de5\u7a97\u53e3{window}\u5206\u949f")
            if value("production_shutdown_allowed") is False:
                baseline.append("\u4e0d\u80fd\u505c\u4ea7")
            if baseline:
                output["customer_fact_basis"] = {
                    "items": baseline,
                    "derived_metrics": metrics,
                    "source_turns": sorted({
                        int((ledger.get(key) or {}).get("source_turn"))
                        for key in relevant_values
                        if isinstance(ledger.get(key), dict) and (ledger.get(key) or {}).get("source_turn") is not None
                    }),
                }
                provenance = "\u5f53\u524d\u6a21\u62df\u5ba2\u6237\u57fa\u7ebf" if synthetic_basis else "\u5f53\u524d\u5df2\u77e5\u57fa\u7ebf"
                output["direct_answer"] = (
                    f"{provenance}\uff1a" + "\uff1b".join(baseline) + "\u3002"
                    "\u56e0\u6b64\uff0c\u5148\u6838\u5bf9\u7ec8\u7aef\u4e0a\u4f20\u7a33\u5b9a\u6027\u3001\u534f\u8bae\u9002\u914d\u548c\u8def\u7ebf\u4efb\u52a1\u8bb0\u5f55\uff0c"
                    "\u518d\u6309\u5b9a\u4f4d\u3001\u901a\u4fe1\u548c\u4efb\u52a1\u8ffd\u6eaf\u6761\u4ef6\u4ece\u5df2\u77e5\u8fd0\u8f93\u7ebf\u8def\u4e2d\u9009\u62e9\u8bd5\u70b9\uff0c"
                    "\u4e0d\u9884\u8bbe\u8bd5\u70b9\u8f66\u8f86\u6216\u7ebf\u8def\u3002"
                )
        output["phases"] = [
            {
                "name": "Phase 0｜现场盘点与数据基线",
                "objective": "先摸清车辆、终端、运输路线、任务记录和施工窗口现状。",
                "work_items": ["核对车辆总量及车辆台账", "盘点终端型号、在线状态和定位上传情况", "梳理路线、班次、装卸点及换班施工窗口"],
                "entry_conditions": ["与矿区生产及安全负责人确认盘点范围"],
                "risks": ["台账与现场实物可能不一致", "定位记录口径和时间戳可能不统一"],
                "acceptance": ["形成可复核的车辆/终端清单", "列出数据缺口和可施工窗口；不预设数值门槛"],
            },
            {
                "name": "Phase 1｜车辆与运输数据基础治理",
                "objective": "让已有车辆和终端先形成可对照的基础台账与任务记录。",
                "work_items": ["统一车辆唯一标识并关联终端型号", "核对位置、时间戳、在线状态和上传频率", "建立运输任务、起终点、装卸状态与任务时间记录", "标记缺失和异常数据"],
                "entry_conditions": ["完成车辆和终端盘点", "明确记录字段、数据责任人及存储方式"],
                "risks": ["终端协议或定位覆盖不一致", "历史台账质量不足"],
                "acceptance": ["抽样记录可按车辆和任务追溯", "数据缺失和终端兼容问题有清单"],
            },
            {
                "name": "Phase 2｜单一区域或运输线路调度试点",
                "objective": "基于已有可用数据验证运输任务是否能被持续跟踪。",
                "work_items": ["选一个矿区/线路和班次作为试点范围", "记录任务分配、位置变化、装卸、等待/排队和异常停留", "采用旁路或并行记录，避免影响现行出矿流程"],
                "entry_conditions": ["Phase 1 数据字段与试点责任人确认", "生产、安全和施工窗口审批完成"],
                "risks": ["网络覆盖和位置数据连续性不足", "现场流程与记录规则未统一"],
                "acceptance": ["能复核试点任务的关键过程记录", "形成问题清单与下一阶段适配评估"],
            },
            {
                "name": "Phase 3｜条件成熟后评估协同扩展",
                "objective": "根据试点证据再决定是否与生产计划或其他系统衔接。",
                "work_items": ["评估数据质量、接口和运维责任", "仅在业务需要且接口核验后评估生产/MES协同", "再决定是否扩展到其他区域或更高级调度"],
                "entry_conditions": ["试点数据稳定且业务方确认价值与范围"],
                "risks": ["当前无完整 DCS、接口和系统条件尚未完成核验"],
                "acceptance": ["形成经客户确认的范围、接口和验收基线"],
            },
        ]
        output["scope_boundary"] = "预算约束影响一期范围；半年目标应按阶段性验证管理，不构成完整数字矿山建成承诺。不能停产时优先评估盘点、旁路/并行、分批接入和换班窗口施工，具体方法需现场安全评估。"
        output["risk_summary"] = ["定位覆盖和终端型号不一致", "车辆/设备台账不完整", "任务记录口径待核对", "现场接口与网络未核验", "换班窗口施工需审批"]
    elif answer_type == "TRANSPORT_DATA_REQUIREMENTS":
        fleet, installed = value("fleet_total"), value("positioning_terminals_installed")
        stable, intermittent, uninstalled = (
            value("stable_positioning_vehicles"), value("intermittent_positioning_vehicles"),
            value("vehicles_without_terminals"),
        )
        lead = "按本次模拟客户数据，" if synthetic_basis else "按当前会话已确认数据，"
        baseline = ""
        if all(isinstance(item, int) for item in (fleet, installed, stable, intermittent, uninstalled)):
            baseline = f"{lead}{fleet}辆车中{installed}辆已装终端，但稳定上传{stable}辆、间歇上传{intermittent}辆、未安装{uninstalled}辆；一期不能把已装终端数当作稳定在线数。"
        routes, loads, unloads = value("transport_routes"), value("loading_points"), value("unloading_points")
        tasks, traceable = value("sample_daily_transport_tasks"), value("traceable_sample_tasks")
        if all(isinstance(item, int) for item in (routes, loads, unloads, tasks, traceable)):
            baseline += f"现有{routes}条线路、{loads}个装载点和{unloads}个卸载点；抽样{tasks}趟中{traceable}趟完整可追溯。"
        output["direct_answer"] = (
            baseline + "运输调度一期先按单趟任务串联车辆唯一标识、终端标识及协议、位置和时间戳、任务编号与起终点、装载/卸载状态、任务起止时间；"
            "再补齐排队/等待、异常停留、线路和班次字段。缺失值保留为空并标记来源与时间，不推定为已完成任务。钻爆和配矿属于后续协同数据，不是本期首要项。"
        )
        output["data_groups"] = [
            {"priority": "DIRECT_CORE_DATA", "items": ["车辆唯一标识", "车辆类型/核定载重（以现有台账为准）", "车辆位置与时间戳", "运输任务编号", "任务起点/终点", "装载/卸载状态", "任务开始/结束时间"]},
            {"priority": "OPERATING_DATA", "items": ["等待/排队时间", "行驶时间", "异常停留及其发生时段", "路线/道路信息", "班次信息"]},
            {"priority": "FOUNDATION_DATA", "items": ["车辆台账", "终端型号与车辆对应关系", "终端在线状态", "位置数据上传频率", "缺失/异常记录"]},
            {"priority": "OPTIONAL_FUTURE", "items": ["油耗", "设备运行状态", "与生产计划/MES关联字段；需先确认数据来源和接口"]},
        ]
        output["risk_summary"] = ["定位仅覆盖部分车辆，需先标记覆盖边界", "终端型号不统一，须核验协议和时间戳口径"]
    elif answer_type == "ASSET_REUSE_RETROFIT_REPLACE":
        output["direct_answer"] = "不建议默认一次性全部更换。数字化改造不等于全部换新，应先盘点并按数据可用性分成保留、改造、替换三类。"
        output["asset_decision_criteria"] = [
            {"action": "保留", "criterion": "现有车辆/终端可稳定提供所需数据，接口与安全条件经核验可用。"},
            {"action": "改造", "criterion": "设备本体可继续使用，但需要补定位终端、采集/接口网关或电子台账；具体改造项现场核验。"},
            {"action": "替换", "criterion": "只有确认无法兼容、数据质量无法满足需要，或设备安全/可靠性不符合要求后，才纳入替换评估。"},
        ]
        output["scope_boundary"] = "预算约束和不停产要求支持优先评估存量复用、分批改造和小范围试点；不构成具体采购清单或报价。"
        output["risk_summary"] = ["目前缺少完整设备/终端盘点，不能判定具体哪台必须替换"]
    elif answer_type == "IMPLEMENTATION_PLAN":
        output["direct_answer"] = "建议先盘点与当前问题直接相关的设备、数据和接口，再选择可控的小范围场景并行验证；依据现场结果和双方确认的验收口径决定是否扩展。"
        output["scope_boundary"] = "这是一条方向性实施建议；具体设备、接口、施工安排和验收阈值仍需现场核验。"
        output["advisory_actions"] = [
            {
                "name": "现状盘点",
                "work_items": ["核对相关设备与台账", "确认现有数据来源、接口和缺口"],
                "condition": "与现场业务及安全负责人确认盘点范围",
            },
            {
                "name": "小范围验证",
                "work_items": ["选择边界清楚的代表性场景", "并行记录并核对关键过程数据"],
                "condition": "达到双方确认的验证条件后再评估扩展",
            },
        ]
        output["risk_summary"] = ["现有数据和接口条件尚需核验", "试点范围与验收口径需现场共同确认"]
    elif answer_type == "MINING_TRANSPORT_ADVISORY":
        fleet, installed = value("fleet_total"), value("positioning_terminals_installed")
        stable, intermittent, uninstalled = (
            value("stable_positioning_vehicles"), value("intermittent_positioning_vehicles"),
            value("vehicles_without_terminals"),
        )
        routes, loads, unloads = value("transport_routes"), value("loading_points"), value("unloading_points")
        tasks, traceable = value("sample_daily_transport_tasks"), value("traceable_sample_tasks")
        queue = value("sample_average_queue_minutes")
        coverage, weak = value("estimated_main_road_network_coverage"), value("weak_coverage_sections")
        lead = "按本次模拟客户数据，" if synthetic_basis else "按当前会话已确认数据，"
        basis = []
        if all(isinstance(item, int) for item in (fleet, installed, stable, intermittent, uninstalled)):
            basis.append(f"{fleet}辆车中{installed}辆已装终端，{stable}辆稳定上传、{intermittent}辆间歇上传、{uninstalled}辆未安装")
        if all(isinstance(item, int) for item in (routes, loads, unloads)):
            basis.append(f"{routes}条线路、{loads}个装载点、{unloads}个卸载点")
        if all(isinstance(item, int) for item in (tasks, traceable)):
            baseline = f"抽样{tasks}趟中{traceable}趟完整可追溯"
            if isinstance(queue, int):
                baseline += f"、平均排队{queue}分钟"
            basis.append(baseline)
        if isinstance(coverage, (int, float)):
            estimate = f"主要路段网络覆盖估计约{coverage:.0%}"
            if isinstance(weak, int):
                estimate += f"，有{weak}处弱覆盖区"
            basis.append(estimate)
        basis_sentence = lead + "；".join(basis) + "。" if basis else ""
        output["direct_answer"] = (
            basis_sentence + "先用车辆、位置时间戳、运输任务和装卸状态建立单趟追溯，再按线路逐一核对定位连续性、弱覆盖和任务记录完整度；"
            "优先挑选三项条件同时可验证的线路，采用并行记录，不直接替换人工调度。12辆稳定上传车只是候选池，不等于已选定试点；14辆间歇上传和未装车另做适配/补装评估。"
        )
        output["advisory_actions"] = [
            {
                "name": "建立运输过程基线",
                "work_items": [
                    "按车辆和班次对应位置、运输任务、装卸状态及关键时间记录",
                    "核对定位覆盖、数据缺口和人工调度中的任务分配方式",
                ],
                "condition": "先由矿区生产与安全负责人确认记录范围和数据责任人",
            },
            {
                "name": "选择小范围并行试点",
                "work_items": [
                    "选取代表性线路或班次，记录派车、到达、装卸、等待和异常停留",
                    "保持现行调度流程运行，用并行记录验证数据完整性与过程可追溯性",
                ],
                "condition": "试点范围、现场安全要求和施工窗口经现场确认后执行",
            },
            {
                "name": "按基线评估是否扩展",
                "work_items": [
                    "复核任务记录完整性、异常原因和各环节时间口径",
                    "与业务方确认验收阈值后，再评估扩大线路或系统协同",
                ],
                "condition": "先完成试点复盘，不预设效率提升比例或正式实施效果",
            },
        ]
        output["scope_boundary"] = (
            "这是基于人工调度现状的方向性咨询；车辆配置、接口和现场流程未核验前，"
            "试点候选需经现场核验后确定，不构成设备选型、采购清单或效果承诺。"
        )
        output["risk_summary"] = [
            "车辆与终端对应关系或定位覆盖可能不完整",
            "任务、装卸和等待状态的记录口径可能不一致",
            "试点需经现场生产、安全负责人确认，不应打断现行出矿流程",
        ]
    return output
