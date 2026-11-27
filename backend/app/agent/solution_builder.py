"""Structured solution output for the sales demo.

Produces the required five-part answer:

    问题分析 / 原因 / 需要数据 / 解决路线 / 下一步行动

Capabilities are copied only from the gated reasoning chain, so an unsupported
recommendation can never appear here. Causes that are not evidence-grounded are
kept in the list but the caller renders them as hypotheses (grounded=False).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class AdvisoryPlan:
    problem_analysis: list[str] = field(default_factory=list)
    causes: list[str] = field(default_factory=list)
    required_data: list[str] = field(default_factory=list)
    solution_route: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    grounded: bool = False
    evidence_sources: list[str] = field(default_factory=list)
    # Phase 5B: ranked solution candidates (当前推荐 / 备选 / 暂不推荐).
    candidates: list[dict[str, Any]] = field(default_factory=list)
    recommended_solution: dict[str, Any] | None = None
    alternative_solutions: list[dict[str, Any]] = field(default_factory=list)
    deferred_solutions: list[dict[str, Any]] = field(default_factory=list)
    solution_tree: dict[str, Any] | None = None
    requested_answer_type: str | None = None
    direct_answer: dict[str, Any] = field(default_factory=dict)
    # Customer constraints are context for scope and feasibility; they are not
    # themselves a proposed solution route.
    constraints: list[str] = field(default_factory=list)
    recommended_direction: str | None = None
    solution_mapping_type: str = "CAPABILITY_MAPPING"
    advisory_plan_id: str | None = None
    problem_judgement: str = ""
    business_objective: str = ""
    approved_solution_direction: list[str] = field(default_factory=list)
    direct_answer_semantics: dict[str, Any] = field(default_factory=dict)
    phases: list[dict[str, Any]] = field(default_factory=list)
    implementation_strategy: list[dict[str, Any]] = field(default_factory=list)
    optional_data: list[str] = field(default_factory=list)
    constraints_effect: dict[str, Any] = field(default_factory=dict)
    risks: list[str] = field(default_factory=list)
    acceptance_dimensions: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    deferred_options: list[dict[str, Any]] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    next_action: str | None = None
    claim_refs: list[str] = field(default_factory=list)
    decision_ref: str | None = None
    active_solution_scope: str | None = None
    scope_advisory: dict[str, Any] = field(default_factory=dict)
    domain_advisory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_analysis": list(self.problem_analysis),
            "causes": list(self.causes),
            "required_data": list(self.required_data),
            "solution_route": list(self.solution_route),
            "next_actions": list(self.next_actions),
            "capabilities": list(self.capabilities),
            "grounded": self.grounded,
            "evidence_sources": list(self.evidence_sources),
            "candidates": self.candidates,
            "recommended_solution": self.recommended_solution,
            "alternative_solutions": self.alternative_solutions,
            "deferred_solutions": self.deferred_solutions,
            "solution_tree": self.solution_tree,
            "requested_answer_type": self.requested_answer_type,
            "direct_answer": self.direct_answer,
            "constraints": list(self.constraints),
            "recommended_direction": self.recommended_direction,
            "solution_mapping_type": self.solution_mapping_type,
            "advisory_plan_id": self.advisory_plan_id,
            "problem_judgement": self.problem_judgement,
            "business_objective": self.business_objective,
            "approved_solution_direction": list(self.approved_solution_direction),
            "direct_answer_semantics": self.direct_answer_semantics or self.direct_answer,
            "phases": list(self.phases),
            "implementation_strategy": list(self.implementation_strategy),
            "optional_data": list(self.optional_data),
            "constraints_effect": self.constraints_effect,
            "risks": list(self.risks),
            "acceptance_dimensions": list(self.acceptance_dimensions),
            "alternatives": list(self.alternatives),
            "deferred_options": list(self.deferred_options),
            "unknowns": list(self.unknowns),
            "next_action": self.next_action,
            "claim_refs": list(self.claim_refs),
            "decision_ref": self.decision_ref,
            "active_solution_scope": self.active_solution_scope,
            "scope_advisory": self.scope_advisory,
            "domain_advisory": self.domain_advisory,
        }


# Compatibility name retained for existing imports and API serialization.
SolutionPlan = AdvisoryPlan


def _dedupe(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


def build_solution(
    requirement: Any,
    cards: Sequence[Any],
    chain: Any,
    *,
    scenario: Any = None,
    next_question: str | None = None,
    evidence: Sequence[Any] = (),
    candidates: Sequence[Any] = (),
    solution_tree: dict[str, Any] | None = None,
) -> AdvisoryPlan:
    chain_dict = chain.to_dict() if hasattr(chain, "to_dict") else (chain or {})
    scenario_dict = scenario.to_dict() if hasattr(scenario, "to_dict") else (scenario or {})
    grounded = bool(chain_dict.get("grounded"))

    stage = getattr(requirement, "process_stage", None)
    equipment = getattr(requirement, "equipment", None)
    problem = getattr(requirement, "problem", None)
    goal = getattr(requirement, "goal", None)

    problem_bits = [part for part in (
        "现场问题：" + problem if problem else None,
        "生产环节：" + stage if stage else None,
        "设备：" + equipment if equipment else None,
        "客户目标：" + goal if goal else None,
    ) if part]
    if scenario_dict.get("name"):
        problem_bits.append("匹配行业场景：" + str(scenario_dict["name"]))

    causes = list(chain_dict.get("causes") or [])
    required_data = _dedupe(list(chain_dict.get("required_data") or []) + list(scenario_dict.get("required_data") or []))

    route: list[str] = []
    constraints = [str(x) for x in (getattr(requirement, "constraints", None) or [])]
    directions = list(chain_dict.get("solution_directions") or [])
    if directions:
        route.append(("当前推荐方向：" if any(getattr(item, "status", None) == "当前推荐" or (isinstance(item, dict) and item.get("status") == "当前推荐") for item in (candidates or [])) else "方向性咨询建议（待现场核验）：") + "；".join(directions))
    elif scenario_dict.get("solution_direction"):
        route.append("候选解决方向（待证据确认）：" + str(scenario_dict["solution_direction"]))
    route.append("在" + (equipment or stage or "关键工序") + "上做一次数据基线与现状标定，确认差距。")
    route.append("以小范围试点验证效果，再决定是否扩大范围与投资。")

    actions: list[str] = []
    missing = [str(x) for x in (getattr(requirement, "missing_fields", None) or [])]
    if missing:
        actions.append("补齐需求信息：" + "、".join(missing))
    provided = " ".join(str(v) for v in (getattr(requirement, "site_facts", None) or {}).values())
    absent = [item for item in required_data if item not in provided]
    if absent:
        actions.append("优先采集数据：" + "、".join(absent[:5]))
    if not grounded:
        actions.append("补充与现场问题直接匹配的可核验行业证据后，再评估具体能力与产品。")
    else:
        actions.append("根据已核验证据，准备" + (equipment or stage or "现场") + "的能力评估与试点方案。")
    if next_question:
        actions.append("回答本轮追问：" + next_question)

    sources = _dedupe(
        source.get("document") or source.get("chunk_id") or ""
        for card in cards
        if getattr(card, "evidence_matched", False)
        for source in (getattr(card, "source", None) or [])
    )
    if not sources and evidence:
        sources = _dedupe(str(getattr(item, "document", None) or getattr(item, "chunk_id", None)) for item in evidence)

    candidate_dicts = [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in (candidates or [])]
    recommended = next((item for item in candidate_dicts if item.get("status") == "当前推荐"), None)
    alternatives = [item for item in candidate_dicts if item.get("status") == "备选"]
    deferred = [item for item in candidate_dicts if item.get("status") == "暂不推荐"]
    if recommended:
        route.append("当前推荐方案：" + str(recommended.get("name")) + "（" + str(recommended.get("cycle")) + "）。")
    for item in alternatives[:2]:
        route.append("备选方案：" + str(item.get("name")) + "（" + str(item.get("cycle")) + "）。")

    return AdvisoryPlan(
        problem_analysis=problem_bits,
        causes=causes,
        required_data=required_data,
        solution_route=route,
        next_actions=actions,
        capabilities=list(chain_dict.get("capabilities") or []),
        grounded=grounded,
        evidence_sources=sources,
        candidates=candidate_dicts,
        recommended_solution=recommended,
        alternative_solutions=alternatives,
        deferred_solutions=deferred,
        solution_tree=solution_tree,
        constraints=constraints,
        recommended_direction=(str(recommended.get("name")) if recommended else ("；".join(directions) if directions else None)),
    )
