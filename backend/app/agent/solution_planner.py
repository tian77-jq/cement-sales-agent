"""Solution Planner + Solution Tree (Phase 5B).

Ranking:

    score = 0.30 * evidence_coverage
          + 0.20 * ontology_confidence
          + 0.15 * customer_fit
          + 0.15 * budget_fit
          + 0.20 * implementation_feasibility

Safety boundary: a solution can only be marked 当前推荐 when the reasoning chain
is evidence-grounded. Ontology, customer fit or budget alone can never produce a
recommendation, so the Decision Policy boundary is preserved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from app.agent.solution_feasibility import assess
from app.knowledge.evidence_card import detect_constraints
from app.knowledge.solutions.solution_knowledge import (
    SolutionCard,
    load_solutions,
)

FEASIBILITY_SCORE = {"high": 1.0, "medium": 0.6, "low": 0.3}
SHORT_CYCLES = ("短周期验证", "短周期", "短期")
BUDGET_TIER = {"低": 1, "中": 2, "高": 3}

STATUS_RECOMMEND = "当前推荐"
STATUS_ALTERNATIVE = "备选"
STATUS_DEFERRED = "暂不推荐"

WEIGHTS = {
    "evidence_coverage": 0.30,
    "ontology_confidence": 0.20,
    "customer_fit": 0.15,
    "budget_fit": 0.15,
    "implementation_feasibility": 0.20,
}


@dataclass
class SolutionCandidate:
    id: str
    name: str
    cycle: str
    feasibility: str
    budget_range: str
    score: float
    status: str
    components: dict[str, float] = field(default_factory=dict)
    matched_causes: list[str] = field(default_factory=list)
    required_data: list[str] = field(default_factory=list)
    implementation_steps: list[str] = field(default_factory=list)
    benefit_metrics: list[str] = field(default_factory=list)
    risk_constraints: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    customer_role: list[str] = field(default_factory=list)
    product: dict[str, Any] | None = None
    feasibility_detail: dict[str, Any] | None = None
    requires_dcs: bool = False
    mapping_type: str = "CAPABILITY_MAPPING"
    product_verified: bool = False
    capability_mapping: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "cycle": self.cycle,
            "feasibility": self.feasibility,
            "budget_range": self.budget_range,
            "score": round(self.score, 4),
            "status": self.status,
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "matched_causes": list(self.matched_causes),
            "required_data": list(self.required_data),
            "implementation_steps": list(self.implementation_steps),
            "benefit_metrics": list(self.benefit_metrics),
            "risk_constraints": list(self.risk_constraints),
            "capabilities": list(self.capabilities),
            "customer_role": list(self.customer_role),
            "product": self.product,
            "feasibility_detail": self.feasibility_detail,
            "requires_dcs": self.requires_dcs,
            "mapping_type": self.mapping_type,
            "product_verified": self.product_verified,
            "capability_mapping": list(self.capability_mapping),
        }


def _free_text(*values: Any) -> str:
    return " ".join(str(v) for v in values if v)


def _budget_tier(text: str) -> int | None:
    """Customer budget wording -> 1 (low) / 2 (mid) / 3 (high)."""
    if not text:
        return None
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(万元|万|亿元)", text)
    if match:
        amount = float(match.group(1))
        if match.group(2) == "亿元":
            amount *= 10000
        if amount <= 10:
            return 1
        if amount <= 50:
            return 2
        return 3
    if any(marker in text for marker in ("预算有限", "预算较少", "资金有限", "预算低")):
        return 1
    if any(marker in text for marker in ("预算充足", "资金充足")):
        return 3
    return None


class SolutionPlanner:
    def __init__(self, cards: Sequence[SolutionCard] | None = None) -> None:
        self.cards: tuple[SolutionCard, ...] = tuple(cards) if cards is not None else load_solutions()

    # --------------------------------------------------------------- planning
    def plan(
        self,
        *,
        ontology: Any = None,
        evidence: Sequence[Any] = (),
        requirement: Any = None,
        grounded: bool = False,
        role: str = "未识别",
        qualification: dict[str, Any] | None = None,
        limit: int = 4,
    ) -> list[SolutionCandidate]:
        onto = ontology.to_dict() if hasattr(ontology, "to_dict") else (ontology or {})
        problem = onto.get("problem") or self._internal_to_ontology(getattr(requirement, "problem", None))
        problem_to_solution_family = {
            "能耗升高": "能耗升高",
            "设备停机": "设备停机",
            "质量波动": "质量波动",
            "产量不足": "产能或生产效率问题",
            "自动化不足": "生产自动化不足",
            "运输调度问题": "生产自动化不足",
        }
        solution_problem = problem_to_solution_family.get(str(problem or ""), problem)
        capabilities = set(onto.get("capabilities") or [])
        causes = list(onto.get("possible_causes") or [])
        ontology_confidence = float(onto.get("ontology_confidence") or 0.0)
        evidence_text = _free_text(*[getattr(item, "content", "") for item in evidence])
        constraints = " ".join(str(x) for x in (getattr(requirement, "constraints", None) or []))
        provided = _free_text(getattr(requirement, "available_data", None), getattr(requirement, "current_system", None), constraints)
        customer_budget = _budget_tier(provided)
        # P0 fix: a site without DCS must not receive a "当前推荐" for a solution that
        # depends on existing DCS data; it is downgraded to 备选.
        no_dcs = requirement is not None and "无DCS" in detect_constraints(requirement)

        ranked: list[SolutionCandidate] = []
        for card in self.cards:
            # When the current turn has a recognized problem, keep candidates in
            # that problem family. Shared capability labels (for example 工艺优化)
            # are too broad to make an energy solution applicable to a quality
            # case. Capability-based discovery is only a fallback before a
            # concrete problem has been identified.
            if problem:
                if card.problem != solution_problem:
                    continue
            elif capabilities and not (capabilities & set(card.capabilities)):
                continue
            evidence_coverage = self._evidence_coverage(card, evidence_text)
            feasibility = FEASIBILITY_SCORE.get(card.feasibility, 0.5)
            customer_fit = self._customer_fit(card, constraints, provided, role)
            budget_fit = self._budget_fit(card, customer_budget)
            score = (
                WEIGHTS["evidence_coverage"] * evidence_coverage
                + WEIGHTS["ontology_confidence"] * ontology_confidence
                + WEIGHTS["customer_fit"] * customer_fit
                + WEIGHTS["budget_fit"] * budget_fit
                + WEIGHTS["implementation_feasibility"] * feasibility
            )
            candidate = SolutionCandidate(
                id=card.id,
                name=card.name,
                cycle=card.cycle,
                feasibility=card.feasibility,
                budget_range=card.budget_range,
                score=score,
                status=self._status(score, grounded),
                components={
                    "evidence_coverage": evidence_coverage,
                    "ontology_confidence": ontology_confidence,
                    "customer_fit": customer_fit,
                    "budget_fit": budget_fit,
                    "implementation_feasibility": feasibility,
                },
                matched_causes=[cause for cause in causes if self._cause_related(card, cause)][:3],
                required_data=list(card.required_data),
                implementation_steps=list(card.implementation_steps),
                benefit_metrics=list(card.benefit_metrics),
                risk_constraints=list(card.risk_constraints),
                capabilities=list(card.capabilities),
                customer_role=list(card.customer_role),
                # The project-local YAML is a capability mapping catalogue; it
                # contains no reviewed enterprise product provenance. Do not
                # expose its labels as verified commercial products.
                product=None,
                capability_mapping=list(card.capabilities),
                requires_dcs=card.requires_dcs,
            )
            if no_dcs and card.requires_dcs and candidate.status == STATUS_RECOMMEND:
                candidate.status = STATUS_ALTERNATIVE
            # Phase 5C feasibility layer: explicit budget/cycle/risk/customer view.
            candidate.feasibility_detail = assess(candidate=candidate, requirement=requirement, qualification=qualification)
            ranked.append(candidate)
        ranked.sort(key=lambda item: item.score, reverse=True)
        return self._apply_statuses(ranked[: max(1, limit)], grounded)

    def plan_tree(self, problem: str | None, candidates: Sequence[Any], *, goal: str | None = None) -> dict[str, Any]:
        """Solution search tree: goal -> branches -> data -> feasibility (no hidden CoT)."""
        items = [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in (candidates or [])]
        branches = [
            {
                "solution": item.get("name"),
                "status": item.get("status"),
                "score": item.get("score"),
                "cycle": item.get("cycle"),
                "budget_range": item.get("budget_range"),
                "feasibility": item.get("feasibility"),
                "risk_level": (item.get("feasibility_detail") or {}).get("risk_level"),
                "needs_data": item.get("required_data") or [],
                "risk": item.get("risk_constraints") or [],
            }
            for item in items
        ]
        return {
            "root": goal or problem or "客户目标",
            "problem": problem,
            "branches": branches,
            "recommended": next((b["solution"] for b in branches if b["status"] == STATUS_RECOMMEND), None),
            "alternatives": [b["solution"] for b in branches if b["status"] == STATUS_ALTERNATIVE],
            "deferred": [b["solution"] for b in branches if b["status"] == STATUS_DEFERRED],
        }

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _internal_to_ontology(problem: str | None) -> str | None:
        from app.knowledge.ontology.ontology_reasoning import INTERNAL_TO_ONTOLOGY

        return INTERNAL_TO_ONTOLOGY.get(str(problem or ""), problem)

    @staticmethod
    def _evidence_coverage(card: SolutionCard, evidence_text: str) -> float:
        if not evidence_text:
            return 0.0
        terms = list(card.keywords) + list(card.required_data)
        hits = sum(1 for term in terms if term and term in evidence_text)
        return min(1.0, hits / max(1, len(card.keywords)))

    @staticmethod
    def _customer_fit(card: SolutionCard, constraints: str, provided: str, role: str = "未识别") -> float:
        fit = 0.4
        if card.cycle in SHORT_CYCLES:
            fit += 0.2
        if any(marker in constraints for marker in ("不能停产", "不停产")) and card.cycle in SHORT_CYCLES:
            fit += 0.2
        if any(marker in provided for marker in ("DCS", "数据", "监测", "台账")):
            fit += 0.15
        if role and role in card.customer_role:
            fit += 0.15
        if any(marker in provided for marker in ("没有数据", "无数据", "只有纸质")) and card.cycle == "长期":
            fit -= 0.2
        return max(0.0, min(1.0, fit))

    @staticmethod
    def _budget_fit(card: SolutionCard, customer_budget: int | None) -> float:
        if customer_budget is None:
            return 0.5  # budget unknown: neutral, never a reason to push a big-ticket item
        card_tier = BUDGET_TIER.get(card.budget_range[:1], 2)
        gap = abs(customer_budget - card_tier)
        if gap == 0:
            return 1.0
        if gap == 1:
            return 0.6
        return 0.2

    @staticmethod
    def _cause_related(card: SolutionCard, cause: str) -> bool:
        return any(term and term in cause for term in card.keywords)

    @staticmethod
    def _status(score: float, grounded: bool) -> str:
        if not grounded:
            return STATUS_DEFERRED if score < 0.35 else STATUS_ALTERNATIVE
        if score >= 0.60:
            return STATUS_RECOMMEND
        if score >= 0.40:
            return STATUS_ALTERNATIVE
        return STATUS_DEFERRED

    @staticmethod
    def _apply_statuses(candidates: list[SolutionCandidate], grounded: bool) -> list[SolutionCandidate]:
        if not grounded:
            for candidate in candidates:
                if candidate.status == STATUS_RECOMMEND:
                    candidate.status = STATUS_ALTERNATIVE
            return candidates
        recommended = [candidate for candidate in candidates if candidate.status == STATUS_RECOMMEND]
        for extra in recommended[1:]:
            extra.status = STATUS_ALTERNATIVE
        return candidates
