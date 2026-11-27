"""Sales Reasoning Layer: problem -> cause -> required data -> direction -> capability.

This layer sits *after* retrieval and the Evidence Gate and *before* any
capability is named. It forbids the old shortcut of jumping straight from a
customer problem to a product/capability pitch: a capability may only be named
when a retrieved passage supports the ontology rule that produced it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from app.knowledge.evidence_card import IndustryEvidenceCard, _blob
from app.knowledge.ontology import CementOntology, load_ontology

STEP_LABELS = ("问题", "原因分析", "需要数据", "解决方向", "推荐能力")
NO_CAPABILITY = "证据不足，暂不推荐具体能力"


@dataclass
class ReasoningStep:
    step: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"step": self.step, "content": self.content}


@dataclass
class ReasoningChain:
    problem: str | None
    problem_canonical: str | None
    causes: list[str] = field(default_factory=list)
    required_data: list[str] = field(default_factory=list)
    solution_directions: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    steps: list[ReasoningStep] = field(default_factory=list)
    grounded: bool = False
    scenario: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "problem_canonical": self.problem_canonical,
            "causes": list(self.causes),
            "required_data": list(self.required_data),
            "solution_directions": list(self.solution_directions),
            "capabilities": list(self.capabilities),
            "missing_information": list(self.missing_information),
            "steps": [step.to_dict() for step in self.steps],
            "grounded": self.grounded,
            "scenario": self.scenario,
        }


class SalesReasoningLayer:
    def __init__(self, ontology: CementOntology | None = None) -> None:
        self.ontology = ontology or load_ontology()

    def reason(
        self,
        requirement: Any,
        cards: Sequence[IndustryEvidenceCard],
        evidence: Sequence[Any],
        *,
        baseline_directions: Sequence[str] = (),
        scenario: Any = None,
    ) -> ReasoningChain:
        problem = getattr(requirement, "problem", None)
        canonical = self.ontology.problem_canonical(problem)
        grounded_cards = [card for card in cards if card.evidence_matched]
        reference_cards = grounded_cards or list(cards)
        scenario_dict = scenario.to_dict() if hasattr(scenario, "to_dict") else (dict(scenario) if scenario else None)

        causes = list(dict.fromkeys(card.cause for card in grounded_cards if card.cause))[:2]
        directions = list(dict.fromkeys(card.solution_direction for card in grounded_cards if card.solution_direction))[:2]
        required_data = list(
            dict.fromkeys(item for card in reference_cards for item in card.required_data)
        )
        # Local scenario knowledge enriches the data checklist and supplies a clearly
        # labelled hypothesis/suggested path when evidence did not ground one. It never
        # contributes capability names: those stay gated on grounded Evidence Cards.
        if scenario_dict:
            if not causes and (scenario_dict.get("cause") or scenario_dict.get("problem_analysis")):
                causes = [str(scenario_dict.get("cause") or scenario_dict["problem_analysis"])]
            if not directions and scenario_dict.get("solution_direction"):
                directions = [str(scenario_dict["solution_direction"])]
            required_data.extend(str(item) for item in scenario_dict.get("required_data") or [])
        required_data = list(dict.fromkeys(required_data))[:6]

        capabilities: list[str] = []
        for label in baseline_directions:
            if label and label not in capabilities:
                capabilities.append(label)
        for card in grounded_cards:
            for label in self._capability_labels_for(card):
                if label not in capabilities:
                    capabilities.append(label)
        capabilities = capabilities[:3]

        missing = self._missing_information(requirement, required_data, bool(grounded_cards))
        grounded = bool(capabilities)

        steps = [
            ReasoningStep(STEP_LABELS[0], self._problem_text(problem, canonical, reference_cards)),
            ReasoningStep(STEP_LABELS[1], "；".join(causes) if causes else "尚未取得可核验的原因证据，不推断具体机理"),
            ReasoningStep(STEP_LABELS[2], "、".join(required_data) if required_data else "需先确认现场可提供的工艺与设备数据"),
            ReasoningStep(STEP_LABELS[3], "；".join(directions) if directions else "证据不足，暂不确定解决方向"),
            ReasoningStep(STEP_LABELS[4], "、".join(capabilities) if capabilities else NO_CAPABILITY),
        ]
        return ReasoningChain(
            problem=problem,
            problem_canonical=canonical,
            causes=causes,
            required_data=required_data,
            solution_directions=directions,
            capabilities=capabilities,
            missing_information=missing,
            steps=steps,
            grounded=grounded,
            scenario=scenario_dict,
        )

    def _capability_labels_for(self, card: IndustryEvidenceCard) -> list[str]:
        labels: list[str] = []
        rule = next((r for r in self.ontology.rules if r.id == card.rule_id), None)
        if rule is not None:
            labels.extend(rule.capability_labels)
        return labels

    @staticmethod
    def _problem_text(problem: str | None, canonical: str | None, cards: Sequence[IndustryEvidenceCard]) -> str:
        if not problem:
            return "未识别的业务问题"
        indicators = list(dict.fromkeys(item for card in cards for item in card.indicators))
        detail = ("（关注指标：" + "、".join(indicators) + "）") if indicators else ""
        canonical_part = f"（{canonical}）" if canonical and canonical != problem else ""
        return f"{problem}{canonical_part}{detail}"

    @staticmethod
    def _missing_information(requirement: Any, required_data: Sequence[str], grounded: bool) -> list[str]:
        missing: list[str] = []
        for label in getattr(requirement, "missing_fields", None) or []:
            missing.append(f"需求字段：{label}")
        provided = _blob(requirement) + " " + " ".join(str(v) for v in (getattr(requirement, "site_facts", None) or {}).values())
        absent = [item for item in required_data if item not in provided]
        if absent:
            missing.append("现场数据：" + "、".join(absent[:5]))
        if not grounded:
            missing.append("缺少与当前问题直接匹配的可核验行业证据")
        return list(dict.fromkeys(missing))[:8]
