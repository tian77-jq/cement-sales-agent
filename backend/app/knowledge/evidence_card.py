"""Industry Evidence Card: a grounded, auditable view of one retrieval result.

The card is only assembled from (a) explicit customer requirement fields and
(b) passages that already passed application-level filtering. Causes and
solution directions come from the domain ontology; the *source* field always
names retrieved passages. When no retrieved passage supports a rule the card is
marked evidence_matched=False and the reasoning layer refuses to recommend from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from app.knowledge.ontology import CementOntology, KnowledgeRule, load_ontology

CEMENT_ANCHORS = ("水泥", "回转窑", "熟料", "生料", "烧成", "粉磨", "矿山", "篦冷机", "预热器")

NEGATIVE_MARKERS: dict[str, tuple[str, ...]] = {
    "无DCS": (
        "没有DCS", "没有 DCS", "无DCS", "无 DCS", "未部署DCS", "未上DCS", "没有dcs",
        "没有完整的DCS", "没有完整的 DCS", "没有完整DCS", "DCS不完整", "DCS 不完整",
        "DCS覆盖不全", "DCS 覆盖不全", "DCS测点不全", "缺少DCS", "缺少 DCS", "缺DCS",
    ),
    # "有DCS" is deliberately absent: it is a substring of "没有DCS".
    "已有DCS": ("已有DCS", "已有 DCS", "DCS系统", "DCS 系统", "已建DCS"),
    "不能联网": ("不能联网", "不允许外网", "不允许联网", "仅内网", "只能内网", "断网", "不能上云", "私有化", "厂内"),
    "不能停产": ("不能停产", "不停产", "不可停产"),
    "预算受限": ("预算", "万元", "成本有限", "资金有限"),
    "数据不足": ("没有监测数据", "没有数据", "无数据", "只有纸质", "纸质台账", "人工台账", "没有传感器"),
    "分阶段实施": ("分阶段", "分期", "一期", "先做一期", "逐步"),
}


def _blob(requirement: Any) -> str:
    parts = [
        getattr(requirement, "current_system", None),
        getattr(requirement, "available_data", None),
        " ".join(getattr(requirement, "constraints", None) or []),
        " ".join((getattr(requirement, "site_facts", None) or {}).values()),
    ]
    return " ".join(str(p) for p in parts if p)


def detect_constraints(requirement: Any) -> list[str]:
    text = _blob(requirement)
    found: list[str] = []
    for label, markers in NEGATIVE_MARKERS.items():
        if any(marker in text for marker in markers):
            found.append(label)
    # A customer who names DCS without any negative phrasing has an existing system.
    if "已有DCS" not in found and "无DCS" not in found and "DCS" in text.upper():
        found.append("已有DCS")
    return found


@dataclass
class IndustryEvidenceCard:
    problem: str | None
    production_stage: str | None
    equipment: str | None
    cause: str | None
    solution_direction: str | None
    required_data: list[str] = field(default_factory=list)
    constraint: list[str] = field(default_factory=list)
    source: list[dict[str, Any]] = field(default_factory=list)
    problem_canonical: str | None = None
    indicators: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    rule_id: str | None = None
    evidence_matched: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "production_stage": self.production_stage,
            "equipment": self.equipment,
            "cause": self.cause,
            "solution_direction": self.solution_direction,
            "required_data": list(self.required_data),
            "constraint": list(self.constraint),
            "source": [dict(item) for item in self.source],
            "problem_canonical": self.problem_canonical,
            "indicators": list(self.indicators),
            "capabilities": list(self.capabilities),
            "rule_id": self.rule_id,
            "evidence_matched": self.evidence_matched,
        }


def _excerpt(content: str, keywords: Sequence[str], window: int = 160) -> str:
    positions = [content.find(k) for k in keywords if k in content]
    start = max(0, min(positions) - 30) if positions else 0
    return content[start:start + window]


def _match_rule_evidence(rule: KnowledgeRule, evidence: Sequence[Any]) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for item in evidence:
        content = str(getattr(item, "content", "") or "")
        if not any(anchor in content for anchor in CEMENT_ANCHORS):
            continue
        if not any(keyword in content for keyword in rule.keywords):
            continue
        matched.append(
            {
                "document": getattr(item, "document", None),
                "chunk_id": getattr(item, "chunk_id", None),
                "excerpt": _excerpt(content, rule.keywords),
            }
        )
    return matched


def build_evidence_cards(
    requirement: Any,
    evidence: Sequence[Any],
    focus: str | None = None,
    *,
    ontology: CementOntology | None = None,
    max_cards: int = 3,
) -> list[IndustryEvidenceCard]:
    o = ontology or load_ontology()
    stage = o.stage_of_label(getattr(requirement, "process_stage", None))
    equipment = o.equipment_of_label(getattr(requirement, "equipment", None))
    problem = getattr(requirement, "problem", None)
    capabilities = o.match_capabilities(
        " ".join(str(x) for x in (getattr(requirement, "goal", None), focus, problem) if x)
    )
    constraints = detect_constraints(requirement)
    indicators = o.match_indicators(
        " ".join(str(x) for x in (getattr(requirement, "conversation_summary", None), getattr(requirement, "available_data", None), problem) if x)
    )
    rules = o.rules_for(
        problem_internal=problem,
        stage_canonical=stage,
        equipment_canonical=equipment,
        capabilities=capabilities,
        constraints=constraints,
    )
    cards: list[IndustryEvidenceCard] = []
    seen_directions: set[str] = set()
    for rule in rules:
        if len(cards) >= max(1, max_cards):
            break
        if rule.solution_direction and rule.solution_direction in seen_directions:
            continue
        seen_directions.add(rule.solution_direction)
        matched = _match_rule_evidence(rule, evidence)
        cards.append(
            IndustryEvidenceCard(
                problem=problem,
                production_stage=stage,
                equipment=equipment,
                cause=rule.cause,
                solution_direction=rule.solution_direction,
                required_data=list(rule.required_data),
                constraint=list(constraints),
                source=matched,
                problem_canonical=o.problem_canonical(problem),
                indicators=list(indicators),
                capabilities=list(rule.capabilities),
                rule_id=rule.id,
                evidence_matched=bool(matched),
            )
        )
    return cards
