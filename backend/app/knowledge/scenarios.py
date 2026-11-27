"""Cement industry scenario enhancement (local, read-only).

Twenty curated pre-sales scenarios (kiln energy, equipment downtime, quality,
digital mining, DCS, MES, predictive maintenance and more). Each scenario states
problem / cause / required data / solution direction / capabilities. This is
local scenario knowledge for Cement-SalesAgent only: it does not modify
AI-Knowledge-Base2 and never writes back to any knowledge base.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

SCENARIOS_PATH = Path(__file__).with_name("cement_scenarios.json")


@dataclass(frozen=True)
class CementScenario:
    id: str
    name: str
    production_stage: str
    equipment: tuple[str, ...]
    keywords: tuple[str, ...]
    problem_analysis: str
    required_data: tuple[str, ...]
    solution_direction: str
    indicators: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    category: str = ""
    problem: str = ""
    cause: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "production_stage": self.production_stage,
            "equipment": list(self.equipment),
            "keywords": list(self.keywords),
            "problem": self.problem,
            "cause": self.cause,
            "problem_analysis": self.problem_analysis,
            "required_data": list(self.required_data),
            "solution_direction": self.solution_direction,
            "indicators": list(self.indicators),
            "capabilities": list(self.capabilities),
        }


@lru_cache(maxsize=2)
def load_scenarios(path: str | None = None) -> tuple[CementScenario, ...]:
    source = Path(path) if path else SCENARIOS_PATH
    raw = json.loads(source.read_text(encoding="utf-8"))
    rows: list[CementScenario] = []
    for item in raw.get("scenarios") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        problem = str(item.get("problem") or "")
        cause = str(item.get("cause") or "")
        analysis = str(item.get("problem_analysis") or "").strip()
        if not analysis:
            analysis = "。".join(part for part in (problem, cause) if part)
        rows.append(
            CementScenario(
                id=str(item["id"]),
                name=str(item.get("name") or item["id"]),
                production_stage=str(item.get("production_stage") or ""),
                equipment=tuple(str(x) for x in (item.get("equipment") or [])),
                keywords=tuple(str(x) for x in (item.get("keywords") or [])),
                problem_analysis=analysis,
                required_data=tuple(str(x) for x in (item.get("required_data") or [])),
                solution_direction=str(item.get("solution_direction") or ""),
                indicators=tuple(str(x) for x in (item.get("indicators") or [])),
                capabilities=tuple(str(x) for x in (item.get("capabilities") or [])),
                category=str(item.get("category") or ""),
                problem=problem,
                cause=cause,
            )
        )
    return tuple(rows)


def _score(scenario: CementScenario, text: str) -> int:
    # Data quality is a cross-cutting property of records, not a cement product
    # quality symptom. Avoid pulling the product-quality scenario into a mining
    # data-governance question unless the customer names a product metric.
    if scenario.category == "质量" and any(marker in text for marker in ("数据质量", "质量核查", "质量校验")):
        product_quality_markers = (
            "水泥质量", "产品质量", "熟料质量", "熟料强度", "水泥强度", "强度波动",
            "游离钙", "合格率", "质量波动", "质量不稳定", "指标波动", "比表面积", "细度",
        )
        if not any(marker in text for marker in product_quality_markers):
            return 0
    return sum(1 for keyword in scenario.keywords if keyword and keyword in text)


def match_scenarios(
    text: str,
    *,
    requirement: Any = None,
    limit: int = 1,
    scenarios: Iterable[CementScenario] | None = None,
) -> list[CementScenario]:
    """Rank local scenarios by explicit keyword evidence in a message/requirement."""
    message = str(text or "")
    requirement_text = ""
    if requirement is not None:
        parts = [
            getattr(requirement, "process_stage", None),
            getattr(requirement, "equipment", None),
            getattr(requirement, "problem", None),
            getattr(requirement, "goal", None),
            getattr(requirement, "conversation_summary", None),
        ]
        requirement_text = " ".join(str(part) for part in parts if part)
    rows = list(scenarios if scenarios is not None else load_scenarios())
    # The customer's current wording outranks the accumulated requirement, otherwise a
    # "预测性维护" question is dragged back to the earlier "停机" problem keyword.
    ranked = [
        (3 * _score(scenario, message) + _score(scenario, requirement_text), -index, scenario)
        for index, scenario in enumerate(rows)
    ]
    ranked = [item for item in ranked if item[0] > 0]
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [scenario for _, _, scenario in ranked[: max(0, limit)]]
