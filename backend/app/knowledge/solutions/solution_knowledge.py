"""Solution / product knowledge loader (Phase 5B, read-only).

能力 -> 解决方案 -> 实施路径 -> 收益指标 -> 风险约束；以及能力 -> 产品映射。
It never invents SKUs or effect numbers: every field comes from local YAML.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

SOLUTIONS_PATH = Path(__file__).with_name("cement_solutions.yaml")
PRODUCTS_PATH = Path(__file__).with_name("products.yaml")


@dataclass(frozen=True)
class SolutionCard:
    id: str
    name: str
    problem: str
    cycle: str
    feasibility: str
    budget_range: str
    customer_role: tuple[str, ...]
    keywords: tuple[str, ...]
    required_data: tuple[str, ...]
    implementation_steps: tuple[str, ...]
    benefit_metrics: tuple[str, ...]
    risk_constraints: tuple[str, ...]
    capabilities: tuple[str, ...]
    requires_dcs: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "problem": self.problem,
            "cycle": self.cycle,
            "feasibility": self.feasibility,
            "budget_range": self.budget_range,
            "customer_role": list(self.customer_role),
            "keywords": list(self.keywords),
            "required_data": list(self.required_data),
            "implementation_steps": list(self.implementation_steps),
            "benefit_metrics": list(self.benefit_metrics),
            "risk_constraints": list(self.risk_constraints),
            "capabilities": list(self.capabilities),
            "requires_dcs": self.requires_dcs,
        }


@dataclass(frozen=True)
class ProductCard:
    id: str
    name: str
    capability: str
    maps_to: tuple[str, ...]
    applies_to: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    boundary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "capability": self.capability,
            "maps_to": list(self.maps_to),
            "applies_to": list(self.applies_to),
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "boundary": self.boundary,
        }


def _tuple(value: Any) -> tuple[str, ...]:
    """Accept both comma-separated and space-separated compact YAML lists."""
    items: list[str] = []
    for raw in value or []:
        for part in str(raw).replace("，", ",").replace(",", " ").split():
            if part:
                items.append(part)
    return tuple(items)


@lru_cache(maxsize=2)
def load_solutions(path: str | None = None) -> tuple[SolutionCard, ...]:
    source = Path(path) if path else SOLUTIONS_PATH
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    rows: list[SolutionCard] = []
    for item in raw.get("solutions") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        rows.append(SolutionCard(
            id=str(item["id"]),
            name=str(item.get("name") or item["id"]),
            problem=str(item.get("problem") or ""),
            cycle=str(item.get("cycle") or "中期"),
            feasibility=str(item.get("feasibility") or "medium"),
            budget_range=str(item.get("budget_range") or ""),
            customer_role=_tuple(item.get("customer_role")),
            keywords=_tuple(item.get("keywords")),
            required_data=_tuple(item.get("required_data")),
            implementation_steps=_tuple(item.get("implementation_steps")),
            benefit_metrics=_tuple(item.get("benefit_metrics")),
            risk_constraints=_tuple(item.get("risk_constraints")),
            capabilities=_tuple(item.get("capabilities")),
            requires_dcs=bool(item.get("requires_dcs")),
        ))
    return tuple(rows)


@lru_cache(maxsize=2)
def load_products(path: str | None = None) -> tuple[ProductCard, ...]:
    source = Path(path) if path else PRODUCTS_PATH
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    rows: list[ProductCard] = []
    for item in raw.get("products") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        rows.append(ProductCard(
            id=str(item["id"]),
            name=str(item.get("name") or item["id"]),
            capability=str(item.get("capability") or ""),
            maps_to=_tuple(item.get("maps_to")),
            applies_to=_tuple(item.get("applies_to")),
            inputs=_tuple(item.get("inputs")),
            outputs=_tuple(item.get("outputs")),
            boundary=str(item.get("boundary") or ""),
        ))
    return tuple(rows)


def solutions_for_problem(problem: str | None) -> list[SolutionCard]:
    if not problem:
        return []
    return [card for card in load_solutions() if card.problem == problem]


def products_for_solution(solution_id: str) -> list[ProductCard]:
    return [card for card in load_products() if solution_id in card.maps_to]
