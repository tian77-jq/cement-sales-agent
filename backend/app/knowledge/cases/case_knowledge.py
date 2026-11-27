"""Industry case knowledge layer (Phase 5C OS).

Case fields: case_id / industry / factory_type / production_stage / equipment /
problem / symptom / root_cause / required_data / analysis_process / solution /
implementation_steps / risk_constraints / customer_type / budget_level /
validation_status.

Backward-compatible aliases are kept (id / cause / implementation / risk) because
the UI and tests already consume them. This layer is read-only, contains no
fabricated benefit numbers and does not claim real enterprises.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

CASES_PATH = Path(__file__).with_name("cement_cases.yaml")


@dataclass(frozen=True)
class IndustryCase:
    id: str
    name: str
    problem: str
    equipment: str
    production_stage: str
    cause: str
    data_required: tuple[str, ...]
    solution: str
    implementation: str
    risk: str
    customer_type: tuple[str, ...]
    keywords: tuple[str, ...]
    industry: str = ""
    factory_type: str = ""
    symptom: str = ""
    analysis_process: str = ""
    budget_level: str = ""
    customer_role: tuple[str, ...] = ()
    validation_status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.id,
            "id": self.id,
            "name": self.name,
            "industry": self.industry,
            "factory_type": self.factory_type,
            "problem": self.problem,
            "equipment": self.equipment,
            "production_stage": self.production_stage,
            "symptom": self.symptom,
            "cause": self.cause,
            "root_cause": [part for part in self.cause.split(" ") if part],
            "data_required": list(self.data_required),
            "analysis_process": self.analysis_process,
            "solution": self.solution,
            "implementation": self.implementation,
            "implementation_steps": [part for part in self.implementation.split(" ") if part],
            "risk": self.risk,
            "risk_constraints": self.risk,
            "customer_type": list(self.customer_type),
            "budget_level": self.budget_level,
            "customer_role": list(self.customer_role),
            "validation_status": self.validation_status,
            "keywords": list(self.keywords),
        }


def _tuple(value: Any) -> tuple[str, ...]:
    items: list[str] = []
    for raw in value or []:
        for part in str(raw).replace("，", ",").replace(",", " ").split():
            if part:
                items.append(part)
    return tuple(items)


def _join(value: Any) -> str:
    return " ".join(_tuple(value))


@lru_cache(maxsize=2)
def load_cases(path: str | None = None) -> tuple[IndustryCase, ...]:
    source = Path(path) if path else CASES_PATH
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    rows: list[IndustryCase] = []
    for item in raw.get("cases") or []:
        if not isinstance(item, dict) or not item.get("case_id"):
            continue
        rows.append(IndustryCase(
            id=str(item["case_id"]),
            name=str(item.get("name") or item["case_id"]),
            problem=str(item.get("problem") or ""),
            equipment=str(item.get("equipment") or ""),
            production_stage=str(item.get("production_stage") or ""),
            cause=_join(item.get("root_cause") or item.get("cause")),
            data_required=_tuple(item.get("required_data")),
            solution=str(item.get("solution") or ""),
            implementation=_join(item.get("implementation_steps") or item.get("implementation")),
            risk=str(item.get("risk_constraints") or item.get("risk") or ""),
            # Phase 6 renamed the client-type field to factory_type + customer_role;
            # keep customer_type populated for backward compatibility.
            customer_type=_tuple(item.get("customer_type")) or _tuple(item.get("factory_type")),
            keywords=_tuple(item.get("keywords")),
            industry=str(item.get("industry") or ""),
            factory_type=str(item.get("factory_type") or ""),
            symptom=str(item.get("symptom") or ""),
            analysis_process=str(item.get("analysis_process") or ""),
            budget_level=str(item.get("budget_level") or ""),
            customer_role=_tuple(item.get("customer_role")),
            validation_status=str(item.get("validation_status") or ""),
        ))
    return tuple(rows)


def match_cases(
    *,
    problem: str | None = None,
    equipment: str | None = None,
    text: str = "",
    customer_type: str | None = None,
    factory_type: str | None = None,
    customer_role: str | None = None,
    limit: int = 3,
    cases: Iterable[IndustryCase] | None = None,
) -> list[IndustryCase]:
    haystack = " ".join(str(x) for x in (text, problem, equipment) if x)
    rows = list(cases if cases is not None else load_cases())
    scored: list[tuple[int, int, IndustryCase]] = []
    for index, case in enumerate(rows):
        score = 0
        if problem and case.problem == problem:
            score += 3
        if equipment and case.equipment and case.equipment in str(equipment):
            score += 2
        if customer_type and customer_type in case.customer_type:
            score += 1
        if factory_type and factory_type in case.factory_type:
            score += 1
        if customer_role and customer_role in case.customer_role:
            score += 1
        score += sum(1 for keyword in case.keywords if keyword and keyword in haystack)
        if score <= 0:
            continue
        scored.append((score, -index, case))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [case for _, _, case in scored[: max(0, limit)]]
