"""Long-term customer relationship memory (Phase 5C OS, module 5).

Stores business-level relationship facts only — industry, factory scale,
equipment, historical problems, discussed solutions, feedback, focus areas and
buying stage. No personal data is stored; the customer key is hashed into the
file name.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STORE_DIR = Path(__file__).resolve().parents[2] / "runtime" / "customer_memory"
ALLOWED_KEYS = (
    "industry", "factory_scale", "equipment", "history_problems",
    "discussed_solutions", "customer_feedback", "focus_areas", "buying_stage",
)


@dataclass
class RelationshipMemory:
    customer_key: str
    industry: str | None = None
    factory_scale: str | None = None
    equipment: list[str] = field(default_factory=list)
    history_problems: list[str] = field(default_factory=list)
    discussed_solutions: list[str] = field(default_factory=list)
    customer_feedback: list[str] = field(default_factory=list)
    focus_areas: list[str] = field(default_factory=list)
    buying_stage: str | None = None
    turns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_key": self.customer_key,
            "industry": self.industry,
            "factory_scale": self.factory_scale,
            "equipment": list(self.equipment),
            "history_problems": list(self.history_problems),
            "discussed_solutions": list(self.discussed_solutions),
            "customer_feedback": list(self.customer_feedback),
            "focus_areas": list(self.focus_areas),
            "buying_stage": self.buying_stage,
            "turns": self.turns,
        }


def _merge(target: list[str], values: Any, limit: int = 8) -> None:
    for value in values or []:
        if value and str(value) not in target:
            target.append(str(value))
    del target[:-limit]


class CustomerRelationshipStore:
    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or STORE_DIR

    def _path(self, customer_key: str) -> Path:
        digest = hashlib.sha256(str(customer_key).encode("utf-8")).hexdigest()[:24]
        return self.store_dir / f"{digest}.json"

    def load(self, customer_key: str) -> RelationshipMemory:
        path = self._path(customer_key)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            return RelationshipMemory(
                customer_key=customer_key,
                industry=data.get("industry"),
                factory_scale=data.get("factory_scale"),
                equipment=list(data.get("equipment") or []),
                history_problems=list(data.get("history_problems") or []),
                discussed_solutions=list(data.get("discussed_solutions") or []),
                customer_feedback=list(data.get("customer_feedback") or []),
                focus_areas=list(data.get("focus_areas") or []),
                buying_stage=data.get("buying_stage"),
                turns=int(data.get("turns") or 0),
            )
        return RelationshipMemory(customer_key=customer_key)

    def save(self, memory: RelationshipMemory) -> Path:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(memory.customer_key)
        path.write_text(json.dumps(memory.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def update_from_turn(
        self,
        customer_key: str,
        *,
        industry: str | None = None,
        factory_scale: str | None = None,
        equipment: Any = (),
        problem: str | None = None,
        solutions: Any = (),
        feedback: str | None = None,
        focus: Any = (),
        buying_stage: str | None = None,
    ) -> RelationshipMemory:
        memory = self.load(customer_key)
        memory.industry = industry or memory.industry
        memory.factory_scale = factory_scale or memory.factory_scale
        _merge(memory.equipment, [equipment] if isinstance(equipment, str) else equipment)
        _merge(memory.history_problems, [problem])
        _merge(memory.discussed_solutions, solutions)
        _merge(memory.customer_feedback, [feedback])
        _merge(memory.focus_areas, [focus] if isinstance(focus, str) else focus)
        memory.buying_stage = buying_stage or memory.buying_stage
        memory.turns += 1
        self.save(memory)
        return memory


CUSTOMER_RELATIONSHIP_STORE = CustomerRelationshipStore()
