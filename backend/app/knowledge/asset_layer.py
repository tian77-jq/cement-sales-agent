"""Implementation + FAQ asset loaders (Phase 5C OS)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

BASE = Path(__file__).resolve().parent
IMPLEMENTATION_PATH = BASE / "implementation" / "cement_implementation.yaml"
FAQ_PATH = BASE / "faq" / "cement_faq.yaml"


@dataclass(frozen=True)
class ImplementationAsset:
    id: str
    name: str
    phase: str
    duration: str
    prerequisites: tuple[str, ...]
    deliverables: tuple[str, ...]
    constraints: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "phase": self.phase, "duration": self.duration,
            "prerequisites": list(self.prerequisites), "deliverables": list(self.deliverables),
            "constraints": self.constraints,
        }


@dataclass(frozen=True)
class FaqAsset:
    id: str
    question: str
    answer: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "question": self.question, "answer": self.answer}


def _tuple(value: Any) -> tuple[str, ...]:
    items: list[str] = []
    for raw in value or []:
        for part in str(raw).replace("，", ",").replace(",", " ").split():
            if part:
                items.append(part)
    return tuple(items)


@lru_cache(maxsize=2)
def load_implementation() -> tuple[ImplementationAsset, ...]:
    raw = yaml.safe_load(IMPLEMENTATION_PATH.read_text(encoding="utf-8")) or {}
    return tuple(
        ImplementationAsset(
            id=str(item["id"]), name=str(item.get("name") or item["id"]),
            phase=str(item.get("phase") or ""), duration=str(item.get("duration") or ""),
            prerequisites=_tuple(item.get("prerequisites")), deliverables=_tuple(item.get("deliverables")),
            constraints=str(item.get("constraints") or ""),
        )
        for item in raw.get("implementation") or [] if isinstance(item, dict) and item.get("id")
    )


@lru_cache(maxsize=2)
def load_faq() -> tuple[FaqAsset, ...]:
    raw = yaml.safe_load(FAQ_PATH.read_text(encoding="utf-8")) or {}
    return tuple(
        FaqAsset(id=str(item["id"]), question=str(item.get("question") or ""), answer=str(item.get("answer") or ""))
        for item in raw.get("faq") or [] if isinstance(item, dict) and item.get("id")
    )


FAQ_TOKENS = (
    "区别", "DCS", "数据", "保证", "停产", "预算", "安全", "验收", "见效", "周期",
    "价格", "客服", "机器人", "不能", "普通", "节能",
)


def search_faq(text: str, limit: int = 2) -> list[FaqAsset]:
    haystack = str(text or "")
    scored = [
        item for item in load_faq()
        if any(token in haystack and token in item.question for token in FAQ_TOKENS)
    ]
    return scored[:limit]
