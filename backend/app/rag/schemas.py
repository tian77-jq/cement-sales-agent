"""Internal evidence contract independent of the Knowledge API response shape."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvidenceRecord:
    document: str | None = None
    chunk_id: str | None = None
    content: str = ""
    score: float | None = None
    domain: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    evidence: list[EvidenceRecord] = field(default_factory=list)
    available: bool = True
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
