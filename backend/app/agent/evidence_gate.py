"""Application-level abstention gate. It does not replace KB retrieval governance."""
from __future__ import annotations

from dataclasses import dataclass

from app.rag.schemas import EvidenceRecord


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str | None = None


class ApplicationEvidenceGate:
    def check(self, evidence: list[EvidenceRecord]) -> GateDecision:
        if not evidence:
            return GateDecision(False, "NO_EVIDENCE")
        for item in evidence:
            domain = item.domain or item.metadata.get("domain") or item.metadata.get("knowledge_domain")
            if domain != "cement_industry":
                return GateDecision(False, "DOMAIN_MISMATCH")
            if not item.document or not item.content.strip():
                return GateDecision(False, "SOURCE_INCOMPLETE")
        return GateDecision(True)
