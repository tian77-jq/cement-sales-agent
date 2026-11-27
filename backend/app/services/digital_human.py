"""Vendor-neutral interface reserved for a later digital-human phase."""
from __future__ import annotations

from typing import Protocol


class DigitalHumanService(Protocol):
    def synthesize(self, text: str) -> object:
        """Return a future audio/lip-sync payload."""
        raise NotImplementedError


class PlaceholderDigitalHumanService:
    def synthesize(self, text: str) -> object:
        raise NotImplementedError("Digital human synthesis is deferred from Phase 1")
