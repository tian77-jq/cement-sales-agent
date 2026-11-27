"""Deterministic spoken-industrial-intent mapping loaded from project YAML."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
MAPPING = ROOT / "knowledge" / "intent_mapping" / "cement_industry_intent.yaml"


@lru_cache(maxsize=1)
def load_intents() -> tuple[dict[str, Any], ...]:
    try:
        raw = yaml.safe_load(MAPPING.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return ()
    return tuple(item for item in raw.get("intents") or [] if isinstance(item, dict))


def match_spoken_intent(text: str) -> dict[str, Any] | None:
    matches = []
    for item in load_intents():
        for alias in item.get("aliases") or []:
            if alias and alias in text:
                matches.append((len(str(alias)), item))
    return max(matches, key=lambda pair: pair[0])[1] if matches else None
