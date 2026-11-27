"""Small, source-independent Conch ontology router for auditable paths."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
RULES = ROOT / "knowledge" / "enterprise" / "conch" / "ontology" / "conch_rules.yaml"


def relation_paths(text: str) -> list[dict]:
    if not RULES.is_file():
        return []
    try:
        rules = yaml.safe_load(RULES.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    matches = []
    for rule in rules.get("rules") or []:
        if any(str(trigger) in text for trigger in rule.get("trigger") or []):
            matches.append({
                "rule_id": rule.get("id"),
                "relation_path": list(rule.get("relation_path") or []),
                "response_boundary": rule.get("response_boundary"),
            })
    return matches
