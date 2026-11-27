"""Cement Ontology v2 reasoning router.

Turns a free-text customer problem into a structured industrial view:

    entity / stage / problem / possible_causes / required_data / solution_direction

It is a pure, deterministic graph traversal over local YAML. It never calls a
model, never emits hidden chain-of-thought, and never invents SKUs or products.
Ontology hits alone can never authorise a recommendation: the Decision Policy
still requires grounded evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

ONTOLOGY_DIR = Path(__file__).resolve().parent

# Internal requirement labels -> ontology problem names.
INTERNAL_TO_ONTOLOGY = {
    "能耗偏高": "能耗升高",
    "设备频繁停机或故障": "设备停机",
    "产品质量或指标波动": "质量波动",
    "产能或生产效率问题": "产量不足",
    "生产自动化不足": "自动化不足",
    "运输调度问题": "自动化不足",
    "包装码垛依赖人工": "自动化不足",
    "窑系统调节依赖人工": "自动化不足",
    "设备巡检依赖人工": "自动化不足",
}


@dataclass(frozen=True)
class OntologyEntity:
    name: str
    kind: str
    aliases: tuple[str, ...]
    stage: str | None = None
    indicators: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class CausalRule:
    rule_id: str
    domain: str
    problem: str
    equipment: str | None
    stage: str | None
    cause: str
    solution_direction: str
    capabilities: tuple[str, ...]
    required_data: tuple[str, ...]
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class Relation:
    type: str
    subject: str
    object: str


@dataclass
class OntologyReasoning:
    entity: str | None = None
    entity_type: str | None = None
    stage: str | None = None
    problem: str | None = None
    problem_internal: str | None = None
    possible_causes: list[str] = field(default_factory=list)
    required_data: list[str] = field(default_factory=list)
    solution_directions: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)
    relation_path: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    ontology_confidence: float = 0.0
    graph_path_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.entity,
            "entity_type": self.entity_type,
            "stage": self.stage,
            "problem": self.problem,
            "problem_internal": self.problem_internal,
            "possible_causes": list(self.possible_causes),
            "required_data": list(self.required_data),
            "solution_directions": list(self.solution_directions),
            "capabilities": list(self.capabilities),
            "rule_ids": list(self.rule_ids),
            "relation_path": list(self.relation_path),
            "matched_keywords": list(self.matched_keywords),
            "ontology_confidence": round(self.ontology_confidence, 4),
            "graph_path_score": round(self.graph_path_score, 4),
        }


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


class OntologyReasoner:
    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or ONTOLOGY_DIR
        entity_doc = yaml.safe_load((self.base_dir / "cement_entity.yaml").read_text(encoding="utf-8")) or {}
        relation_doc = yaml.safe_load((self.base_dir / "cement_relation.yaml").read_text(encoding="utf-8")) or {}
        rule_doc = yaml.safe_load((self.base_dir / "cement_causal_rules.yaml").read_text(encoding="utf-8")) or {}

        self.equipment: tuple[OntologyEntity, ...] = tuple(
            OntologyEntity(
                name=str(item["name"]),
                kind=str(item.get("type") or ""),
                aliases=tuple(str(x) for x in (item.get("aliases") or [item["name"]])),
                stage=str(item["production_stage"]) if item.get("production_stage") else None,
                indicators=tuple(str(x) for x in (item.get("indicators") or [])),
            )
            for item in entity_doc.get("equipment") or []
        )
        self.problems = {
            str(item["name"]): tuple(str(x) for x in (item.get("aliases") or [item["name"]]))
            for item in entity_doc.get("problem") or []
        }
        self.problem_indicators = {
            str(item["name"]): tuple(str(x) for x in (item.get("indicators") or []))
            for item in entity_doc.get("problem") or []
        }
        self.solutions = {
            str(item["name"]): tuple(str(x) for x in (item.get("requires") or []))
            for item in entity_doc.get("solution") or []
        }
        self.relations: tuple[Relation, ...] = tuple(
            Relation(str(item["type"]), str(item["subject"]), str(item["object"]))
            for item in relation_doc.get("relations") or []
        )
        self.rules: tuple[CausalRule, ...] = tuple(
            CausalRule(
                rule_id=str(item["rule_id"]),
                domain=str(item.get("domain") or ""),
                # The rule base uses the requirement-extractor labels; canonicalise to
                # ontology problem names so the two layers always join.
                problem=INTERNAL_TO_ONTOLOGY.get(str(item.get("problem") or ""), str(item.get("problem") or "")),
                equipment=str(item["equipment"]) if item.get("equipment") else None,
                stage=str(item["stage"]) if item.get("stage") else None,
                cause=str(item.get("cause") or ""),
                solution_direction=str(item.get("solution_direction") or ""),
                capabilities=tuple(str(x) for x in (item.get("capabilities") or [])),
                required_data=tuple(str(x) for x in (item.get("required_data") or [])),
                keywords=tuple(str(x) for x in (item.get("keywords") or [])),
            )
            for item in rule_doc.get("rules") or []
        )

    # ------------------------------------------------------------------ matching
    def match_entity(self, text: str) -> OntologyEntity | None:
        best, best_len = None, 0
        for entity in self.equipment:
            for alias in entity.aliases:
                if alias and alias in text and len(alias) > best_len:
                    best, best_len = entity, len(alias)
        return best

    def match_problem(self, text: str, requirement: Any = None) -> tuple[str | None, str | None]:
        """Return (ontology_problem_name, matched_alias)."""
        best, best_len = None, 0
        for name, aliases in self.problems.items():
            for alias in aliases:
                if alias and alias in text and len(alias) > best_len:
                    best, best_len = name, len(alias)
        if best:
            return best, max((a for a in self.problems[best] if a in text), key=len, default=best)
        internal = getattr(requirement, "problem", None) if requirement is not None else None
        if internal and internal in INTERNAL_TO_ONTOLOGY:
            return INTERNAL_TO_ONTOLOGY[internal], None
        return None, None

    def reason(self, text: str, requirement: Any = None) -> OntologyReasoning:
        haystack = " ".join(str(x) for x in (
            text,
            getattr(requirement, "equipment", None) if requirement is not None else None,
            getattr(requirement, "process_stage", None) if requirement is not None else None,
            getattr(requirement, "problem", None) if requirement is not None else None,
        ) if x)

        entity = self.match_entity(haystack)
        problem, matched_alias = self.match_problem(haystack, requirement)

        stage = entity.stage if entity else None
        if not stage and entity:
            stage = next((rel.object for rel in self.relations if rel.type == "affects" and rel.subject == entity.name), None)
        if not stage and requirement is not None and getattr(requirement, "process_stage", None):
            stage = getattr(requirement, "process_stage")

        result = OntologyReasoning(
            entity=entity.name if entity else None,
            entity_type=entity.kind if entity else None,
            stage=stage,
            problem=problem,
            problem_internal=next((k for k, v in INTERNAL_TO_ONTOLOGY.items() if v == problem), None),
        )

        if problem:
            result.matched_keywords = _dedupe(
                [alias for alias in self.problems.get(problem, ()) if alias in haystack]
            )[:5]

            matched_rules = [
                rule for rule in self.rules
                if rule.problem == problem
                and (rule.equipment is None or entity is None or rule.equipment == entity.name)
                and (rule.stage is None or stage is None or rule.stage == stage)
            ]
            if not matched_rules:
                matched_rules = [rule for rule in self.rules if rule.problem == problem]
            result.rule_ids = [rule.rule_id for rule in matched_rules]
            result.possible_causes = _dedupe(rule.cause for rule in matched_rules)[:4]
            result.solution_directions = _dedupe(rule.solution_direction for rule in matched_rules)[:4]
            result.capabilities = _dedupe(cap for rule in matched_rules for cap in rule.capabilities)[:4]
            result.required_data = _dedupe(
                list(self.problem_indicators.get(problem, ()))
                + [data for rule in matched_rules for data in rule.required_data]
                + [rel.object for rel in self.relations if rel.type == "requires_data" and rel.subject == problem]
            )[:12]

            # Relation layer adds causes / solutions that no rule named.
            relation_causes = [rel.subject for rel in self.relations if rel.type == "causes" and rel.object == problem]
            relation_solutions = [rel.object for rel in self.relations if rel.type == "solved_by" and rel.subject == problem]
            # Keep the most specific rule causes first, then add relation causes so the
            # graph layer is never fully squeezed out by a long rule hit list.
            result.possible_causes = _dedupe(list(result.possible_causes)[:3] + relation_causes)[:6]
            result.solution_directions = _dedupe(list(result.solution_directions)[:3] + relation_solutions)[:6]

            path: list[str] = []
            if entity:
                stage_rel = next((rel for rel in self.relations if rel.type == "affects" and rel.subject == entity.name), None)
                if stage_rel:
                    path.append(f"设备 {entity.name} → 影响 {stage_rel.object}")
            for rel in self.relations:
                if rel.type == "causes" and rel.object == problem:
                    path.append(f"原因 {rel.subject} → 导致 {problem}")
            for rel in self.relations:
                if rel.type == "requires_data" and rel.subject == problem:
                    path.append(f"问题 {problem} → 需要数据 {rel.object}")
            for rel in self.relations:
                if rel.type == "solved_by" and rel.subject == problem:
                    path.append(f"问题 {problem} → 解决方向 {rel.object}")
            result.relation_path = path[:10]

        entity_score = 0.35 if entity else 0.0
        problem_score = 0.35 if problem else 0.0
        stage_score = 0.15 if stage else 0.0
        rule_score = 0.15 if result.rule_ids else 0.0
        result.ontology_confidence = min(1.0, entity_score + problem_score + stage_score + rule_score)
        result.graph_path_score = min(1.0, (len(result.rule_ids) + len(result.relation_path)) / 8)
        return result


@lru_cache(maxsize=4)
def load_reasoner(base_dir: str | None = None) -> OntologyReasoner:
    return OntologyReasoner(Path(base_dir) if base_dir else ONTOLOGY_DIR)


def reason_about(text: str, requirement: Any = None) -> OntologyReasoning:
    return load_reasoner().reason(text, requirement)
