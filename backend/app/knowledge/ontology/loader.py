"""Cement domain ontology loader (read-only, deterministic, no network).

The ontology is a data file (cement_ontology.yaml) plus typed accessors. It is a
presentation/reasoning aid: it never rewrites Knowledge-Base metadata and never
invents customer facts. Requirement labels produced by RequirementExtractor stay
unchanged; the ontology only supplies a canonical view for cards and reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

ONTOLOGY_PATH = Path(__file__).resolve().parents[1] / "cement_ontology.yaml"


@dataclass(frozen=True)
class Concept:
    canonical: str
    aliases: tuple[str, ...]
    internal: str | None = None
    stage: str | None = None
    extended: bool = False


@dataclass(frozen=True)
class KnowledgeRule:
    id: str
    label: str
    when: dict[str, str]
    cause: str
    solution_direction: str
    required_data: tuple[str, ...]
    indicators: tuple[str, ...]
    capabilities: tuple[str, ...]
    capability_labels: tuple[str, ...]
    keywords: tuple[str, ...]
    order: int = 0

    @property
    def specificity(self) -> int:
        return len(self.when)


@dataclass(frozen=True)
class CementOntology:
    version: int
    domain: str
    stages: tuple[Concept, ...]
    equipment: tuple[Concept, ...]
    problems: tuple[Concept, ...]
    indicators: tuple[Concept, ...]
    capabilities: tuple[Concept, ...]
    query_expansion: dict[str, tuple[str, ...]]
    rules: tuple[KnowledgeRule, ...]

    # ---------------------------------------------------------------- matching
    @staticmethod
    def _match(concepts: Iterable[Concept], text: str) -> Concept | None:
        if not text:
            return None
        best: Concept | None = None
        best_len = 0
        for concept in concepts:
            for alias in concept.aliases:
                if alias and alias in text and len(alias) > best_len:
                    best, best_len = concept, len(alias)
        return best

    def match_stage(self, text: str) -> str | None:
        concept = self._match(self.stages, text)
        return concept.canonical if concept else None

    def match_equipment(self, text: str) -> str | None:
        concept = self._match(self.equipment, text)
        return concept.canonical if concept else None

    def match_problem_concept(self, text: str) -> Concept | None:
        return self._match(self.problems, text)

    def match_problem(self, text: str) -> str | None:
        """Return the system-internal problem label used by the decision policy."""
        concept = self._match(self.problems, text)
        return (concept.internal or concept.canonical) if concept else None

    def match_indicators(self, text: str) -> list[str]:
        return [c.canonical for c in self.indicators if any(a in text for a in c.aliases)]

    def match_capabilities(self, text: str) -> list[str]:
        return [c.canonical for c in self.capabilities if any(a in text for a in c.aliases)]

    # ------------------------------------------------- canonicalising store values
    def stage_of_label(self, label: str | None) -> str | None:
        """Canonical stage for any extractor label (e.g. '烧成' -> '熟料烧成')."""
        if not label:
            return None
        for concept in self.stages:
            if label == concept.canonical or label in concept.aliases:
                return concept.canonical
        return self.match_stage(label)

    def equipment_of_label(self, label: str | None) -> str | None:
        if not label:
            return None
        for concept in self.equipment:
            if label == concept.canonical or label in concept.aliases:
                return concept.canonical
        return self.match_equipment(label)

    def problem_canonical(self, internal_label: str | None) -> str | None:
        if not internal_label:
            return None
        for concept in self.problems:
            if internal_label in (concept.canonical, concept.internal):
                return concept.canonical
        return self.match_problem_concept(internal_label).canonical if self.match_problem_concept(internal_label) else None

    def capability_label(self, canonical: str) -> str | None:
        for concept in self.capabilities:
            if concept.canonical == canonical:
                return concept.canonical
        return None

    # ------------------------------------------------------------------- rules
    def rules_for(
        self,
        *,
        problem_internal: str | None = None,
        stage_canonical: str | None = None,
        equipment_canonical: str | None = None,
        capabilities: Iterable[str] = (),
        constraints: Iterable[str] = (),
    ) -> list[KnowledgeRule]:
        problem = self.problem_canonical(problem_internal)
        caps = set(capabilities)
        cons = set(constraints)
        scored: list[tuple[int, int, int, KnowledgeRule]] = []
        for rule in self.rules:
            score = 0
            if "problem" in rule.when:
                if rule.when["problem"] != problem:
                    continue
                score += 3
            if "stage" in rule.when:
                if rule.when["stage"] != stage_canonical:
                    continue
                score += 3
            if "equipment" in rule.when:
                if rule.when["equipment"] != equipment_canonical:
                    continue
                score += 2
            if "capability" in rule.when:
                if rule.when["capability"] not in caps:
                    continue
                score += 1
            if "constraint" in rule.when:
                if rule.when["constraint"] not in cons:
                    continue
                score += 4
            scored.append((score, rule.specificity, -rule.order, rule))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [rule for _, _, _, rule in scored]

    # --------------------------------------------------------------- expansion
    def expand(
        self,
        *,
        problem_internal: str | None = None,
        stage_canonical: str | None = None,
        equipment_canonical: str | None = None,
        capabilities: Iterable[str] = (),
        limit: int = 10,
    ) -> list[str]:
        keys: list[str] = []
        problem = self.problem_canonical(problem_internal)
        if problem:
            keys.append(problem)
        if stage_canonical:
            keys.append(stage_canonical)
        if equipment_canonical:
            keys.append(equipment_canonical)
        keys.extend(capabilities)
        terms: list[str] = []
        for key in keys:
            for term in self.query_expansion.get(key, ()):  # type: ignore[arg-type]
                if term not in terms:
                    terms.append(term)
        return terms[:limit]


@lru_cache(maxsize=4)
def load_ontology(path: str | None = None) -> CementOntology:
    source = Path(path) if path else ONTOLOGY_PATH
    raw: dict[str, Any] = yaml.safe_load(source.read_text(encoding="utf-8")) or {}

    def concepts(key: str, *, stage_key: bool = False) -> tuple[Concept, ...]:
        out: list[Concept] = []
        for item in raw.get(key) or []:
            if not isinstance(item, dict) or not item.get("canonical"):
                continue
            aliases = tuple(str(a) for a in (item.get("aliases") or []) if a)
            canonical = str(item["canonical"])
            if canonical not in aliases:
                aliases = (canonical,) + aliases
            out.append(
                Concept(
                    canonical=canonical,
                    aliases=aliases,
                    internal=str(item["internal"]) if item.get("internal") else None,
                    stage=str(item["stage"]) if item.get("stage") else None,
                    extended=bool(item.get("extended")),
                )
            )
        return tuple(out)

    rules: list[KnowledgeRule] = []
    for order, item in enumerate(raw.get("knowledge_rules") or []):
        if not isinstance(item, dict) or not item.get("id"):
            continue
        when = item.get("when") or {}
        rules.append(
            KnowledgeRule(
                id=str(item["id"]),
                label=str(item.get("label") or item["id"]),
                when={str(k): str(v) for k, v in when.items()},
                cause=str(item.get("cause") or ""),
                solution_direction=str(item.get("solution_direction") or ""),
                required_data=tuple(str(x) for x in (item.get("required_data") or [])),
                indicators=tuple(str(x) for x in (item.get("indicators") or [])),
                capabilities=tuple(str(x) for x in (item.get("capabilities") or [])),
                capability_labels=tuple(str(x) for x in (item.get("capability_labels") or [])),
                keywords=tuple(str(x) for x in (item.get("keywords") or [])),
                order=order,
            )
        )

    expansion_raw = raw.get("query_expansion") or {}
    expansion = {
        str(key): tuple(str(x) for x in (value or []) if x)
        for key, value in expansion_raw.items()
        if isinstance(value, (list, tuple))
    }

    return CementOntology(
        version=int(raw.get("version") or 1),
        domain=str(raw.get("domain") or "cement_industry"),
        stages=concepts("production_stages"),
        equipment=concepts("equipment"),
        problems=concepts("problems"),
        indicators=concepts("indicators"),
        capabilities=concepts("capabilities"),
        query_expansion=expansion,
        rules=tuple(rules),
    )
