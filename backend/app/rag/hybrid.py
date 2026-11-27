"""Hybrid retrieval: ontology query expansion + keyword query + evidence fusion.

The existing RAG path is not replaced: the Knowledge API remains the only source
of evidence. This module only (a) widens the query with ontology vocabulary and
(b) fuses multiple result sets into one de-duplicated candidate list, which is
then still filtered by the application Evidence Gate.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from app.rag.schemas import EvidenceRecord, RetrievalResult

FUSION_STOPWORDS = {"水泥", "数据", "系统"}


def ontology_terms(reasoning: Any) -> list[str]:
    """Ordered ontology vocabulary: causes -> data -> directions -> capabilities."""
    if reasoning is None:
        return []
    get = reasoning.get if isinstance(reasoning, dict) else (lambda key, default=None: getattr(reasoning, key, default))
    terms: list[str] = []
    for key in ("possible_causes", "required_data", "solution_directions", "matched_keywords"):
        for value in get(key, None) or []:
            if value and value not in terms:
                terms.append(str(value))
    return terms


def build_queries(base_query: str, focus: str | None, reasoning: Any, *, limit: int = 8) -> list[str]:
    """Ordered hybrid queries: conservative -> ontology expansion -> focus."""
    terms = ontology_terms(reasoning)[:limit]
    queries: list[str] = [base_query]
    if terms:
        queries.append((base_query + " " + " ".join(terms)).strip())
    if focus:
        queries.append((base_query + " " + focus + " " + " ".join(terms)).strip())
    seen: list[str] = []
    for query in queries:
        cleaned = " ".join(str(query or "").split())
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def fuse_evidence(
    results: Sequence[RetrievalResult],
    *,
    requirement: Any = None,
    reasoning: Any = None,
    top_k: int = 12,
) -> list[EvidenceRecord]:
    """De-duplicate and rank evidence across result sets without dropping provenance."""
    terms = [t for t in ontology_terms(reasoning) if t not in FUSION_STOPWORDS]
    merged: dict[tuple[str, str], tuple[float, EvidenceRecord]] = {}
    for result in results:
        for item in result.evidence or []:
            key = (str(item.document or ""), str(item.chunk_id or item.content[:32]))
            base = float(item.score) if item.score is not None else 0.0
            bonus = 0.05 * sum(1 for term in terms if term and term in (item.content or ""))
            score = base + bonus
            previous = merged.get(key)
            if previous is None or score > previous[0]:
                merged[key] = (score, item)
    ranked = sorted(merged.values(), key=lambda pair: pair[0], reverse=True)
    return [item for _, item in ranked[: max(1, top_k)]]


def ontology_expanded_query(base_query: str, focus: str | None, reasoning: Any) -> str:
    """Ontology-expanded query; keeps the customer's selected direction when present."""
    queries = build_queries(base_query, focus, reasoning)
    if focus:
        return queries[-1]
    return queries[1] if len(queries) > 1 else queries[0]
