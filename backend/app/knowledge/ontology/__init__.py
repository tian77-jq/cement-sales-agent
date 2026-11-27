"""Cement industry ontology (v1 loader + v2 entities/relations/causal rules).

Import surface kept stable: existing callers use
    from app.knowledge.ontology import load_ontology
which now resolves to the v1 loader re-exported here.
"""
from app.knowledge.ontology.loader import (  # noqa: F401
    ONTOLOGY_PATH,
    CementOntology,
    Concept,
    KnowledgeRule,
    load_ontology,
)
from app.knowledge.ontology.ontology_reasoning import (  # noqa: F401
    INTERNAL_TO_ONTOLOGY,
    CausalRule,
    OntologyEntity,
    OntologyReasoning,
    OntologyReasoner,
    Relation,
    reason_about,
)

__all__ = [
    "ONTOLOGY_PATH",
    "CementOntology",
    "Concept",
    "KnowledgeRule",
    "load_ontology",
    "INTERNAL_TO_ONTOLOGY",
    "CausalRule",
    "OntologyEntity",
    "OntologyReasoning",
    "OntologyReasoner",
    "Relation",
    "reason_about",
]
