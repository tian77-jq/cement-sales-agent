"""Customer requirement models used by the sales workflow."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CustomerRequirement:
    industry: str | None = "水泥建材"
    process_stage: str | None = None
    equipment: str | None = None
    problem: str | None = None
    goal: str | None = None
    current_system: str | None = None
    available_data: str | None = None
    constraints: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    conversation_summary: str = ""
    site_facts: dict[str, str] = field(default_factory=dict)
    # Bounded record of problems the customer raised earlier in this session, so a
    # problem switch never silently drops the previous complaint from the context.
    problem_history: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Evidence:
    document: str | None
    chunk_id: str | None
    content: str
    score: float | None
    domain: str | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChatResult:
    session_id: str
    stage: str
    reply: str
    requirement: CustomerRequirement
    recommendations: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    next_question: str | None = None
    decision: str | None = None
    readiness: dict[str, Any] | None = None
    # Knowledge Intelligence Upgrade (additive): structured domain view and the
    # gated problem -> cause -> data -> direction -> capability chain.
    evidence_cards: list[dict[str, Any]] = field(default_factory=list)
    reasoning: dict[str, Any] | None = None
    query_expansion: list[str] = field(default_factory=list)
    # Competition phase (additive): five-part solution output and multi-turn memory.
    solution: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None
    # Final upgrade phase (additive): qualification, knowledge graph, role, emotion.
    qualification: dict[str, Any] | None = None
    knowledge_graph: list[dict[str, Any]] = field(default_factory=list)
    role: str | None = None
    emotion: dict[str, Any] | None = None
    # Phase 5A: structured ontology reasoning trace (no hidden chain-of-thought).
    ontology_reasoning: dict[str, Any] | None = None
    # Phase 5B: structured Decision JSON the Response Controller validates against.
    decision_json: dict[str, Any] | None = None
    # Phase 5C: planned sales step and matched industry cases.
    conversation_plan: dict[str, Any] | None = None
    industry_cases: list[dict[str, Any]] = field(default_factory=list)
    # Phase 5C OS: cost-aware routing decisions and long-term relationship memory.
    model_routing: list[dict[str, Any]] = field(default_factory=list)
    customer_relationship: dict[str, Any] | None = None
    safety: dict[str, Any] | None = None
    # Management recap is separate from the validated customer-facing reply.
    stage_summary: str | None = None
    # Traceable source of the only customer-facing released text.
    final_response_source: str | None = None
    # Safe diagnostics from the informational publisher only. None is valid for
    # structured sales replies (including unavailable-stock safe answers), whose
    # actual ResponseController events live in model_routing.generation_validation.
    # None means this publisher was not invoked, never a synthetic rejection.
    publication_diagnostics: dict[str, Any] | None = None
    # Current-turn classification is separate from the remembered industrial topic.
    current_turn_intent: dict[str, Any] | None = None
    # Additive, turn-scoped semantic resolution; does not replace active topic
    # or customer memory.
    turn_resolution: dict[str, Any] | None = None
    local_dialogue_context: dict[str, Any] | None = None
    topic_stack: list[str] = field(default_factory=list)
    conversation_progress: dict[str, Any] = field(default_factory=dict)
    # Turn-scoped Layer 5 audit record; it reports retrieval routing, not evidence approval.
    retrieval_decision: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "stage": self.stage,
            "reply": self.reply,
            "requirement": self.requirement.to_dict(),
            "recommendations": self.recommendations,
            "evidence": [item.to_dict() for item in self.evidence],
            "next_question": self.next_question,
            "decision": self.decision,
            "readiness": self.readiness,
            "evidence_cards": self.evidence_cards,
            "reasoning": self.reasoning,
            "query_expansion": self.query_expansion,
            "solution": self.solution,
            "memory": self.memory,
            "qualification": self.qualification,
            "knowledge_graph": self.knowledge_graph,
            "role": self.role,
            "emotion": self.emotion,
            "ontology_reasoning": self.ontology_reasoning,
            "decision_json": self.decision_json,
            "conversation_plan": self.conversation_plan,
            "industry_cases": self.industry_cases,
            "model_routing": self.model_routing,
            "customer_relationship": self.customer_relationship,
            "safety": self.safety,
            "stage_summary": self.stage_summary,
            "final_response_source": self.final_response_source,
            "publication_diagnostics": self.publication_diagnostics,
            "current_turn_intent": self.current_turn_intent,
            "turn_resolution": self.turn_resolution,
            "local_dialogue_context": self.local_dialogue_context,
            "topic_stack": list(self.topic_stack),
            "conversation_progress": self.conversation_progress,
            "retrieval_decision": self.retrieval_decision,
        }
