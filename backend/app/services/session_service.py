"""Small in-memory session store for the MVP demo."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.state_machine import SalesStage
from app.models import CustomerRequirement


@dataclass
class Session:
    session_id: str
    turn_sequence: int = 0
    stage: SalesStage = SalesStage.START
    requirement: CustomerRequirement = field(default_factory=CustomerRequirement)
    clarify_rounds: int = 0
    turns: list[dict[str, str]] = field(default_factory=list)
    asked_fields: list[str] = field(default_factory=list)
    pending_field: str | None = None
    selected_direction: str | None = None
    history_conflicts: list[str] = field(default_factory=list)
    memory: dict[str, object] = field(default_factory=dict)
    last_current_intent: str | None = None
    active_business_topic: str | None = None
    confirmed_constraints: dict[str, str] = field(default_factory=dict)
    pending_constraints: dict[str, str] = field(default_factory=dict)
    constraint_changes: list[str] = field(default_factory=list)
    customer_original_quotes: list[str] = field(default_factory=list)
    # Current solution focus is narrower than the industrial domain (e.g. a
    # transport-dispatch project inside the mining domain).
    active_solution_scope: str | None = None
    # Audit history only. Superseded values are never copied into the current
    # requirement/profile used by planning or response generation.
    superseded_facts: list[dict[str, str]] = field(default_factory=list)
    last_advisory_plan: dict[str, object] = field(default_factory=dict)
    last_approved_evidence: list[object] = field(default_factory=list)
    # Last 1-3 turns of local semantic context; separate from the durable
    # customer profile and active industrial topic.
    local_dialogue_context: dict[str, object] = field(default_factory=dict)
    topic_stack: list[str] = field(default_factory=list)
    # Session-level readiness and question history. This remains inside the
    # existing conversation state; it is not an additional agent or layer.
    conversation_progress: dict[str, object] = field(default_factory=dict)
    asked_questions: dict[str, dict[str, object]] = field(default_factory=dict)
    # Field-level provenance for facts extracted from ordinary customer turns.
    # This remains part of the existing Customer Memory / Session state.
    customer_fact_ledger: dict[str, dict[str, object]] = field(default_factory=dict)
    # Claims grounded for the immediately preceding answer, for evidence follow-ups.
    last_answer_claim_trace: list[dict[str, str]] = field(default_factory=list)
    # The last customer-facing question and expected answer slot. This is
    # short-lived conversational state, separate from durable project facts.
    pending_question: dict[str, object] = field(default_factory=dict)
    pending_question_history: list[dict[str, object]] = field(default_factory=list)
    # Current scenario evidence is turn-local when explicitly switched and
    # otherwise remains available to interpret the next short follow-up.
    scenario_state: dict[str, object] = field(default_factory=dict)
    customer_relationship_state: dict[str, object] = field(default_factory=dict)
    # Minimal, sanitized provider trace for truthful follow-up questions about
    # which model actually served the previous turn.
    last_model_call_trace: dict[str, object] = field(default_factory=dict)
    # Prior informational execution only; never counts as a new retrieval or
    # supplies current-turn citation authority.
    last_information_observation: dict[str, object] = field(default_factory=dict)


class SessionService:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        return self._sessions.setdefault(session_id, Session(session_id=session_id))

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
