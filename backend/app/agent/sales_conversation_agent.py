"""Sales conversation planning facade; business decisions remain downstream."""
from __future__ import annotations

from typing import Any

from app.agent.conversation_planner import ConversationPlanner


PHASES = (
    (1, 3, "客户画像建立"),
    (4, 8, "问题诊断"),
    (9, 12, "方案设计"),
    (13, 16, "商务推进"),
    (17, 20, "领导汇报"),
)


class SalesConversationPlannerAgent:
    """Add an explicit sales-stage view while delegating questions to the current planner."""

    def __init__(self, planner: ConversationPlanner | None = None) -> None:
        self.planner = planner or ConversationPlanner()

    @staticmethod
    def phase_for_round(round_number: int) -> str:
        for start, end, phase in PHASES:
            if start <= int(round_number) <= end:
                return phase
        return "自由会话"

    def plan(self, **kwargs: Any) -> Any:
        return self.planner.plan(**kwargs)
