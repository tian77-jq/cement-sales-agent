"""Cost-aware model router (Phase 5C OS).

Small model / templates handle structured work (intent, extraction, state,
decision policy, next-action planning). The large model is reserved for
persona expression, complex explanation, sales conversation and emotion
understanding. Every decision is auditable: model_used / reason / cost_level.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SMALL_TASKS = {
    "intent_detection", "information_extraction", "state_judgement",
    "decision_policy", "next_action_planning", "ontology_matching",
    "solution_ranking", "feasibility_scoring", "qualification",
}
LARGE_TASKS = {
    "persona_expression", "complex_explanation", "sales_conversation",
    "objection_handling", "emotion_understanding",
}
COST_LEVEL = {"small": "low", "large": "high", "template": "minimal"}


TASK_TYPE = {
    "requirement_extraction": "structured",
    "slot_filling": "structured",
    "rule_judgement": "structured",
    "solution_scoring": "structured",
    "evidence_organization": "structured",
    "persona_expression": "generative",
    "complex_summary": "generative",
    "demo_language": "generative",
}

# Task Routing Matrix: structured work defaults to the small model; generative work to the large one.
TASK_MATRIX = {
    "requirement_extraction": "small",
    "slot_filling": "small",
    "rule_judgement": "small",
    "solution_scoring": "small",
    "evidence_organization": "small",
    "intent_detection": "small",
    "information_extraction": "small",
    "state_judgement": "small",
    "decision_policy": "small",
    "next_action_planning": "small",
    "ontology_matching": "small",
    "solution_ranking": "small",
    "feasibility_scoring": "small",
    "qualification": "small",
    "persona_expression": "large",
    "complex_summary": "large",
    "demo_language": "large",
    "complex_explanation": "large",
    "sales_conversation": "large",
    "objection_handling": "large",
    "emotion_understanding": "large",
}


@dataclass(frozen=True)
class RouteDecision:
    task: str
    model: str
    reason: str
    cost_level: str
    task_type: str = "structured"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "task_type": self.task_type,
            "model_used": self.model,
            "model": self.model,
            "reason": self.reason,
            "cost_level": self.cost_level,
        }


class ModelRouter:
    def __init__(self, large_model_available: bool = False) -> None:
        self.large_model_available = large_model_available

    def route(self, task: str, *, complexity: float = 0.0, needs_expression: bool = False) -> RouteDecision:
        task_type = TASK_TYPE.get(task, "structured")
        planned = TASK_MATRIX.get(task)
        if task in SMALL_TASKS or planned == "small":
            return RouteDecision(task, "small", "结构化任务（抽取/槽位/规则/评分/证据整理），小模型或模板即可", COST_LEVEL["small"], task_type)
        if task in LARGE_TASKS or planned == "large" or needs_expression or complexity >= 0.6:
            if not self.large_model_available:
                return RouteDecision(task, "template", "未配置大模型，使用本地受限模板兜底", COST_LEVEL["template"], task_type)
            return RouteDecision(task, "large", "生成类任务（人格表达/复杂总结/演示语言），需要大模型", COST_LEVEL["large"], task_type)
        return RouteDecision(task, "small", "默认按结构化任务处理", COST_LEVEL["small"], task_type)

    @staticmethod
    def plan_for_turn(*, has_evidence: bool, decision: str | None, has_question: bool) -> list[RouteDecision]:
        router = ModelRouter(large_model_available=True)
        return [
            router.route("intent_detection"),
            router.route("information_extraction"),
            router.route("decision_policy"),
            router.route("next_action_planning", complexity=0.2),
            router.route("persona_expression", needs_expression=True),
        ]
