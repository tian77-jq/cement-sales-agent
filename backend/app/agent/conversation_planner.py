"""Conversation Planner (Phase 5C).

Turns customer profile + ontology state + missing information into a planned
sales step: sales_stage / next_question / question_purpose. It only plans the
conversation; facts, evidence and the recommendation decision remain owned by
the ontology, RAG, Evidence Gate and Decision Policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STAGE_DIAGNOSIS = "需求澄清"
STAGE_EVALUATION = "方案评估"
STAGE_COMMERCIAL = "商务推进"
STAGE_IMPLEMENTATION = "实施准备"

STAGE_CODE = {
    STAGE_DIAGNOSIS: "problem_discovery",
    STAGE_EVALUATION: "solution_evaluation",
    STAGE_COMMERCIAL: "commercial_advance",
    STAGE_IMPLEMENTATION: "implementation_prep",
}

INTENT_RULES = (
    ("采购意向", ("报价", "价格", "采购", "合同", "招标", "预算", "多少钱", "签")),
    ("学习了解", ("了解", "看看", "咨询", "学习", "介绍")),
    ("问题诊断", ("停机", "能耗", "煤耗", "电耗", "波动", "故障", "产量", "数据")),
)

CUSTOMER_STAGE = {
    STAGE_DIAGNOSIS: "problem_aware",
    STAGE_EVALUATION: "solution_exploring",
    STAGE_COMMERCIAL: "commercial_evaluating",
    STAGE_IMPLEMENTATION: "implementation_ready",
}

SALES_GOAL = {
    STAGE_DIAGNOSIS: "明确问题范围与关键字段",
    STAGE_EVALUATION: "确认数据条件，判断证据是否足以支撑方案",
    STAGE_COMMERCIAL: "对齐预算、周期与验收口径，推进立项",
    STAGE_IMPLEMENTATION: "确认实施窗口与边界，推动现场诊断",
}

PRIORITY_BY_STAGE = {
    STAGE_DIAGNOSIS: "high",
    STAGE_EVALUATION: "high",
    STAGE_COMMERCIAL: "medium",
    STAGE_IMPLEMENTATION: "medium",
}

ACTION_BY_STAGE = {
    STAGE_DIAGNOSIS: "先补齐关键需求字段，再进入知识检索",
    STAGE_EVALUATION: "先确认数据条件与证据覆盖，再给出方案候选",
    STAGE_COMMERCIAL: "推进预算、周期与验收口径对齐",
    STAGE_IMPLEMENTATION: "确认检修窗口与实施边界，安排现场诊断",
}

PURPOSE_DATA = "数据条件"
PURPOSE_STOP_WINDOW = "停机窗口"
PURPOSE_BUDGET = "预算与周期"
PURPOSE_DECISION = "决策流程"
PURPOSE_ACCEPTANCE = "验收基线"

QUESTIONS = {
    PURPOSE_DATA: "目前现场能拿到哪些数据？例如温度、振动、煤耗、点检台账；是否有 DCS 或可导出的历史数据？",
    PURPOSE_STOP_WINDOW: "现场是否有可用的检修或停机窗口？评估阶段能否安排一次短时标定？",
    PURPOSE_BUDGET: "这项评估希望控制在什么预算区间？期望多久看到第一阶段的验证结果？",
    PURPOSE_DECISION: "这项方案通常由技术、生产还是采购部门牵头评审？决策流程大概是怎样的？",
    PURPOSE_ACCEPTANCE: "第一阶段希望用什么指标验收？例如基线建立、数据覆盖率或质量稳定性，没有基线也可以说明。",
}


@dataclass
class ConversationPlan:
    sales_stage: str
    next_question: str | None = None
    question_purpose: str | None = None
    focus_fields: list[str] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    customer_intent: str = "未识别"
    recommended_action: str = ""
    sales_goal: str = ""
    customer_stage: str = ""
    information_gap: list[str] = field(default_factory=list)
    next_best_action: str = ""
    question_priority: str = "medium"
    customer_psychology: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sales_stage": self.sales_stage,
            "sales_goal": self.sales_goal,
            "customer_stage": self.customer_stage,
            "information_gap": list(self.information_gap),
            "next_best_action": self.next_best_action or self.recommended_action,
            "question_priority": self.question_priority,
            "customer_psychology": self.customer_psychology,
            "sales_stage_code": STAGE_CODE.get(self.sales_stage, "unknown"),
            "next_question": self.next_question,
            "question_purpose": self.question_purpose,
            "question_reason": "；".join(self.rationale[:2]),
            "focus_fields": list(self.focus_fields),
            "rationale": list(self.rationale),
            "expected_outcome": self.expected_outcome,
            "customer_intent": self.customer_intent,
            "recommended_action": self.recommended_action,
        }


class ConversationPlanner:
    def plan(
        self,
        *,
        requirement: Any,
        qualification: Any = None,
        ontology: Any = None,
        memory: Any = None,
        decision: str | None = None,
        evidence_count: int = 0,
        existing_question: str | None = None,
        text: str = "",
    ) -> ConversationPlan:
        qual = qualification.to_dict() if hasattr(qualification, "to_dict") else (qualification or {})
        onto = ontology.to_dict() if hasattr(ontology, "to_dict") else (ontology or {})
        mem = memory if isinstance(memory, dict) else (memory.to_dict() if hasattr(memory, "to_dict") else {})
        constraints = " ".join(str(x) for x in (qual.get("constraints") or getattr(requirement, "constraints", None) or []))
        missing = [str(x) for x in (getattr(requirement, "missing_fields", None) or [])]
        rationale: list[str] = []
        focus: list[str] = []

        if missing:
            purpose = PURPOSE_DATA if "生产环节" in missing or "设备类型" in missing else PURPOSE_ACCEPTANCE
            stage = STAGE_DIAGNOSIS
            focus = missing
            rationale.append("核心需求字段未补齐")
        elif not evidence_count or decision in {"ABSTAIN", None}:
            purpose = PURPOSE_DATA
            stage = STAGE_EVALUATION
            focus = ["现场数据条件", "可核验证据"]
            rationale.append("证据不足，先确认数据条件而不是推荐方案")
        elif qual.get("implementation_risk", "").startswith("高") or any(
            marker in constraints for marker in ("不能停产", "不停产", "不允许外网")
        ):
            purpose = PURPOSE_STOP_WINDOW
            stage = STAGE_IMPLEMENTATION
            focus = ["检修窗口", "实施边界"]
            rationale.append("存在停机或网络约束，需要先确认实施窗口")
        elif str(qual.get("budget", "未确认")) == "未确认":
            purpose = PURPOSE_BUDGET
            stage = STAGE_COMMERCIAL
            focus = ["预算区间", "期望周期"]
            rationale.append("预算与周期未确认，先对齐投入边界")
        elif str(qual.get("decision_role", "未确认")) == "未确认":
            purpose = PURPOSE_DECISION
            stage = STAGE_COMMERCIAL
            focus = ["决策流程", "评审角色"]
            rationale.append("决策流程未明确，先确认评审路径")
        else:
            purpose = PURPOSE_ACCEPTANCE
            stage = STAGE_COMMERCIAL
            focus = ["验收基线", "第一阶段范围"]
            rationale.append("需求与预算已明确，推进验收基线确认")

        question = existing_question or QUESTIONS.get(purpose)
        if existing_question:
            rationale.append("沿用本轮已生成的现场追问，避免重复提问")
        expected = {
            STAGE_DIAGNOSIS: "补齐核心需求字段后再检索",
            STAGE_EVALUATION: "确认数据条件，判断证据是否足以支撑方案",
            STAGE_COMMERCIAL: "对齐预算、周期与验收口径",
            STAGE_IMPLEMENTATION: "明确实施窗口与边界",
        }[stage]
        if onto.get("problem"):
            rationale.append("行业定位：" + str(onto.get("problem")))
        intent = "未识别"
        haystack = " ".join(str(x) for x in (text, qual.get("problem"), onto.get("problem")) if x)
        for label, markers in INTENT_RULES:
            if any(marker in haystack for marker in markers):
                intent = label
                break
        # Customer psychology guides wording only; it never changes the decision.
        if any(marker in constraints for marker in ("不能停产", "不停产")):
            psychology = "谨慎型：担心停产损失，倾向先做低风险诊断"
        elif "预算" in constraints or str(qual.get("budget", "未确认")) != "未确认":
            psychology = "预算敏感型：关注投入边界，需要分阶段方案"
        elif str(qual.get("role", "未识别")) == "技术负责人":
            psychology = "技术导向型：关注机理、参数与可实施性"
        else:
            psychology = "信息型：先了解行业做法与证据，再判断投入"
        information_gap = list(focus) or (missing or ["现场数据条件"])
        return ConversationPlan(
            stage, question, purpose, focus, rationale, expected, intent, ACTION_BY_STAGE.get(stage, ""),
            SALES_GOAL.get(stage, ""), CUSTOMER_STAGE.get(stage, ""), information_gap,
            ACTION_BY_STAGE.get(stage, ""), PRIORITY_BY_STAGE.get(stage, "medium"), psychology,
        )
