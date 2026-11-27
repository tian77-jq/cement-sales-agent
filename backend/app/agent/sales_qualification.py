"""Sales qualification engine: client type, scale, equipment, pain, budget, stage.

Deterministic and auditable: every field is only filled from explicit wording or
an explicit requirement field, and an unknown value stays "未确认" rather than
being guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CUSTOMER_TYPE_RULES = (
    ("水泥集团", ("集团", "多个厂", "分公司", "区域公司")),
    ("粉磨站", ("粉磨站", "中转库", "粉磨公司")),
    ("贸易商", ("贸易", "经销商", "销售公司", "物流商")),
    ("混凝土/工程", ("搅拌站", "商混", "混凝土", "工程局")),
    ("单体水泥厂", ("水泥厂", "生产线", "厂区", "我们厂", "单厂")),
    ("水泥企业（具体组织类型待确认）", ("水泥企业", "水泥公司", "水泥生产企业")),
)

DECISION_STAGE_RULES = (
    ("招标采购", ("招标", "投标", "比价", "询价", "采购合同")),
    ("立项可研", ("立项", "可研", "预算审批", "上会", "报批")),
    ("方案选型", ("选型", "方案", "选型对比", "评估方案", "考察")),
    ("实施交付", ("实施", "上线", "试点", "交付", "部署", "改造")),
    ("需求了解", ("了解", "咨询", "看看", "调研", "初步")),
)

_SCALE_RULES = ("日产", "产能", "年产能", "万吨", "熟料线", "台设备")


@dataclass
class QualificationProfile:
    customer_type: str = "未确认"
    enterprise_scale: str = "未确认"
    equipment: list[str] = field(default_factory=list)
    pain_points: list[str] = field(default_factory=list)
    budget: str = "未确认"
    decision_stage: str = "未确认"
    role: str = "未识别"
    digital_level: str = "未确认"
    implementation_risk: str = "未确认"
    decision_role: str = "未确认"
    score: int | None = 0
    level: str = "C"
    summary: str = ""
    qualification_mode: str = "INDUSTRIAL_B2B"

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_type": self.customer_type,
            "enterprise_scale": self.enterprise_scale,
            "equipment": list(self.equipment),
            "pain_points": list(self.pain_points),
            "budget": self.budget,
            "decision_stage": self.decision_stage,
            "role": self.role,
            "digital_level": self.digital_level,
            "implementation_risk": self.implementation_risk,
            "decision_role": self.decision_role,
            "score": self.score,
            "level": self.level,
            "summary": self.summary,
            "qualification_mode": self.qualification_mode,
        }


def _free_text(*values: Any) -> str:
    return " ".join(str(v) for v in values if v)


def _find(text: str, rules) -> str:
    for label, markers in rules:
        if any(marker in text for marker in markers):
            return label
    return "未确认"


def _scale(text: str) -> str:
    match = re.search(r"日产\s*([0-9]+)\s*(?:吨|t)", text)
    if match:
        daily = int(match.group(1))
        if daily >= 5000:
            return f"大型（日产{daily}吨熟料以上）"
        if daily >= 2500:
            return f"中型（日产{daily}吨熟料）"
        return f"小型（日产{daily}吨熟料）"
    match = re.search(r"年产能\s*([0-9]+)\s*万吨", text)
    if match:
        yearly = int(match.group(1))
        if yearly >= 300:
            return f"大型（年产能{yearly}万吨）"
        if yearly >= 100:
            return f"中型（年产能{yearly}万吨）"
        return f"小型（年产能{yearly}万吨）"
    return "未确认"


def _budget(text: str) -> str:
    match = re.search(r"(?:预算|投资|金额)[^0-9]{0,6}([0-9]+(?:\.[0-9]+)?)\s*(万元|万|亿元|元)", text)
    if match:
        return f"{match.group(1)}{match.group(2)}"
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(万元|亿元)", text)
    if match:
        return f"{match.group(1)}{match.group(2)}"
    return "未确认"


class SalesQualificationEngine:
    def assess(self, requirement: Any, message: str = "", *, role: str = "未识别", graph_chains: list[dict[str, Any]] | None = None) -> QualificationProfile:
        text = " ".join(str(x) for x in (
            message,
            getattr(requirement, "current_system", None),
            getattr(requirement, "available_data", None),
            " ".join(getattr(requirement, "constraints", None) or []),
        ) if x)

        customer_type = _find(text, CUSTOMER_TYPE_RULES)
        if customer_type == "未确认":
            stored_customer_type = (getattr(requirement, "site_facts", None) or {}).get("customer_type")
            if stored_customer_type == "水泥企业（具体组织类型待确认）":
                customer_type = stored_customer_type
        scale = _scale(text)
        budget = _budget(text)
        decision_stage = _find(text, DECISION_STAGE_RULES)

        equipment: list[str] = []
        for value in (getattr(requirement, "equipment", None),):
            if value and value not in equipment:
                equipment.append(str(value))
        for chain in graph_chains or []:
            if chain.get("equipment") and chain["equipment"] not in equipment:
                equipment.append(str(chain["equipment"]))

        pain_points: list[str] = []
        for value in (getattr(requirement, "problem", None), getattr(requirement, "goal", None)):
            if value and value not in pain_points:
                pain_points.append(str(value))
        for chain in graph_chains or []:
            label = chain.get("problem")
            if label and label not in pain_points:
                pain_points.append(str(label))

        digital_level = self._digital_level(text, requirement)
        implementation_risk = self._implementation_risk(text, requirement)
        decision_role = {"厂长": "决策者", "技术负责人": "技术评估", "采购负责人": "商务采购"}.get(role, "未确认")

        score = 0
        score += 30 if customer_type != "未确认" else 0
        score += 15 if scale != "未确认" else 0
        score += 15 if equipment else 0
        score += 20 if pain_points else 0
        score += 10 if budget != "未确认" else 0
        score += 10 if decision_stage != "未确认" else 0
        level = "A" if score >= 70 else ("B" if score >= 40 else "C")

        summary = "；".join(
            part for part in (
                f"客户类型：{customer_type}",
                f"企业规模：{scale}",
                f"关注设备：{'、'.join(equipment) if equipment else '未确认'}",
                f"核心痛点：{'、'.join(pain_points) if pain_points else '未确认'}",
                f"预算信息：{budget}",
                f"决策阶段：{decision_stage}",
                f"对接角色：{role}（{decision_role}）",
                f"数字化水平：{digital_level}",
                f"实施风险：{implementation_risk}",
                f"资格评分：{score}（{level} 级）",
            )
        )
        return QualificationProfile(customer_type, scale, equipment, pain_points, budget, decision_stage, role, digital_level, implementation_risk, decision_role, score, level, summary)

    @staticmethod
    def _digital_level(text: str, requirement: Any) -> str:
        systems = _free_text(getattr(requirement, "current_system", None), getattr(requirement, "available_data", None), text)
        systems_lower = systems.lower()
        if any(marker in systems_lower for marker in ("没有完整dcs", "无完整dcs", "dcs数据不完整", "不具备完整dcs", "尚无完整dcs")):
            return "待核实（客户称未具备完整DCS数据）"
        if any(marker in systems_lower for marker in ("没有dcs", "无dcs", "只有纸质", "人工台账", "无数据")):
            return "低（基础计量与台账为主）"
        if any(marker in systems_lower for marker in ("mes", "scada", "在线检测", "能源管理", "预测维护")):
            return "高（多系统与在线数据可用）"
        if any(marker in systems_lower for marker in ("dcs", "数据", "监测", "台账", "excel")):
            return "中（已有DCS或部分数据）"
        return "未确认"

    @staticmethod
    def _implementation_risk(text: str, requirement: Any) -> str:
        constraints = _free_text(" ".join(getattr(requirement, "constraints", None) or []), text)
        high = any(marker in constraints for marker in ("不能停产", "不停产", "没有DCS", "无DCS", "没有数据"))
        if high:
            return "高（存在停产或数据条件限制）"
        if any(marker in constraints for marker in ("预算", "工期", "个月", "分阶段")):
            return "中（预算或工期受限）"
        return "低"
