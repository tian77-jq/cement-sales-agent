"""Sales role identification and role-specific expression.

厂长 / 技术负责人 / 采购负责人 care about different things; the LLM adapter and
the persona use this to change what is emphasised, never the facts.
"""
from __future__ import annotations

from typing import Any

UNKNOWN = "未识别"

ROLE_RULES = (
    ("厂长", ("厂长", "总经理", "老板", "董事长", "副总", "管理层", "分管")),
    ("技术负责人", ("技术", "工程师", "生产部", "设备部", "工艺", "中控", "化验室", "主任")),
    ("采购负责人", ("采购负责人", "采购经理", "采购主管", "采购部", "商务负责人", "招标负责人")),
)

ROLE_GUIDANCE = {
    "厂长": {
        "focus": "投入产出、非计划停机损失、达标与考核",
        "tone": "结论先行、讲清收益与风险",
    },
    "技术负责人": {
        "focus": "工艺机理、参数与数据、可实施性",
        "tone": "工程化、给到参数与验证方法",
    },
    "采购负责人": {
        "focus": "范围边界、交付与验收、价格依据",
        "tone": "边界清晰、不承诺效果数字",
    },
    UNKNOWN: {
        "focus": "现场问题与数据条件",
        "tone": "先问清楚再给方向",
    },
}


def detect_role(message: str, requirement: Any = None) -> str:
    text = " ".join(str(x) for x in (
        message,
        getattr(requirement, "conversation_summary", None) if requirement is not None else None,
    ) if x)
    for role, markers in ROLE_RULES:
        if any(marker in text for marker in markers):
            return role
    return UNKNOWN


def role_guidance(role: str) -> dict[str, str]:
    return ROLE_GUIDANCE.get(role, ROLE_GUIDANCE[UNKNOWN])
