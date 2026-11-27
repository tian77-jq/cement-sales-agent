"""Solution feasibility layer (Phase 5C).

Consolidates budget_fit / implementation_cycle / risk_level / customer_fit into
an explicit, auditable object per solution candidate. Qualitative only: it never
invents numbers or effect sizes.
"""
from __future__ import annotations

from typing import Any

from app.knowledge.evidence_card import detect_constraints

HIGH_RISK_MARKERS = ("不能停产", "不停产", "没有数据", "无数据", "没有DCS", "无DCS", "只有纸质", "不允许外网", "不能联网")
MID_RISK_MARKERS = ("预算", "工期", "个月", "分阶段", "接口", "跨部门")


def _constraints_text(requirement: Any, qualification: dict[str, Any] | None) -> str:
    parts = [
        " ".join(getattr(requirement, "constraints", None) or []),
        str(getattr(requirement, "current_system", None) or ""),
        str(getattr(requirement, "available_data", None) or ""),
        " ".join((qualification or {}).get("constraints") or []),
    ]
    return " ".join(part for part in parts if part)


def _data_readiness(requirement: Any, qualification: dict[str, Any] | None) -> tuple[float, str]:
    level = str((qualification or {}).get("digital_level") or "")
    if level.startswith("高"):
        return 1.0, "高（多系统与在线数据可用）"
    if level.startswith("中"):
        return 0.6, "中（已有DCS或部分数据）"
    if level.startswith("低"):
        return 0.2, "低（基础计量与台账为主）"
    if getattr(requirement, "available_data", None) or getattr(requirement, "current_system", None):
        return 0.5, "部分数据可获取，尚未确认口径"
    return 0.3, "数据条件未确认"


def assess(
    *,
    candidate: Any,
    requirement: Any,
    qualification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = candidate.to_dict() if hasattr(candidate, "to_dict") else dict(candidate or {})
    components = data.get("components") or {}
    budget_fit = float(components.get("budget_fit", 0.5))
    customer_fit = float(components.get("customer_fit", 0.5))
    cycle = str(data.get("cycle") or "中期")
    card_feasibility = str(data.get("feasibility") or "medium")

    text = _constraints_text(requirement, qualification)
    reasons: list[str] = []
    if any(marker in text for marker in HIGH_RISK_MARKERS):
        risk_level = "高"
        reasons.append("存在停产或数据条件限制")
    elif any(marker in text for marker in MID_RISK_MARKERS) or card_feasibility == "low":
        risk_level = "中"
        reasons.append("预算、工期或实施条件需要进一步确认")
    else:
        risk_level = "低"
    if cycle in ("长期",) and risk_level == "低":
        risk_level = "中"
        reasons.append("实施周期较长，需要分期验证")
    if budget_fit <= 0.3:
        reasons.append("预算与方案档位不匹配")

    feasibility_score = round(
        0.35 * budget_fit
        + 0.30 * customer_fit
        + 0.20 * {"high": 1.0, "medium": 0.6, "low": 0.3}.get(card_feasibility, 0.5)
        + 0.15 * {"低": 1.0, "中": 0.6, "高": 0.2}.get(risk_level, 0.5),
        4,
    )
    data_readiness, data_note = _data_readiness(requirement, qualification)
    # P0 fix: no DCS on site -> data readiness is capped low regardless of other systems.
    no_dcs = requirement is not None and "无DCS" in detect_constraints(requirement)
    requires_dcs = bool(data.get("requires_dcs"))
    if no_dcs:
        data_readiness = min(data_readiness, 0.2)
        data_note = "低（现场无DCS，需先补齐计量与关键参数采集）"
    card_feasibility_score = {"high": 1.0, "medium": 0.6, "low": 0.3}.get(card_feasibility, 0.5)
    technical_risk = round(1.0 - (0.6 * card_feasibility_score + 0.4 * data_readiness), 4)
    # Phase 6 task 4: industrial procurement decision model (qualitative levels only).
    investment_level = {"低": "低", "中": "中", "高": "高"}.get(str(data.get("budget_range") or "")[:1], "中")
    implementation_period = cycle
    if any(marker in text for marker in ("不能停产", "不停产")):
        operation_impact = "高（改动可能影响连续生产）"
    elif cycle in ("短周期验证", "短周期"):
        operation_impact = "低（可利用检修窗口完成）"
    else:
        operation_impact = "中（需分段实施与协调运行）"
    data_preparation_cost = "低" if data_readiness >= 0.8 else ("中" if data_readiness >= 0.5 else "高")
    technical_dependency = "低" if card_feasibility == "high" else ("中" if card_feasibility == "medium" else "高")
    problem = str(getattr(requirement, "problem", "") or "")
    goal = str(getattr(requirement, "goal", "") or "")
    if any(marker in problem + goal for marker in ("停机", "故障", "运转")):
        business_priority = "高（直接影响产量与交付）"
    elif any(marker in problem + goal for marker in ("能耗", "煤耗", "电耗", "节能")):
        business_priority = "中（影响成本与达标）"
    else:
        business_priority = "中（影响稳定性与管理效率）"

    status = str(data.get("status") or "")
    if no_dcs and requires_dcs:
        recommendation, rec_reason = "备选", "方案依赖既有DCS数据，当前数据条件不足，降级为备选并先补数据"
    elif status == "当前推荐":
        recommendation, rec_reason = "推荐", "证据接地且预算、风险与实施条件匹配"
    elif status == "暂不推荐":
        recommendation, rec_reason = "暂缓", "投资规模或实施风险较高，证据与条件尚不满足"
    else:
        recommendation, rec_reason = "备选", "条件基本可行，但需要补充数据或调整范围后再评估"
    if recommendation == "推荐":
        recommended_strategy = "优先推进：范围可控、周期较短，可先在检修窗口内完成评估"
    elif recommendation == "备选":
        recommended_strategy = "列为备选：先补齐数据与范围，再进入评估"
    else:
        recommended_strategy = "暂缓：投资规模或实施风险较高，先做低投入诊断"

    return {
        "budget_fit": round(budget_fit, 4),
        "investment_level": investment_level,
        "implementation_period": implementation_period,
        "operation_impact": operation_impact,
        "data_preparation_cost": data_preparation_cost,
        "technical_dependency": technical_dependency,
        "business_priority": business_priority,
        "recommended_strategy": recommended_strategy,
        "implementation_cycle": cycle,
        "risk_level": risk_level,
        "customer_fit": round(customer_fit, 4),
        "data_readiness": round(data_readiness, 4),
        "data_readiness_note": data_note,
        "requires_dcs": requires_dcs,
        "blocked_by_no_dcs": bool(no_dcs and requires_dcs),
        "technical_risk": technical_risk,
        "feasibility_score": feasibility_score,
        "recommendation": recommendation,
        "recommendation_reason": rec_reason,
        "reasons": reasons,
    }


def attach(plan: list[dict[str, Any]], requirement: Any, qualification: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Attach the feasibility object to every candidate dict (mutates a copy)."""
    enriched: list[dict[str, Any]] = []
    for item in plan or []:
        copy = dict(item)
        copy["feasibility_detail"] = assess(candidate=item, requirement=requirement, qualification=qualification)
        enriched.append(copy)
    return enriched
