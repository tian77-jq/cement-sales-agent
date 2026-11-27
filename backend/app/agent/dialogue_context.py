"""Bounded discovery questions and traceable customer-provided site facts."""
from __future__ import annotations

import re

from app.prompts.dialogue_persona import PERSONA, situation_for, strip_service_cliches


def evidence_excerpt(content: object, terms: tuple[str, ...], width: int = 150) -> str:
    """Pick the most on-topic sentence of a retrieved passage for the spoken reply.

    Prefers sentences carrying the problem vocabulary and avoids passages that are mostly
    numbers (e.g. the financial tables of an annual report), so the demo quote reads like a
    relevant excerpt instead of a dumped table.
    """
    text = " ".join(str(content or "").split())
    if not text:
        return ""
    sentences = [s for s in re.split(r"(?<=[。；;!?！？])", text) if len(s.strip()) >= 12] or [text]

    def score(sentence: str) -> tuple[int, int]:
        return (sum(1 for term in terms if term in sentence), 0 if any(ch.isdigit() for ch in sentence) else 1)

    best = max(sentences, key=score)
    if score(best)[0] == 0:
        best = text
    return best.strip()[:width]

QUESTIONS = {
    "fault_detail": "您现场具体遇到什么情况？请举最近一次异常，说明设备、发生时间和对生产的影响。",
    "energy_baseline": "能耗偏高是煤耗、电耗还是综合能耗？目前有同产量条件下的对比记录吗？",
    "data": "目前能拿到哪些现场数据？例如温度、电流、振动记录，还是主要依靠人工台账？没有也可以直接说明。",
    "system": "这些记录目前保存在 DCS、MES、Excel 还是纸质台账中？是否允许导出？",
    "access": "现场是否允许外网连接？如果不允许，是否要求数据和分析都留在厂内？",
    "scope": "第一步希望覆盖哪些设备或产线？是否存在不能停产、预算或交付时间方面的限制？",
    "acceptance": "您希望用什么记录验收第一阶段效果？请说明最关注的指标和现有基线，没有基线也可以说明。",
    "transport_scope": "矿区车辆总数大约是多少？其中稳定上传位置的车辆有多少？",
    "transport_data": "目前车辆位置、运输任务和装卸状态分别通过什么方式记录，能否按车辆和班次对应起来？",
    "transport_terminal": "目前稳定上传位置的车辆大约有多少？对应终端型号是否集中在少数几种？",
}


def observe(session, message: str) -> None:
    req = session.requirement
    text = message.strip()
    selected = next((s for s in ("设备远程运维", "数字化矿山", "生产过程优化", "智能质量控制") if s in text), None)
    if selected:
        session.selected_direction = selected
    repeated = bool(session.turns and session.turns[-1]["user"] == text)
    vague = text in {"好", "好的", "继续", "不知道", "不清楚", "详细说说", "怎么做"} or repeated or (selected is not None and len(text) < 20)
    signals = {
        "data": ("数据", "传感器", "纸质", "台账", "温度", "电流", "定位", "记录", "终端"),
        "system": ("DCS", "MES", "ERP", "SCADA", "Excel", "系统", "纸质", "终端"),
        "access": ("联网", "外网", "内网", "厂内", "网络", "私有化"),
        "scope": ("预算", "万元", "工期", "不能停", "台设备", "个月", "车辆", "定位覆盖", "出矿"),
        "energy_baseline": ("煤耗", "电耗", "综合能耗", "基线"),
        "fault_detail": ("每周", "每月", "轴承", "跳停", "跳闸"),
        "acceptance": ("验收", "考核"),
    }
    for field, tokens in signals.items():
        if any(t in text for t in tokens):
            req.site_facts[field] = text


FOLLOWUP_QUESTIONS = {
    "fault_detail": "为了把范围定准，请再补充一个细节：最近一次异常发生在哪台设备、什么时候、影响多久？",
    "energy_baseline": "再确认一下能耗口径：是煤耗、电耗还是综合能耗？有同产量下的对比记录吗？",
    "data": "可以再具体一点吗？能提供哪些数据、大概多久一段、保存在哪里？没有也可以说明。",
    "system": "现场已有的系统（DCS/MES/PLC/台账）分别覆盖哪些环节？数据能导出吗？",
    "access": "现场网络与部署边界能否再确认一次：是否允许外网、是否要求数据留在厂内？",
    "scope": "第一步希望覆盖的产线或设备范围是什么？有没有预算、工期或不停产限制？",
    "acceptance": "第一阶段打算用什么记录验收？例如基线、数据覆盖率或质量稳定性。",
}


MAX_SITE_ASKS = 10  # bounded diagnosis: keeps asking longer than before, but still converges


def next_site_question(session) -> tuple[str | None, str | None]:
    mining_transport = session.requirement.problem == "运输调度问题" or (
        session.requirement.process_stage == "矿山" and session.requirement.equipment == "运输设备"
    )
    first = "energy_baseline" if session.requirement.problem == "能耗偏高" else "fault_detail"
    order = ("transport_scope", "transport_data", "transport_terminal", "scope", "acceptance") if mining_transport else (first, "data", "system", "access", "scope", "acceptance")
    site_asks = sum(1 for field in session.asked_fields if not str(field).startswith('core:'))
    if site_asks >= MAX_SITE_ASKS:
        session.pending_field = None
        return None, None
    for field in order:
        if field not in session.requirement.site_facts and field not in session.asked_fields:
            session.asked_fields.append(field)
            session.pending_field = field
            return field, QUESTIONS[field]
    # Multi-turn fix: once every field has been asked once, keep the diagnosis alive by
    # re-asking unanswered fields with a different phrasing (bounded retries) instead of
    # silently ending the conversation after ~3 rounds.
    for field in order:
        if field not in session.requirement.site_facts and session.asked_fields.count(field) < 3:
            session.asked_fields.append(field)
            session.pending_field = field
            return field, FOLLOWUP_QUESTIONS.get(field, QUESTIONS[field])
    session.pending_field = None
    return None, None


def wording(session, evidence, directions, question, allowed: bool, chain=None) -> str:
    req = session.requirement
    situation = situation_for(session, allowed=allowed, evidence_present=bool(evidence), pending_question=bool(question))
    lines = [PERSONA.opening(session, situation)]
    confirmation = PERSONA.confirmation(session)
    if confirmation:
        lines.append(confirmation)
    repeat = bool(session.turns and session.turns[-1]["user"] == session._current_message)
    if session.selected_direction:
        if repeat:
            lines.append("您再次提到这个方向，我把它收窄到现场落地条件。")
        lines.append(f"这轮围绕您选的“{session.selected_direction}”继续核对。")
    if chain is not None and getattr(chain, "scenario", None):
        scenario = chain.scenario
        lines.append(f"本轮匹配的行业场景：{scenario.get('name')}（{scenario.get('production_stage')}）。")
    summary = " / ".join(x for x in (req.process_stage, req.equipment, req.problem, req.goal) if x)
    if summary:
        lines.append("目前已记录的需求：" + summary + "。")
    if req.site_facts:
        # Quote user facts instead of converting uncertain statements into claims.
        site_fact_quotes = list(dict.fromkeys(str(value) for value in req.site_facts.values()))
        # A verbatim customer demand for a guaranteed outcome is not a safe
        # assistant claim. Preserve it in session memory, but describe the
        # topic neutrally in the customer-facing response.
        promise_terms = ("保证", "承诺", "确保")
        outcome_terms = ("节能", "节约", "降低", "减少", "提升", "提高", "改善", "效果")
        safe_site_fact_quotes = [
            value for value in site_fact_quotes
            if not (any(term in value for term in promise_terms) and any(term in value for term in outcome_terms))
        ]
        if safe_site_fact_quotes:
            lines.append("现场补充（客户原话）：" + "；".join(safe_site_fact_quotes)[:900])
        facts = '；'.join(req.site_facts.values())
        if any(t in facts for t in ('不能联网', '不允许外网', '仅内网')):
            lines.append('您明确了联网限制，下一步应先确认厂内数据获取和部署边界，再谈远程访问方式。')
        if any(t in facts for t in ('没有在线', '没有监测', '只有纸质')):
            lines.append('目前数据条件尚未确认可用，先整理已有台账和能提供的记录，再判断是否需要补充采集条件。')
        if '不能停产' in facts:
            lines.append('您提出不能停产，后续评估需要明确可用的检修窗口和现场审批条件。')
    if allowed:
        lines.append("这次找到的相关资料片段：")
        for i, item in enumerate(evidence[:2], 1):
            markers = ('运维', '运行维护', '设备实时监测', '停机', '振动') if session.selected_direction == '设备远程运维' or req.problem == '设备频繁停机或故障' else ('能耗', '能源', '煤耗', '回转窑', '熟料', '产量')
            excerpt = evidence_excerpt(item.content, markers)
            lines.append(f"[{i}] 《{item.document}》：原文节选“{excerpt}”")
        # Sales Reasoning Layer: never jump from problem to capability. The chain is
        # shown so the recommendation is traceable to cause, data and direction.
        if chain is not None and getattr(chain, "steps", None):
            lines.append("推理链（问题 → 原因分析 → 需要数据 → 解决方向 → 推荐能力）：")
            lines.extend(f"{i}. {step.step}：{step.content}" for i, step in enumerate(chain.steps, 1))
        elif directions:
            lines.append("资料支持继续评估的方向：" + "、".join(directions) + "。")
        lines.append("以上是资料中的能力或案例线索，是否适配您现场仍需确认，不能据此承诺节能比例、报价或直接调整设备参数。")
    elif not req.missing_fields:
        lines.append("本轮没有取得同时匹配现场问题、且可核验的证据，不做具体产品推荐。")
        if chain is not None and getattr(chain, "causes", None):
            lines.append("初步原因假设（尚不足以据此推荐能力）：" + "；".join(chain.causes) + "。")
        if chain is not None and getattr(chain, "required_data", None):
            lines.append("为避免空谈，建议先补齐以下可核验数据：" + "、".join(chain.required_data) + "。")
    if question:
        lines.append(PERSONA.prompt_lead(session) + question)
    else:
        lines.append("这一轮问诊先到这里。可将已记录条件整理给现场工程师，补齐未提供的数据、接口及验收基线后再评估；您也可以提供新的故障记录，或重置会话讨论另一条产线。")
    return strip_service_cliches("\n\n".join(lines))
