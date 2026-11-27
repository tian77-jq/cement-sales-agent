"""TongBot dialogue persona: stage-aware wording for a cement sales engineer.

The persona controls phrasing only. It never supplies industry facts, never
changes the requirement, retrieval, Evidence Gate or decision policy, and never
names a capability that the Sales Reasoning Layer did not ground in evidence.

Five situations produce different openings so the demo does not repeat the same
"您好，我是砼小智……" template every turn:

    first_contact  首次交流
    diagnosis      需求诊断（补充核心字段）
    solution       方案分析（已有证据、可给方向）
    follow_up      追问（证据或条件仍不足）
    summary        总结（本轮问诊收敛）
"""
from __future__ import annotations

from typing import Any

SITUATIONS = ("first_contact", "diagnosis", "solution", "follow_up", "summary")

GREETING = "您好，我是砼小智，水泥建材行业的智能销售工程师。"

OPENINGS: dict[str, tuple[str, ...]] = {
    "first_contact": (
        "您好，我是砼小智，水泥建材行业的智能销售工程师。先不急着推荐产品，我想把现场情况弄清楚。",
        "您好，我是砼小智。我按现场工程师的方式，先了解您这条产线真正卡在哪一步。",
    ),
    "diagnosis": (
        "好的，我们先把现场条件对齐。",
        "明白，这个问题在水泥厂不算少见，我按现场工程的方式问几个关键点。",
        "收到。为了不给错方向，我先把边界条件问清楚。",
    ),
    "solution": (
        "我把您说的情况和行业资料放在一起看了，按现场工程的顺序讲。",
        "按现场工程师的算法，先看问题、再看原因和需要的数据。",
        "结合目前掌握的现场条件，比较匹配的方向是这样。",
    ),
    "follow_up": (
        "我们把范围再收窄一点。",
        "这一轮还不到能给具体建议的程度，先把缺口补上。",
    ),
    "summary": (
        "这一轮先汇总到这里。",
        "本轮问诊先告一段落。",
    ),
}

CONFIRMATIONS = {
    "data": "我先帮您梳理一下目前能拿到的数据情况。",
    "stop": "考虑到您不能停产，实施窗口需要先确认。",
    "budget": "根据您提到的预算范围，我把投入档位对齐一下。",
    "system": "我先确认一下现场已有的系统条件。",
}

PROMPT_LEADS = (
    "接下来先确认一个问题：",
    "先对齐一个关键信息：",
    "有个前提得先问清楚：",
)

# Customer-service clichés that do not sound like a cement sales engineer.
SERVICE_CLICHES = ("亲，", "亲爱的客户", "很抱歉给您带来不便", "感谢您的咨询", "请问有什么可以帮您", "为您服务")


def situation_for(session: Any, *, allowed: bool, evidence_present: bool, pending_question: bool) -> str:
    if not getattr(session, "turns", None):
        return "first_contact"
    requirement = getattr(session, "requirement", None)
    if allowed:
        return "solution"
    if getattr(requirement, "missing_fields", None):
        return "diagnosis"
    if not pending_question:
        return "summary"
    if not evidence_present:
        return "follow_up"
    return "diagnosis"


class DialoguePersona:
    """Deterministic, rotating, stage-aware phrasing."""

    def _index(self, session: Any, situation: str) -> int:
        turns = len(getattr(session, "turns", None) or [])
        return (turns + len(situation)) % max(1, len(OPENINGS.get(situation, (1,))))

    def opening(self, session: Any, situation: str) -> str:
        variants = OPENINGS.get(situation) or OPENINGS["follow_up"]
        line = variants[self._index(session, situation) % len(variants)]
        if not getattr(session, "turns", None) and "您好" not in line:
            line = GREETING + line
        return line

    def confirmation(self, session: Any) -> str | None:
        keys = getattr(session, "memory", None) or {}
        constraints = " ".join(keys.get("constraints") or []) if isinstance(keys, dict) else ""
        if "不能停产" in constraints:
            return CONFIRMATIONS["stop"]
        if any(marker in constraints for marker in ("预算", "万元")):
            return CONFIRMATIONS["budget"]
        if any(marker in constraints for marker in ("无DCS", "数据不足", "只有纸质")):
            return CONFIRMATIONS["data"]
        return None

    def prompt_lead(self, session: Any) -> str:
        turns = len(getattr(session, "turns", None) or [])
        return PROMPT_LEADS[turns % len(PROMPT_LEADS)]


def strip_service_cliches(text: str) -> str:
    value = str(text or "")
    for cliche in SERVICE_CLICHES:
        value = value.replace(cliche, "")
    return value


PERSONA = DialoguePersona()
