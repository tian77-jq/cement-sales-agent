"""Bounded, auditable query expansion driven by the cement ontology.

Expansion only widens retrieval vocabulary. It never adds claims, never changes
the Evidence Gate, and never rewrites Knowledge-Base metadata.
"""
from __future__ import annotations

from typing import Any

from app.knowledge.ontology import CementOntology, load_ontology


def _join(*values: Any) -> str:
    return " ".join(str(v) for v in values if v)


def expansion_terms(requirement: Any, focus: str | None = None, ontology: CementOntology | None = None) -> list[str]:
    o = ontology or load_ontology()
    stage = o.stage_of_label(getattr(requirement, "process_stage", None))
    equipment = o.equipment_of_label(getattr(requirement, "equipment", None))
    capability_text = _join(
        getattr(requirement, "goal", None),
        focus,
        getattr(requirement, "conversation_summary", None),
        " ".join(getattr(requirement, "site_facts", {}) or {}),
    )
    capabilities = o.match_capabilities(capability_text)
    return o.expand(
        problem_internal=getattr(requirement, "problem", None),
        stage_canonical=stage,
        equipment_canonical=equipment,
        capabilities=capabilities,
    )


def expand_query(
    base_query: str,
    requirement: Any,
    *,
    focus: str | None = None,
    ontology: CementOntology | None = None,
    limit: int = 10,
) -> tuple[str, list[str]]:
    """Return (expanded_query, expansion_terms) with focus kept intact."""
    terms = expansion_terms(requirement, focus, ontology)[:limit]
    parts = [base_query]
    if focus:
        parts.append(focus)
    parts.extend(terms)
    deduped = list(dict.fromkeys(part for part in parts if part))
    return "；".join(deduped), terms


# ---------------------------------------------------------------------------
# KB-safe retrieval vocabulary (Competition Hardening Phase).
#
# The read-only Knowledge API applies a domain guard that rejects queries whose
# wording is dominated by vocabulary outside its cement lexicon. Verified on
# 2026-09 against the live API:
#   rejected: 产能 / 生产效率 / 设备 / 故障 / 质量 / 稳定性 / 自动化 / 智能 /
#             控制 / 工艺参数 / 热工制度 / 燃烧控制 / 数据治理 / 预测性维护 ...
#   accepted: 产量 / 台时产量 / 运转率 / 煤耗 / 电耗 / 熟料 / 停机 / 振动 /
#             非计划停机 / 预热器 / 篦冷机 / 回转窑 / 烧成 / 粉磨 / 矿山 / 能效
#
# Internal ontology labels such as "产能或生产效率问题" trip the guard, which
# used to dead-end every later turn of a conversation. We never modify the
# Knowledge API or Retrieval V2.4C: we only choose wording the guard accepts,
# and only on the fallback path, so the primary query stays unchanged.
# ---------------------------------------------------------------------------
KB_SAFE_PROBLEM_TERMS: dict[str, str] = {
    "能耗偏高": "煤耗 电耗 能耗",
    "设备频繁停机或故障": "停机 振动 非计划停机",
    "产品质量或指标波动": "熟料 烧成 预热器",
    "产能或生产效率问题": "产量 台时产量 运转率",
    "生产自动化不足": "DCS MES 能效",
    # Keep mining digitization retrieval inside the cement/mining corpus. The
    # previous fallback only emitted DCS/MES/energy vocabulary, so approved
    # mining fixture evidence could never be found for mining scenarios.
    "生产自动化不足·矿山": "矿山 数字化矿山 采矿 配矿 爆破 运输调度",
}

KB_SAFE_GOAL_TERMS: dict[str, str] = {
    "节能降耗": "煤耗 电耗 能效",
    "降低非计划停机": "停机 运转率",
    "提高质量稳定性": "熟料 烧成",
    "提高产能": "产量 运转率",
    "提升生产自动化与智能制造能力": "DCS MES",
    "评估生产优化方案": "烧成 粉磨",
}

# Tokens that make the guard reject an otherwise reasonable query.
KB_GUARD_UNSAFE = (
    "产能", "生产效率", "设备", "故障", "质量", "稳定性", "自动化", "智能",
    "控制", "工艺参数", "热工制度", "燃烧控制", "过程参数", "质量指标",
    "预测性维护", "数据治理", "提升",
)


def kb_unsafe(text: str) -> bool:
    """True when the wording contains vocabulary the domain guard rejects."""
    return any(token in text for token in KB_GUARD_UNSAFE)


def kb_safe_queries(requirement: Any, focus: str | None = None, limit: int = 3) -> list[str]:
    """Ordered, de-duplicated cement queries the domain guard accepts.

    Only the fallback path uses these; the primary query is untouched.
    """
    stage = getattr(requirement, "process_stage", None)
    equipment = getattr(requirement, "equipment", None)
    problem = getattr(requirement, "problem", None) or ""
    problem_terms = KB_SAFE_PROBLEM_TERMS.get(problem, "")
    # The generic "production automation" mapping is suitable for plant-wide
    # DCS/MES questions, but not for a mining-stage request. Preserve the
    # stage/equipment relation and expose the terms used by approved mining
    # evidence without relaxing source approval or Evidence Gate behavior.
    if stage == "矿山" and problem == "生产自动化不足":
        problem_terms = "矿山 数字化矿山 采矿 配矿 爆破 运输调度"
    goal_terms = KB_SAFE_GOAL_TERMS.get(getattr(requirement, "goal", None) or "", "")
    focus_terms = focus if focus and not kb_unsafe(focus) else ""
    anchor = "水泥 " + "；".join(str(v) for v in (stage, equipment) if v)
    candidates = [
        "；".join(part for part in (anchor, problem_terms, goal_terms, focus_terms) if part),
        "；".join(part for part in (anchor, problem_terms) if part),
        anchor,
    ]
    ordered = [c for c in dict.fromkeys(candidates) if c and c.strip() != "水泥"]
    return ordered[:limit]
