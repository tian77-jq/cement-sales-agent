"""Auditable recommendation readiness features (0..1), independent of wording."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any

@dataclass(frozen=True)
class RecommendationReadinessFeatures:
    entity_completeness: float
    goal_completeness: float
    context_completeness: float
    evidence_coverage: float
    retrieval_confidence: float
    evidence_relevance: float
    contradiction_score: float
    critical_missing_slots: list[str]
    optional_missing_slots: list[str]
    domain_confidence: float
    tool_health: float
    history_consistency: float
    readiness_score: float
    # Phase 5A ontology/graph features (additive, default 0 keeps old callers valid).
    ontology_confidence: float = 0.0
    graph_path_score: float = 0.0
    evidence_match: float = 0.0
    rule_match: float = 0.0
    missing_information: float = 0.0
    diagnosis_readiness: bool = False
    advisory_readiness: bool = False
    recommendation_readiness: bool = False
    missing_information_criticality: list[dict[str, str]] = field(default_factory=list)
    bounded_advisory_request: bool = False
    knowledge_qa_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["missing_information_criticality"] = list(self.missing_information_criticality)
        return data

def _clamp(value: float) -> float: return max(0.0, min(1.0, value))

def _ontology_value(ontology, key: str) -> float:
    if ontology is None:
        return 0.0
    value = ontology.get(key) if isinstance(ontology, dict) else getattr(ontology, key, None)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _rule_match(ontology, evidence) -> float:
    if ontology is None or not evidence:
        return 0.0
    rule_ids = (ontology.get("rule_ids") if isinstance(ontology, dict) else getattr(ontology, "rule_ids", None)) or []
    if not rule_ids:
        return 0.0
    text = " ".join(item.content for item in evidence)
    ontology_terms = []
    for key in ("possible_causes", "solution_directions", "required_data"):
        values = (ontology.get(key) if isinstance(ontology, dict) else getattr(ontology, key, None)) or []
        ontology_terms.extend(str(v) for v in values)
    return 1.0 if any(term and (term in text or term[:2] in text) for term in ontology_terms) else 0.0


def compute_readiness(requirement, evidence, *, retrieval_available: bool, retrieval_error: str | None = None, history_consistency: float = 1.0, ontology=None, bounded_advisory_request: bool = False, knowledge_qa_mode: bool = False) -> RecommendationReadinessFeatures:
    entity = sum(bool(getattr(requirement, field, None)) for field in ('industry', 'process_stage', 'equipment')) / 3
    goal = 1.0 if requirement.goal else 0.0
    critical = list(requirement.missing_fields)
    # Context is scenario-dependent: data/system constraints matter once the core is known.
    context_fields = (requirement.current_system, requirement.available_data)
    context = sum(bool(x) for x in context_fields) / len(context_fields)
    if requirement.constraints: context = min(1.0, context + 0.25)
    domains = [x.domain or x.metadata.get('domain') for x in evidence]
    domain_confidence = 1.0 if getattr(requirement, 'industry', None) in ('水泥建材', '水泥') else 0.0
    domain_purity = sum(x == 'cement_industry' for x in domains) / len(domains) if domains else 0.0
    relevance = sum(_is_relevant(x, requirement) for x in evidence) / len(evidence) if evidence else 0.0
    coverage = min(1.0, len(evidence) / 3) * relevance
    scores = [x.score for x in evidence if x.score is not None]
    score_signal = _clamp((max(scores) if scores else 0.0) * 2)
    retrieval_confidence = _clamp(0.55 * score_signal + 0.25 * domain_purity + 0.20 * (1.0 if len(evidence) >= 2 else 0.0))
    contradiction = _contradiction(evidence, requirement)
    tool = 1.0 if retrieval_available and not retrieval_error else 0.0
    optional = [] if context >= 1 else ['现场数据或已有系统']
    score = _clamp(0.18*entity + 0.15*goal + 0.12*context + 0.20*coverage + 0.12*retrieval_confidence + 0.10*relevance + 0.05*domain_confidence + 0.04*tool + 0.04*history_consistency + 0.10*(1-contradiction))
    ontology_confidence = _ontology_value(ontology, "ontology_confidence")
    graph_path_score = _ontology_value(ontology, "graph_path_score")
    evidence_match = 1.0 if (evidence and relevance > 0) else 0.0
    rule_match = _rule_match(ontology, evidence)
    missing_information = _clamp(len(critical) / 4)
    diagnosis_ready = bool(requirement.problem and (requirement.process_stage or requirement.equipment) and requirement.goal)
    evidence_advisory_ready = bool(
        diagnosis_ready and coverage > 0 and relevance >= 0.5
        and contradiction < 0.6 and history_consistency >= 0.5 and tool >= 1.0
    )
    bounded_advisory_ready = bool(
        bounded_advisory_request and contradiction < 0.6
        and history_consistency >= 0.5 and tool >= 1.0
    )
    advisory_ready = evidence_advisory_ready or bounded_advisory_ready
    recommendation_ready = bool(
        advisory_ready and score >= 0.72 and not optional and coverage >= 0.5
    )
    criticality = [
        {"field": slot, "criticality": "BLOCKING", "blocks": "diagnosis/advisory"}
        for slot in critical
    ]
    if optional:
        criticality.append({"field": "现场数据或已有系统", "criticality": "IMPORTANT", "blocks": "formal_recommendation"})
    return RecommendationReadinessFeatures(
        entity, goal, context, coverage, retrieval_confidence, relevance,
        contradiction, critical, optional, domain_confidence, tool,
        history_consistency, score, ontology_confidence, graph_path_score,
        evidence_match, rule_match, missing_information, diagnosis_ready,
        advisory_ready, recommendation_ready, criticality,
        bounded_advisory_request=bounded_advisory_ready,
        knowledge_qa_mode=knowledge_qa_mode,
    )

def _is_relevant(item, requirement) -> float:
    text = item.content
    anchors = {
        '能耗偏高': ('能耗','能源','煤耗','电耗'),
        '设备频繁停机或故障': ('故障','运维','维修','监测','巡检','预测性维护','检修','停机','设备状态'),
        '产品质量或指标波动': ('质量','检测','强度'),
    }.get(requirement.problem, ('水泥','熟料','回转窑','数字化'))
    return 1.0 if any(x in text for x in anchors) and any(x in text for x in ('水泥','熟料','回转窑','生料','烧成')) else 0.0

def _contradiction(evidence, requirement) -> float:
    text = ' '.join(x.content for x in evidence)
    facts = ' '.join(requirement.site_facts.values()) if hasattr(requirement, 'site_facts') else ''
    if ('没有DCS' in facts or '无DCS' in facts) and ('已有DCS' in text or 'DCS系统' in text): return 0.8
    if ('不能联网' in facts or '不允许外网' in facts) and ('云端' in text or '持续联网' in text): return 0.8
    return 0.0
