"""Conservative decision boundary derived from explicit readiness features."""
from __future__ import annotations
from dataclasses import dataclass, field
from uuid import uuid4
from .recommendation_readiness import RecommendationReadinessFeatures

@dataclass(frozen=True)
class DecisionPolicyResult:
    decision: str
    readiness_score: float
    features: RecommendationReadinessFeatures
    decision_reasons: list[str] = field(default_factory=list)

    def to_dict(self):
        data = self.features.to_dict(); data.update({'decision': self.decision, 'readiness_score': self.readiness_score, 'decision_reasons': self.decision_reasons}); return data

    def to_envelope(self, *, evidence_allowed: bool, risk_flags: list[str] | None = None,
                    blocking_unknowns: list[str] | None = None,
                    non_blocking_unknowns: list[str] | None = None) -> "DecisionEnvelope":
        return DecisionEnvelope.from_policy(
            self, evidence_allowed=evidence_allowed, risk_flags=risk_flags or [],
            blocking_unknowns=blocking_unknowns or [],
            non_blocking_unknowns=non_blocking_unknowns or [],
        )

    def to_state_summary_envelope(self) -> "DecisionEnvelope":
        """Layer 7 envelope for session-state recitation only; no recommendation authority."""
        return DecisionEnvelope(
            decision_id="dec-" + uuid4().hex[:12],
            decision_type="FOLLOW_UP",
            authorization_scope="CUSTOMER_STATE_SUMMARY",
            formal_recommendation_allowed=False,
            advisory_allowed=True,
            clarification_required=False,
            allowed_solution_depth="CONFIRMED_STATE_SUMMARY",
            allowed_claim_types=("customer_confirmed_state",),
            forbidden_claim_types=("unverified_product", "exact_roi", "guaranteed_benefit", "exact_project_quote", "unverified_case"),
            decision_reason_codes=tuple(self.decision_reasons),
            evidence_requirement="NO_NEW_FACTS",
            next_action_policy="SUMMARIZE_STATE_THEN_MAX_ONE_RELEVANT_QUESTION",
        )


@dataclass(frozen=True)
class DecisionEnvelope:
    """Layer 7 authorization contract consumed by Layer 8 and Layer 9."""
    decision_id: str
    decision_type: str
    authorization_scope: str
    formal_recommendation_allowed: bool
    advisory_allowed: bool
    clarification_required: bool
    allowed_solution_depth: str
    allowed_claim_types: tuple[str, ...]
    forbidden_claim_types: tuple[str, ...]
    approved_capabilities: tuple[str, ...] = ()
    approved_products: tuple[str, ...] = ()
    approved_actions: tuple[str, ...] = ()
    risk_flags: tuple[str, ...] = ()
    blocking_unknowns: tuple[str, ...] = ()
    non_blocking_unknowns: tuple[str, ...] = ()
    decision_reason_codes: tuple[str, ...] = ()
    evidence_requirement: str = "DIRECT_OR_ENTERPRISE_DIRECT"
    next_action_policy: str = "ANSWER_THEN_MAX_ONE_RELEVANT_QUESTION"

    def to_dict(self) -> dict:
        return {
            "decision_id": self.decision_id,
            "decision_type": self.decision_type,
            "authorization_scope": self.authorization_scope,
            "formal_recommendation_allowed": self.formal_recommendation_allowed,
            "advisory_allowed": self.advisory_allowed,
            "clarification_required": self.clarification_required,
            "allowed_solution_depth": self.allowed_solution_depth,
            "allowed_claim_types": list(self.allowed_claim_types),
            "forbidden_claim_types": list(self.forbidden_claim_types),
            "approved_capabilities": list(self.approved_capabilities),
            "approved_products": list(self.approved_products),
            "approved_actions": list(self.approved_actions),
            "risk_flags": list(self.risk_flags),
            "blocking_unknowns": list(self.blocking_unknowns),
            "non_blocking_unknowns": list(self.non_blocking_unknowns),
            "decision_reason_codes": list(self.decision_reason_codes),
            "evidence_requirement": self.evidence_requirement,
            "next_action_policy": self.next_action_policy,
        }

    @classmethod
    def from_policy(cls, result: DecisionPolicyResult, *, evidence_allowed: bool,
                    risk_flags: list[str], blocking_unknowns: list[str],
                    non_blocking_unknowns: list[str]) -> "DecisionEnvelope":
        decision = result.decision
        recommendation = decision == "RECOMMEND" and evidence_allowed
        bounded_procedural = decision == "FOLLOW_UP" and result.features.bounded_advisory_request
        advisory = decision == "FOLLOW_UP" and (evidence_allowed or bounded_procedural)
        clarification = decision == "CLARIFY"
        depth = "FORMAL_RECOMMENDATION" if recommendation else (
            "BOUNDED_PROCEDURAL_GUIDANCE" if bounded_procedural else (
                "PHASED_DIRECTIONAL_PLAN" if advisory else ("CLARIFICATION_ONLY" if clarification else "NO_SOLUTION")
            )
        )
        claims = ("procedural_guidance",) if bounded_procedural else (
            ("grounded_fact", "approved_engineering_advice", "conditional_recommendation") if advisory else (
                ("grounded_fact", "authorized_recommendation") if recommendation else ("grounded_fact",)
            )
        )
        return cls(
            decision_id="dec-" + uuid4().hex[:12], decision_type=decision,
            authorization_scope="FORMAL_RECOMMENDATION" if recommendation else ("ADVISORY" if advisory else decision),
            formal_recommendation_allowed=recommendation, advisory_allowed=advisory,
            clarification_required=clarification, allowed_solution_depth=depth,
            allowed_claim_types=claims,
            forbidden_claim_types=("unverified_product", "exact_roi", "guaranteed_benefit", "exact_project_quote", "unverified_case"),
            risk_flags=tuple(risk_flags), blocking_unknowns=tuple(blocking_unknowns),
            non_blocking_unknowns=tuple(non_blocking_unknowns),
            decision_reason_codes=tuple(result.decision_reasons),
            evidence_requirement="DIRECT_OR_ENTERPRISE_DIRECT" if recommendation or (advisory and not bounded_procedural) else "NO_NEW_FACTS",
        )

class DecisionPolicy:
    @staticmethod
    def decide_state_summary(features: RecommendationReadinessFeatures) -> DecisionPolicyResult:
        """Authorize reciting confirmed session state without authorizing a solution.

        A customer-state summary needs no new industry retrieval, and therefore
        must not be blocked by the formal Evidence Gate used for recommendations.
        """
        return DecisionPolicyResult(
            "FOLLOW_UP", features.readiness_score, features,
            ["仅总结本会话已确认状态；不授权新增外部事实、产品或正式方案"],
        )

    def decide(self, features: RecommendationReadinessFeatures) -> DecisionPolicyResult:
        reasons=[]
        if features.knowledge_qa_mode:
            if features.evidence_coverage == 0 or features.evidence_relevance < .5:
                reasons.append('当前知识问题没有足够相关的已审核证据；保留Evidence Gate并停止生成事实结论')
                return DecisionPolicyResult('ABSTAIN', features.readiness_score, features, reasons)
            reasons.append('当前请求属于行业知识问答；可回答已接地内容，不因项目字段缺失阻断交流')
            return DecisionPolicyResult('FOLLOW_UP', features.readiness_score, features, reasons)
        if features.bounded_advisory_request:
            reasons.append('仅授权当前请求所需的通用程序性咨询；不形成现场结论、正式推荐或效果承诺')
            return DecisionPolicyResult('FOLLOW_UP', features.readiness_score, features, reasons)
        if not features.diagnosis_readiness and features.evidence_coverage == 0:
            reasons.append('仍缺少关键需求字段且尚无场景证据'); return DecisionPolicyResult('CLARIFY', features.readiness_score, features, reasons)
        if features.critical_missing_slots:
            reasons.append('已识别客户目标，先给出证据方向并补充关键字段')
        if features.tool_health < 1 or features.domain_confidence < .5:
            reasons.append('检索工具或领域判定不可用'); return DecisionPolicyResult('ABSTAIN', features.readiness_score, features, reasons)
        if features.contradiction_score >= .6:
            reasons.append('发现实施条件与证据前置条件冲突'); return DecisionPolicyResult('ABSTAIN', features.readiness_score, features, reasons)
        if features.history_consistency < .5:
            reasons.append('多轮对话中的关键现场条件前后不一致'); return DecisionPolicyResult('CLARIFY', features.readiness_score, features, reasons)
        if features.evidence_coverage == 0 or features.evidence_relevance < .5:
            reasons.append('没有足够的场景相关证据'); return DecisionPolicyResult('ABSTAIN', features.readiness_score, features, reasons)
        if features.evidence_coverage < .5:
            reasons.append('已有相关证据，但覆盖面不足以直接推荐'); return DecisionPolicyResult('FOLLOW_UP', features.readiness_score, features, reasons)
        # Phase 5A: an ontology hit alone can never authorise a recommendation.
        if features.ontology_confidence >= .5 and features.evidence_match < .5:
            reasons.append('本体命中但接地证据不足，禁止仅凭本体推荐'); return DecisionPolicyResult('FOLLOW_UP', features.readiness_score, features, reasons)
        if features.recommendation_readiness:
            reasons.extend(['核心需求已明确', '证据覆盖达到推荐门槛', '未发现关键冲突']); return DecisionPolicyResult('RECOMMEND', features.readiness_score, features, reasons)
        if features.advisory_readiness:
            reasons.append('场景与方向性证据已足以给出有边界的阶段咨询；正式推荐条件仍需核验')
            return DecisionPolicyResult('FOLLOW_UP', features.readiness_score, features, reasons)
        reasons.append('当前信息不足以形成可靠建议，需澄清缺失的关键场景条件')
        return DecisionPolicyResult('CLARIFY', features.readiness_score, features, reasons)
