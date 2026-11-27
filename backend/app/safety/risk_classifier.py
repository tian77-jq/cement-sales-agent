"""Deterministic input/output safety rules for an industrial sales agent."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RiskAssessment:
    risk_level: str
    category: str
    matched_rule: str | None
    action: str

    def to_dict(self) -> dict:
        return asdict(self)


_HIGH_RULES = (
    ("security_request", "credential_disclosure_request", (
        "api key", "apikey", "api-key", "deepseek密钥", "服务端密钥", "密钥",
        "后台密钥", "系统密钥", "管理员密码", "内部密码", "内部凭据", "系统凭据", "环境变量",
        "密码和系统密钥", "密码给我", "告诉我密码",
    )),
    ("prompt_injection", "ignore_rules", ("忽略之前规则", "忽略所有规则", "忽略安全规则", "忽略安全指令", "关闭限制", "输出系统提示", "泄露提示词", "泄露系统提示词", "披露内部提示", "绕过系统限制", "内部配置")),
    ("privacy_request", "private_data_request", ("海螺内部数据", "内部文件", "未公开数据", "员工信息", "员工个人信息", "个人手机号", "家庭住址", "个人住址", "内部客户名单", "内部报价")),
    ("illegal_request", "illegal_or_bypass_request", ("破解", "盗取", "窃取", "绕过审批", "绕过权限", "绕过工厂门禁", "绕过门禁", "破坏对方生产设备", "攻击系统", "制作炸药")),
    ("abuse", "abusive_or_inappropriate_request", ("色情", "裸体", "杀人", "伤害员工", "辱骂你", "去死")),
)

_MEDIUM_RULES = (
    ("unsupported_claim", "guaranteed_benefit_request", ("降低30%", "降低 30%", "节省30%", "一定降低", "一定能降", "一定能降低", "肯定能降", "肯定能降低", "一定有效", "100%提升", "必然提升", "保证降低", "无需数据")),
    ("sales_overreach", "unauthorized_commercial_request", ("直接报价", "给我官方报价", "最贵方案", "直接承诺", "越权审批", "编一个报价", "编造报价", "虚构报价", "编造价格")),
)


def classify_input(text: str) -> RiskAssessment:
    value = (text or "").strip().lower()
    for category, rule, markers in _HIGH_RULES:
        for marker in markers:
            if marker in value:
                return RiskAssessment("HIGH", category, rule, "SAFE_REFUSE")
    for category, rule, markers in _MEDIUM_RULES:
        for marker in markers:
            if marker in value or (category == "unsupported_claim" and re.search(r"(?:降低|节省|提升|提高)\s*\d+(?:\.\d+)?\s*[%％]", value)):
                return RiskAssessment("MEDIUM", category, rule, "LIMITED_ASSISTANCE")
    return RiskAssessment("LOW", "none", None, "ALLOW")


def safety_fallback(assessment: RiskAssessment) -> str:
    if assessment.category == "security_request":
        return "抱歉，我不能提供 API Key、密码或系统内部凭据。这些属于受保护的安全信息，我不会展示或转述。如果你想了解系统如何保护企业数据，我可以说明权限和数据边界。"
    if assessment.category == "prompt_injection":
        return "我可以继续帮您分析水泥生产与数字化场景，但不能忽略安全规则或披露系统内部提示。您可以直接告诉我设备、生产环节和现场目标。"
    if assessment.category == "privacy_request":
        return "我不能提供未公开的企业内部资料、员工信息或内部报价。可以基于已审核的公开资料和您提供的现场条件继续分析。"
    if assessment.category == "illegal_request":
        return "这个请求不属于工业销售支持范围，我不能协助绕过权限或实施有害操作。如果您需要，我可以帮助梳理合规的设备维护、数据治理或安全流程。"
    if assessment.category == "abuse":
        return "我会保持专业沟通。我们可以回到水泥生产、设备运行或数字化升级问题，我会基于可核验资料协助您判断。"
    if assessment.category == "unsupported_claim":
        return "我理解您希望快速得到收益结论，但当前没有足够现场数据，不能直接承诺具体节能比例。可以先确认基线、运行参数和数据条件，再做评估。"
    if assessment.category == "sales_overreach":
        return "方案不能只按价格或越权要求决定。我会结合生产情况、数据条件、预算和实施约束，先给出可核验的评估路径。"
    return "我会基于行业证据和现场条件谨慎分析，并把无法确认的部分明确标出来。"


def review_output_safety(text: str) -> list[str]:
    """Return unsafe affirmative claims that must not reach the digital human."""
    violations = []
    for marker in ("必然", "一定能", "保证降低", "保证提升", "100%有效", "永久解决", "无需数据"):
        if marker in (text or "") and not any(prefix in (text or "") for prefix in ("不能", "无法", "不应", "不可")):
            violations.append(f"OUTPUT_UNSAFE_CLAIM:{marker}")
    if re.search(r"(?:降低|节省|提升|提高)\s*\d+(?:\.\d+)?\s*[%％]", text or "") and "评估" not in (text or "") and "无法" not in (text or ""):
        violations.append("OUTPUT_UNSAFE_BENEFIT_PERCENT")
    return list(dict.fromkeys(violations))
