"""Layer 5 retrieval-need policy and scope-aware query normalization.

This is a deterministic policy helper inside the existing retrieval layer. It
does not score evidence, choose a decision, or add facts to a response.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

from app.prompts.company_profile import is_general_knowledge_question, is_general_opinion_request


@dataclass(frozen=True)
class RetrievalNeedDecision:
    decision: str
    semantic_intent: str
    reason: str
    retrieval_required: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CONCH_ALIASES = (
    "海螺水泥", "安徽海螺水泥", "安徽海螺水泥股份有限公司",
    "海螺集团", "海螺企业", "海螺", "conch",
)
_CONCH_FIT_MARKERS = (
    "有什么帮助", "有什么优势", "适不适合", "是否适合", "适合别墅", "适用于",
    "适用场景", "怎么用", "如何应用", "能用于", "能不能用", "推荐海螺", "适合", "匹配",
)
_CONCH_OVERVIEW_MARKERS = (
    "介绍", "了解", "产品概况", "主要业务", "主营业务", "水泥等级", "有哪些等级", "水泥品种", "产品应用", "应用领域",
    "有哪些水泥产品", "水泥产品有哪些",
)
_CONCH_COMPANY_MARKERS = (
    "介绍", "简介", "主营业务", "业务范围", "集团背景", "企业背景", "股份有限公司",
    "是什么公司", "经营历史", "发展历史", "有哪些业务",
)
_CONCH_PRODUCT_MARKERS = (
    "产品", "品种", "型号", "规格", "强度等级", "执行标准", "质量文件", "质量凭证",
    "检验报告", "性能参数", "包装形式", "产品认证", "产品目录",
)
_CONCH_SUPPLY_MARKERS = (
    "价格", "报价", "库存", "现货", "供应", "供货", "渠道", "经销商", "哪里买",
    "采购条件", "发货", "销售联系方式", "销售电话", "联系人", "有货",
)


def _mentions_conch(text: str, features: dict[str, Any]) -> bool:
    normalized = str(text or "").lower()
    if any(alias.lower() in normalized for alias in _CONCH_ALIASES):
        return True
    if str(features.get("resolved_purchase_brand") or "").strip().lower() in {"海螺", "conch"}:
        return True
    # A frequent ASR homophone is only normalized when cement/product context
    # is present; this avoids mapping unrelated companies or names to Conch.
    return "海罗" in normalized and any(
        marker in normalized for marker in ("水泥", "产品", "采购", "别墅", "建房")
    )


def _conch_request_intent(text: str, features: dict[str, Any]) -> str | None:
    if not _mentions_conch(text, features):
        return None
    if any(marker in text for marker in _CONCH_FIT_MARKERS):
        return "CONCH_PRODUCT_FIT"
    product_overview_scope = any(marker in text for marker in (
        "水泥产品", "产品概况", "水泥等级", "水泥品种", "企业的水泥",
        "海螺的水泥", "有哪些水泥", "哪些水泥品种", "有哪些水泥产品", "水泥产品有哪些",
    ))
    if product_overview_scope and not any(marker in text for marker in _CONCH_SUPPLY_MARKERS) and any(
        marker in text for marker in (*_CONCH_OVERVIEW_MARKERS, "查询", "检索")
    ):
        return "CONCH_PRODUCT_OVERVIEW"
    if any(marker in text for marker in _CONCH_SUPPLY_MARKERS):
        return "LOCAL_PURCHASE_AVAILABILITY"
    if any(marker in text for marker in _CONCH_PRODUCT_MARKERS):
        return "ENTERPRISE_PRODUCT_FACT"
    if any(marker in text for marker in _CONCH_COMPANY_MARKERS):
        return "ENTERPRISE_QUERY"
    return None


_META = {
    "IDENTITY_QUERY": "SELF_IDENTITY",
    "CAPABILITY_QUERY": "CAPABILITY_QUERY",
    "CAPABILITY_INTRODUCTION": "CAPABILITY_QUERY",
    "MODEL_INFO_QUERY": "MODEL_QUERY",
    "SYSTEM_META_QUERY": "SYSTEM_WORKFLOW_QUERY",
    "ARCHITECTURE_QUERY": "SYSTEM_WORKFLOW_QUERY",
}

_MINING_SCOPE_REWRITES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("车老乱跑", "车辆乱跑", "车经常乱跑", "跑错路", "司机人工喊", "人工喊着调", "靠人工调", "人工调度"),
     ("矿山车辆运输调度", "运输任务跟踪", "车辆位置监控")),
    (("定位有时候有有时候没有", "定位断断续续", "定位不稳定", "位置数据断", "定位数据断", "上传不稳定"),
     ("车辆定位", "运输调度", "数据连续性", "终端在线状态")),
    (("没mes", "没有mes", "无mes", "没dcs", "没有dcs", "无dcs"),
     ("矿山运输调度", "车辆与运输任务数据", "接口条件")),
    (("人工台账", "纸质台账", "台账不全", "台账不完整"),
     ("车辆台账", "运输任务记录", "数据基础治理")),
    (("没5g", "没有5g", "矿区没网", "没有网络", "网络不稳定"),
     ("矿区网络条件", "车辆定位终端", "数据上传连续性")),
    (("值不值得", "有没有必要", "有必要做吗", "值得搞吗"),
     ("矿山运输调度", "试点范围", "验收指标")),
    (("gps", "车辆定位", "矿车定位"),
     ("矿山车辆位置", "运输任务追踪", "定位覆盖率")),
    (("mes",), ("矿山运输调度", "车辆任务数据", "接口关系")),
    (("dcs",), ("矿山运输调度", "车辆与任务数据", "接口条件")),
)


def semantic_intent(intent: str, dialog_act: str, message: str) -> str:
    """Project existing current-turn labels onto the free-query taxonomy."""
    current = str(intent or "").upper()
    act = str(dialog_act or "").upper()
    text = str(message or "").lower()
    if current in _META:
        return _META[current]
    if current in {"SALES_STRATEGY", "SECURITY_REQUEST", "UNKNOWN_FACT_REQUEST"}:
        return current
    if current in {"CONCH_PRODUCT_OVERVIEW", "CONCH_PRODUCT_FIT", "LOCAL_PURCHASE_AVAILABILITY", "ENTERPRISE_PRODUCT_FACT"}:
        return current
    if current == "CUSTOMER_PURCHASE_CONSULTATION":
        return current
    if current in {"GENERAL_KNOWLEDGE_QUERY", "GENERAL_OPINION"}:
        return current
    if is_general_opinion_request(message):
        return "GENERAL_OPINION"
    if current == "OUT_OF_SCOPE" and act == "QUESTION" and is_general_knowledge_question(message):
        return "GENERAL_KNOWLEDGE_QUERY"
    energy_accounting_question = any(
        marker in text for marker in ("能耗", "煤耗", "电耗", "热耗", "能源消耗")
    ) and any(
        marker in text for marker in ("核算", "统计", "单位产品", "按工序", "怎么计算", "如何计算")
    )
    if energy_accounting_question:
        # A process-level energy accounting question is an industry knowledge
        # request even inside a session that already has an approved project
        # plan. Do not let the prior plan convert it into implementation advice.
        return "INDUSTRY_FACT_QUERY"
    if act == "QUESTION" and any(marker in text for marker in ("预算", "预算上限", "项目经费")) and any(
        marker in text for marker in ("多少", "究竟", "是多少", "上限", "具体金额", "额度")
    ):
        return "CURRENT_CONTEXT_QUERY"
    asks_recorded_protocol = any(marker in text for marker in ("终端协议", "设备协议", "接入协议", "通信协议")) and any(
        marker in text for marker in ("什么", "哪种", "哪些", "怎么接", "前面", "刚才", "记录", "提供")
    )
    if asks_recorded_protocol:
        # A question about a protocol already supplied by this customer is a
        # ledger projection, not a new industrial advisory or RAG request.
        return "CURRENT_CONTEXT_QUERY"
    if current in {"ENTERPRISE_INTRODUCTION", "ENTERPRISE_BUSINESS", "ENTERPRISE_PUBLIC_PRACTICE", "ENTERPRISE_PRACTICE_QUERY"}:
        return "ENTERPRISE_QUERY"
    if current in {"PRODUCT_INTRODUCTION", "PRODUCT_BOUNDARY"}:
        return "PRODUCT_QUERY"
    if any(marker in text for marker in ("是什么意思", "是什么含义", "含义是什么", "怎么理解", "原理是什么")):
        return "INDUSTRY_EXPLANATION"
    if any(marker in text for marker in ("水泥", "熟料", "生产线", "生产工艺")) and (
        any(marker in text for marker in ("产能", "产量", "高产", "提产", "增产", "生产效率"))
        or ("生产" in text and any(marker in text for marker in ("高效", "效率提升", "效率高")))
    ) and any(marker in text for marker in ("怎么", "如何", "怎样", "办法", "措施", "方案", "才能", "继续")):
        # A request for bounded improvement advice may use RAG, but it is not
        # an explanation-only fact request and must not inherit its evidence
        # projection semantics.
        return "SOLUTION_CONSULTATION"
    if any(marker in text for marker in (
        "工序", "工艺流程", "生产流程", "矿物组成", "原理", "行业统计", "行业数据",
        "标准", "规范", "政策", "工信部", "年报", "公开披露", "公开实践",
    )):
        return "INDUSTRY_FACT_QUERY"
    if any(marker in text for marker in ("水泥", "熟料", "生产线", "生产工艺")) and (
        any(marker in text for marker in ("产能", "产量", "高产", "提产", "增产", "生产效率"))
        or ("生产" in text and any(marker in text for marker in ("高效", "效率提升", "效率高")))
    ):
        return "INDUSTRY_EXPLANATION"
    if any(marker in text for marker in ("值不值得", "有必要", "必要吗", "划算")) and any(
        marker in text for marker in ("建设", "建系统", "上系统", "项目", "投入")
    ):
        return "ADVISORY_CONFIRMATION"
    if current == "HISTORY_SUMMARY" or act == "REQUEST_SUMMARY":
        return "SUMMARY_QUERY"
    if act == "CORRECTION":
        return "CORRECTION"
    if act == "CONTINUE_PREVIOUS_TOPIC":
        return "CONTINUE_PREVIOUS_TOPIC"
    if act == "TOPIC_SWITCH":
        return "TOPIC_SWITCH"
    if act == "ELLIPTICAL_FOLLOWUP":
        return "ELLIPTICAL_FOLLOWUP"
    if any(marker in text for marker in ("验收", "历史基线", "验收指标", "验收条件")) and any(
        marker in text for marker in ("如何", "怎么", "能否", "可以", "目标", "指标", "标准")
    ):
        return "ACCEPTANCE_QUERY"
    if act == "REQUEST_CONFIRMATION" and any(marker in text for marker in ("值不值得", "有必要", "必要吗", "划算")) and any(
        marker in text for marker in ("建设", "建系统", "上系统", "项目", "投入")
    ):
        return "ADVISORY_CONFIRMATION"
    if act == "REQUEST_PLAN":
        return "IMPLEMENTATION_QUERY"
    if any(marker in text for marker in (
        "接入", "型号", "台账", "数据", "基线", "验收", "盘点", "终端",
    )) and any(marker in text for marker in ("能否", "能不能", "可以", "能够", "是否", "还能")) and (
        "吗" in text or "？" in text or "?" in text
    ):
        if any(marker in text for marker in ("验收", "基线", "指标")):
            return "ACCEPTANCE_QUERY"
        return "IMPLEMENTATION_QUERY"
    if act == "REQUEST_CONFIRMATION" and current in {
        "PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION", "COMMERCIAL_CONSULTATION", "SALES_OBJECTION",
    }:
        return "ADVISORY_CONFIRMATION"
    if (
        any(marker in text for marker in ("没有", "没装", "没接", "没建", "无dcs", "无mes", "无gps", "缺少", "暂时无", "不想", "不愿", "不允许", "不能停产", "不能更换", "无法"))
        and any(marker in text for marker in ("怎么办", "能不能", "可以吗", "还能做", "是否", "是不是", "怎么", "如何"))
    ) or (
        act == "REQUEST_CONFIRMATION" and (
            any(marker in text for marker in ("保证", "承诺", "值不值得"))
            or "必要" in text and "系统" in text
        )
    ):
        return "ADVISORY_CONFIRMATION"
    if act == "REQUEST_CONFIRMATION":
        return "INDUSTRY_FACT_QUERY" if current == "INDUSTRY_QA" else current
    if current == "GENERAL_GREETING":
        return "GENERAL_SMALL_TALK"
    if current == "OUT_OF_SCOPE":
        return "OUT_OF_SCOPE_QUERY"
    if act == "REQUEST_DATA_REQUIREMENT":
        return "DATA_REQUIREMENT"
    if any(marker in text for marker in ("验收", "验收指标", "验收条件")):
        return "ACCEPTANCE_QUERY"
    if any(marker in text for marker in ("风险", "风险点", "隐患")):
        return "RISK_QUERY"
    if any(marker in text for marker in ("对比", "有什么区别", "哪个更适合", "优缺点")):
        return "COMPARISON_QUERY"
    if any(marker in text for marker in ("安装", "部署", "施工", "停产", "接入", "上线")):
        return "IMPLEMENTATION_QUERY"
    if current == "SOLUTION_CONSULTATION":
        return "SOLUTION_CONSULTATION"
    if current == "PROBLEM_DIAGNOSIS":
        return "PROBLEM_DIAGNOSIS"
    if current in {"COMMERCIAL_CONSULTATION", "SALES_OBJECTION"}:
        return current
    if any(marker in text for marker in ("是什么标准", "标准要求", "工信部", "国家标准", "政策")):
        return "INDUSTRY_FACT_QUERY"
    if any(marker in text for marker in ("包括哪些", "有什么作用", "怎么理解", "有什么区别", "为什么")):
        return "INDUSTRY_EXPLANATION"
    return "INDUSTRY_FACT_QUERY" if current == "INDUSTRY_QA" else current


def asks_industry_priority(message: str) -> bool:
    """Whether the current question asks for an industry priority/ranking."""
    text = re.sub(r"\s+", "", str(message or ""))
    return any(marker in text for marker in (
        "最重要", "最关键", "更重要", "核心环节", "关键环节",
        "起决定作用", "优先关注", "优先看",
    ))


def decide_retrieval_need(
    *, intent: str, dialog_act: str, message: str, has_approved_plan: bool = False,
    request_features: dict[str, Any] | None = None,
) -> RetrievalNeedDecision:
    semantic = semantic_intent(intent, dialog_act, message)
    text = str(message or "").lower()
    features = request_features or {}
    if str(dialog_act or "").upper() == "TOPIC_SWITCH" or semantic == "TOPIC_SWITCH":
        return RetrievalNeedDecision("NO_RETRIEVAL", "TOPIC_SWITCH", "显式切换话题，本轮不沿用历史品牌触发检索", False)
    conch_intent = _conch_request_intent(text, features)
    if conch_intent:
        return RetrievalNeedDecision(
            "RETRIEVAL_REQUIRED", conch_intent,
            "本轮涉及海螺企业或产品事实/适配性，必须先检索授权证据；一般建议仍可并行回答",
            True,
        )
    named_purchase_brand = _mentions_conch(text, features)
    enterprise_purchase_fact = named_purchase_brand and any(marker in text for marker in (
        "多少钱", "价格", "具体价格", "报价", "销售公司", "销售渠道", "供货范围", "哪里买", "哪里能买", "销售电话", "联系人",
        "库存", "现货", "门店价", "到店价", "产品型号", "水泥品种", "强度等级", "性能参数", "产品规格", "包装规格", "质量凭证", "批次信息",
        "供货点", "供货门店", "经销网点", "经销商", "哪些城市", "哪个城市", "正式渠道", "哪些渠道", "负责供货",
        "联系电话", "服务电话", "客服电话", "联系方式", "安排发货", "能否发货", "能不能发货", "河北", "北京", "华北", "燕郊",
        "合格证", "执行标准", "产品标准", "包装",
    ) or bool(re.search(r"(?:p\.?o\.?|p\.?c\.?)\s*\d{2,3}(?:\.\d)?", text)))
    if enterprise_purchase_fact:
        return RetrievalNeedDecision(
            "RETRIEVAL_REQUIRED", "ENTERPRISE_PRODUCT_FACT",
            "当前问题要求海螺具体产品、价格、渠道或库存事实，需先核验授权资料", True,
        )
    if semantic == "CUSTOMER_PURCHASE_CONSULTATION":
        return RetrievalNeedDecision(
            "NO_RETRIEVAL", semantic,
            "当前是客户购买、选型、用量核算或采购流程咨询；通用建议不需要企业事实检索", False,
        )
    # Numeric site statements update the customer's own project record. They
    # are not industry claims and must not be sent to Evidence Gate for proof.
    if str(dialog_act or "").upper() in {"INFORM", "CORRECTION"} and re.search(r"\d", text) and any(
        marker in text for marker in (
            "预算", "万元", "车辆", "辆车", "终端", "线路", "趟", "排队", "网络覆盖",
            "弱覆盖", "施工窗口", "换班窗口", "装载点", "卸载点", "任务可追溯率",
            "定位有效率", "个月", "半年", "阶段性", "目标周期",
        )
    ):
        return RetrievalNeedDecision("NO_RETRIEVAL", "CUSTOMER_FACT_UPDATE", "客户现场数据进入当前项目事实账本，不需要行业Evidence证明", False)
    if semantic == "CUSTOMER_FACT_UPDATE":
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "当前回答对应上一轮现场数据问题，记录客户陈述即可", False)
    if semantic == "UNKNOWN_FACT_REQUEST" and ("海螺" in text or "conch" in text):
        return RetrievalNeedDecision("RETRIEVAL_REQUIRED", semantic, "明确询问企业具体事实，先对公开Evidence做一次有界核验", True)
    named_enterprise_fact = (
        ("海螺" in text or "conch" in text)
        and any(marker in text for marker in (
            "产品", "水泥品种", "产品目录", "公开", "年报", "披露", "绿色低碳", "怎么样", "如何", "什么情况",
            "智能工厂", "经营板块", "客户吗", "是不是客户", "来源", "实践", "最牛", "最厉害", "最突出", "生产技术", "特点",
            "生产工艺", "水泥生产", "熟料烧成", "熟料强度", "强度预测", "生产效率", "高效", "能效", "优化",
        ))
    )
    if named_enterprise_fact:
        return RetrievalNeedDecision("RETRIEVAL_REQUIRED", "ENTERPRISE_QUERY", "问题要求核验指定企业的公开事实", True)
    named_enterprise_supply_fact = (
        ("\u6d77\u87ba" in text or "conch" in text)
        and any(marker in text for marker in (
            "\u914d\u9001", "\u5f53\u65e5", "\u9001\u8d27", "\u53d1\u8d27", "\u5e93\u5b58",
            "\u73b0\u8d27", "\u4f9b\u8d27", "\u6e20\u9053", "\u7ecf\u9500\u5546", "\u54ea\u91cc\u4e70",
            "\u7535\u8bdd", "\u8054\u7cfb\u4eba", "\u4ef7\u683c", "\u62a5\u4ef7",
            "\u5f3a\u5ea6\u7b49\u7ea7", "\u6267\u884c\u6807\u51c6", "\u5305\u88c5\u89c4\u683c",
        ))
    )
    if named_enterprise_supply_fact:
        return RetrievalNeedDecision(
            "RETRIEVAL_REQUIRED", "LOCAL_PURCHASE_AVAILABILITY",
            "\u4f01\u4e1a\u4ea7\u54c1\u3001\u4ef7\u683c\u4e0e\u533a\u57df\u4f9b\u5e94\u4fe1\u606f\u5c5e\u4e8e\u53ef\u6838\u9a8c\u4e8b\u5b9e",
            True,
        )
    if semantic in {
        "SELF_IDENTITY", "CAPABILITY_QUERY", "SYSTEM_WORKFLOW_QUERY", "MODEL_QUERY",
        "SUMMARY_QUERY", "CURRENT_CONTEXT_QUERY", "GENERAL_SMALL_TALK",
        "GENERAL_KNOWLEDGE_QUERY", "GENERAL_OPINION",
        "SALES_STRATEGY", "SECURITY_REQUEST",
        "CONTINUE_PREVIOUS_TOPIC", "CORRECTION", "ELLIPTICAL_FOLLOWUP", "OUT_OF_SCOPE_QUERY",
        "COMMERCIAL_CONSULTATION", "SALES_OBJECTION",
    }:
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "回答依赖当前系统能力或已有会话状态", False)
    method_question = (
        any(marker in text for marker in ("数据", "趋势", "记录", "参数"))
        and any(marker in text for marker in ("判断", "识别", "比较", "分析", "影响"))
        and any(marker in text for marker in ("如何", "怎样", "怎么", "哪些", "是否", "是不是", "吗", "？", "?"))
    )
    if semantic == "ADVISORY_CONFIRMATION" and method_question:
        return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", "INDUSTRY_FACT_QUERY", "当前问题询问行业数据分析方法，检索可补充依据", True)
    if semantic == "ADVISORY_CONFIRMATION":
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "当前确认问题优先依据已知约束作有限答复", False)
    if semantic == "TOPIC_SWITCH":
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "话题切换或回切先延续会话状态，未请求可核验行业事实", False)
    if semantic == "ENTERPRISE_QUERY" or (
        ("海螺" in text or "conch" in text)
        and any(marker in text for marker in (
            "公开", "年报", "披露", "产品品种", "产品目录", "绿色低碳",
            "智能工厂", "经营板块", "客户吗", "是不是客户", "来源", "实践",
        ))
    ) or any(marker in text for marker in ("工信部", "标准", "政策", "海螺有哪些", "公开实践")):
        return RetrievalNeedDecision("RETRIEVAL_REQUIRED", semantic, "问题要求核验外部或企业公开事实", True)
    if has_approved_plan and semantic in {"IMPLEMENTATION_QUERY", "RISK_QUERY", "ACCEPTANCE_QUERY", "SOLUTION_CONSULTATION"}:
        if features.get("asks_production_improvement"):
            return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", semantic, "当前问题要求水泥生产效率建议，按本轮主题检索行业依据", True)
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "优先依据已批准方案和客户已确认状态", False)
    if features.get("asks_equipment_inspection_log"):
        return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", semantic, "设备巡检记录设计可由当前设备资料补充", True)
    explicit_evidence_request = any(marker in text for marker in (
        "行业标准", "国家标准", "规范", "政策", "年报", "公开资料", "来源", "依据", "文献", "数据是多少",
    ))
    bounded_process_request = any(bool(features.get(name)) for name in (
        "asks_risk", "asks_acceptance", "asks_non_stop_implementation", "asks_implementation_strategy",
        "asks_phased_plan", "asks_budget_scope", "asks_bounded_diagnostic_start",
    )) and not any(bool(features.get(name)) for name in ("asks_process_observation", "asks_equipment_triage"))
    if bounded_process_request and not explicit_evidence_request:
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "当前请求可先提供不含新事实的程序性建议", False)
    if has_approved_plan and semantic in {"ADVISORY_CONFIRMATION", "TOPIC_SWITCH"}:
        return RetrievalNeedDecision("NO_RETRIEVAL", semantic, "当前追问可依据会话中已确认的方案与状态", False)
    if semantic in {"INDUSTRY_FACT_QUERY", "INDUSTRY_EXPLANATION", "PRODUCT_QUERY", "DATA_REQUIREMENT"}:
        return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", semantic, "行业事实或解释可由审核资料补充", True)
    if semantic in {"PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION", "IMPLEMENTATION_QUERY", "RISK_QUERY", "ACCEPTANCE_QUERY", "COMPARISON_QUERY"}:
        return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", semantic, "检索可补充当前场景的行业依据", True)
    return RetrievalNeedDecision("RETRIEVAL_RECOMMENDED", semantic, "当前请求含行业信息需求", True)


def rewrite_retrieval_query(message: str, *, active_scope: str = "", requirement_query: str = "",
                            request_features: dict[str, Any] | None = None) -> str:
    """Normalize colloquial search terms while keeping current scope dominant."""
    current = " ".join(str(message or "").split()).strip()
    # Resolve conversational framing before Knowledge API search so a follow-up
    # such as “你刚才说的 X 是什么意思” is indexed around X, not its pronouns.
    current = re.sub(r"(?:你|您|你们)?(?:刚才|前面|上一轮)(?:提到的?|说的?|讲的?)", "", current)
    current = re.sub(r"(?:是什么意思|是什么含义|含义是什么|怎么理解|原理是什么)[？?。]?$", "", current).strip(" ，,；;")
    if active_scope == "MINING_TRANSPORT_DISPATCH":
        additions: list[str] = ["矿山运输调度", "车辆位置", "运输任务"]
        lowered = current.lower()
        for aliases, expansions in _MINING_SCOPE_REWRITES:
            if any(alias in lowered for alias in aliases):
                additions.extend(expansions)
        # Keep the live user question first. Deliberately omit domain-wide
        # Ontology expansions such as drilling/blasting and ore blending.
        return "；".join(dict.fromkeys(part for part in (current, *additions) if part))
    lowered = current.lower()
    concept_expansions: list[str] = []
    if (request_features or {}).get("asks_production_improvement"):
        concept_expansions.extend((
            "水泥生产效率与产能瓶颈", "生料制备与配料稳定性", "熟料烧成与窑系统运行",
            "水泥粉磨效率", "生产能耗与质量控制",
        ))
    if (request_features or {}).get("asks_industry_explanation"):
        concept = "熟料烧成" if any(token in current for token in ("熟料", "烧成", "回转窑")) else current
        concept_expansions.extend((f"{concept}含义与基本过程", f"{concept}工艺说明与关键环节"))
    if (request_features or {}).get("asks_industry_priority"):
        concept_expansions.extend((
            "水泥生产工序对产量质量和能耗的影响",
            "熟料烧成与配料稳定对水泥质量的作用",
            "窑系统和粉磨系统的生产瓶颈及能效",
        ))
    if (request_features or {}).get("asks_energy_breakdown"):
        concept_expansions.extend(("水泥生产能源消耗构成", "水泥熟料烧成热耗与粉磨电耗", "生产环节能耗核算边界"))
    if any(marker in lowered for marker in ("主要工序", "生产流程", "工艺流程", "工序有哪些")):
        concept_expansions.extend(("水泥熟料工艺流程", "原料制备", "生料粉磨", "熟料烧成", "水泥粉磨"))
    if any(marker in lowered for marker in ("人工台账", "纸质台账", "没有完整数据", "先做数据基础")):
        concept_expansions.extend(("水泥生产数据治理", "基础台账", "数据口径", "现场基线"))
    if any(marker in lowered for marker in ("车辆定位", "定位断断续续", "车老乱跑", "人工调度")):
        concept_expansions.extend(("矿山运输调度", "车辆位置监控", "运输任务跟踪"))
    if any(marker in lowered for marker in ("dcs没有", "没有dcs", "没dcs", "没有 mes", "没有mes")):
        concept_expansions.extend(("水泥生产数据采集", "DCS接口条件", "基础数据治理"))
    return "；".join(dict.fromkeys(part for part in (current, *concept_expansions, requirement_query) if part))
