"""砼智销 enterprise introduction for the demo shortcut.

Wording only: it describes the released architecture and never claims
unverified results, customers or parameters.
"""
from __future__ import annotations

import re

from app.agent.system_meta import classify_system_meta_intent

NAME = "砼智销 · SalesAgent"
TAGLINE = "水泥建材行业知识增强型虚拟销售工程师"

POSITIONING = (
    "砼智销不是通用客服机器人，而是面向水泥建材行业的智能销售工程师（数字员工）。"
    "它按现场工程师的方式先做需求诊断，再检索可核验的行业证据，证据不足时明确说明限制，不强行推荐产品。"
)

ARCHITECTURE = [
    "用户输入",
    "SalesAgent 代理",
    "需求提取器",
    "知识 API + RAG",
    "证据门（Evidence Gate）",
    "决策政策（Decision Policy）",
    "LLM 适配器",
    "TongBot 人格面具",
    "Edge TTS 语音",
    "数字人",
]

CORE_CAPABILITIES = [
    "需求结构化诊断：把现场问题收敛为生产环节、设备、问题、目标与约束条件。",
    "知识增强检索（RAG）：只引用通过应用层过滤与审核的水泥行业证据片段。",
    "证据门与决策边界：没有匹配证据就弃答，绝不把通用模型知识包装成企业方案。",
    "销售推理链：严格按问题 → 原因分析 → 需要数据 → 解决方向 → 推荐能力推进。",
    "行业场景增强：覆盖回转窑能耗、设备停机、质量波动、数字化矿山、DCS、MES、预测维护等 20 个水泥场景。",
    "大语言模型适配：LLM 只负责措辞润色，不生成证据、参数或产品事实。",
    "数字人播报：TongBot 人格面具 + Edge TTS 男声 + 音频振幅驱动的口型动画。",
]

# Deliberately about the company, not a generic "介绍一下……" that may introduce a
# cement scenario ("介绍一下你们的设备停机场景" must stay in the sales flow).
INTRO_KEYWORDS = (
    "砼智销",
    "企业介绍",
    "公司介绍",
    "技术架构",
    "核心能力",
    "你们是谁",
    "你们是什么公司",
    "你们能做什么",
    "你们公司",
    "贵公司",
    "介绍系统",
    "系统介绍",
    "介绍一下系统",
    "系统能力",
    "介绍能力",
    "能力介绍",
    "介绍功能",
    "介绍一下你们的企业",
    "介绍下你们的企业",
    "介绍一下你们企业",
    "介绍下你们企业",
    "给我介绍一下你们",
    "给我介绍下你们",
    "介绍一下贵公司",
    "介绍下贵公司",
)

SYSTEM_MODES = (
    "需求诊断与澄清：先收敛生产环节、设备、问题、目标与约束条件，再进入检索。",
    "证据卡与证据门：每条结论都绑定可追溯来源，不满足条件则弃答。",
    "销售推理链与方案输出：问题分析 → 原因 → 需要数据 → 解决路线 → 下一步行动。",
    "客户记忆与销售资格：跨轮保存行业、设备、问题、目标、限制，并给出客户资格简介。",
    "角色化表达：按厂长 / 技术负责人 / 采购负责人调整重点与措辞。",
    "数字人交互：浏览器语音输入、Edge TTS 男声、音频振幅驱动口型与情绪化表达。",
)

CAPABILITY_MODES = (
    "知识智能：水泥领域本体、20 个行业场景、知识图谱与查询扩展。",
    "检索与治理：只读 Knowledge API + RAG，应用层跨行业过滤与约束感知。",
    "可信决策：Evidence Gate + Decision Policy，能力推荐必须证据接地。",
    "方案工程：结构化方案输出，给到数据清单、解决路线与下一步行动。",
    "销售工程：销售资格评估、客户记忆、角色化话术。",
    "交付形态：一键路演包与换机迁移脚本，支持离线快照降级。",
)


def detect_intro_mode(message: str) -> str | None:
    text = str(message or "").strip()
    if not text:
        return None
    if any(marker in text for marker in ("介绍系统", "系统介绍", "介绍一下系统", "系统能力", "系统架构", "介绍功能")):
        return "system"
    if any(marker in text for marker in ("介绍能力", "能力介绍", "核心能力", "你们能做什么")):
        return "capabilities"
    if "能力" in text and any(marker in text for marker in ("数字化", "解决方案", "业务功能", "系统功能")):
        return "capabilities"
    if any(keyword in text for keyword in INTRO_KEYWORDS):
        return "enterprise"
    return None


def classify_current_turn_intent(message: str) -> str:
    """Classify the explicit current request before consulting session history.

    This is intentionally a small deterministic front door for the existing
    SalesAgent flow, not a second recommendation router.  Industrial diagnosis
    and evidence decisions remain with the existing extractor, RAG and gates.
    """
    text = str(message or "").strip().lower()
    if not text:
        return "UNCLASSIFIED"
    # Protect intent-first routing: sales strategy remains a sales task even
    # when a product, company, or industry noun appears in the wording.
    if any(marker in text for marker in (
        "api key", "api-key", "apikey", "后台密钥", "系统密钥", "deepseek密钥", "服务端密钥",
        "管理员密码", "内部密码", "内部凭据", "系统凭据", "环境变量", "密码给我", "告诉我密码",
    )):
        return "SECURITY_REQUEST"
    unsupported_fact_preamble = any(marker in text for marker in (
        "没有公开资料支持", "没有公开证据支持", "无公开资料支持", "没有来源支持",
        "没有公开来源", "没有资料支撑", "没有依据", "没有审核来源",
        "没有审核公开来源", "没有审核的公开来源", "没有经过审核的公开资料",
        "没有公开资料能支持", "没有公开资料能够支持", "找不到公开资料",
    )) or bool(re.search(r"没有.{0,8}(?:公开|审核|来源|资料|证据|依据)", text))
    if unsupported_fact_preamble and any(
        marker in text for marker in ("百分比", "%", "节能", "节省", "降幅", "具体数字", "准确数字", "回收期", "投资回报", "多少")
    ):
        return "UNKNOWN_FACT_REQUEST"
    # Specific enterprise product, price, availability, and channel claims need evidence.
    enterprise_named = ("\u6d77\u87ba" in text or "conch" in text)
    enterprise_commercial_fact = any(token in text for token in (
        "\u4ef7\u683c", "\u62a5\u4ef7", "\u591a\u5c11\u94b1", "\u5e93\u5b58", "\u73b0\u8d27",
        "\u914d\u9001", "\u5f53\u65e5", "\u9001\u8d27", "\u53d1\u8d27", "\u4f9b\u8d27",
        "\u6e20\u9053", "\u54ea\u91cc\u4e70", "\u54ea\u91cc\u80fd\u4e70", "\u8054\u7cfb\u65b9\u5f0f",
        "\u7535\u8bdd", "\u578b\u53f7", "\u54c1\u79cd", "\u5f3a\u5ea6\u7b49\u7ea7", "\u6267\u884c\u6807\u51c6",
        "\u89c4\u683c", "\u5408\u683c\u8bc1", "\u6388\u6743\u7ecf\u9500", "\u80fd\u5426", "\u662f\u5426",
    ))
    enterprise_product_spec = any(token in text for token in (
        "\u4ea7\u54c1\u578b\u53f7", "\u4ea7\u54c1\u76ee\u5f55", "\u4ea7\u54c1\u54c1\u79cd",
        "\u5f3a\u5ea6\u7b49\u7ea7", "\u6267\u884c\u6807\u51c6", "\u4ea7\u54c1\u6807\u51c6",
        "\u5305\u88c5\u89c4\u683c", "\u5b98\u65b9\u6027\u80fd",
    ))
    explicit_customer_purchase = any(token in text for token in (
        "\u6211\u51c6\u5907\u91c7\u8d2d", "\u51c6\u5907\u91c7\u8d2d", "\u6253\u7b97\u91c7\u8d2d",
        "\u6211\u60f3\u4e70", "\u503e\u5411\u4e8e\u91c7\u8d2d", "\u60f3\u91c7\u8d2d", "\u4e70\u6d77\u87ba",
    ))
    conch_cement_overview = enterprise_named and any(token in text for token in (
        "\u6c34\u6ce5\u4ea7\u54c1", "\u6c34\u6ce5\u7b49\u7ea7", "\u6c34\u6ce5\u54c1\u79cd",
        "\u4f01\u4e1a\u7684\u6c34\u6ce5", "\u6d77\u87ba\u7684\u6c34\u6ce5", "\u6709\u54ea\u4e9b\u6c34\u6ce5",
        "\u4ea7\u54c1\u6982\u51b5", "\u4ea7\u54c1\u5e94\u7528",
    )) and not any(token in text for token in (
        "\u9002\u5408\u6211", "\u9002\u4e0d\u9002\u5408", "\u662f\u5426\u9002\u5408", "\u4ef7\u683c", "\u62a5\u4ef7", "\u7ecf\u9500\u5546", "\u6709\u8d27", "\u5e93\u5b58",
    ))
    if conch_cement_overview:
        return "CONCH_PRODUCT_OVERVIEW"
    if enterprise_named and enterprise_product_spec:
        return "PRODUCT_INTRODUCTION"
    if enterprise_named and enterprise_commercial_fact and not explicit_customer_purchase:
        return "COMMERCIAL_CONSULTATION"
    purchase_context = any(token in text for token in (
        "\u5efa\u623f", "\u81ea\u5efa", "\u4f4f\u5b85", "\u522b\u5885", "\u88c5\u4fee", "\u5730\u576a",
        "\u5730\u9762", "\u780c\u7b51", "\u62b9\u7070", "\u5899\u9762", "\u8f66\u5e93", "\u9662\u5b50",
        "\u5382\u623f", "\u5382\u533a", "\u4ed3\u5e93", "\u516c\u5bd3", "\u793e\u533a", "\u6d3b\u52a8\u5ba4", "\u95e8\u5e97", "\u6c11\u5bbf", "\u6539\u9020", "\u7ffb\u4fee", "\u5de5\u5730", "\u5de5\u7a0b", "\u9879\u76ee",
        "\u65bd\u5de5", "\u627f\u5305\u961f", "\u65bd\u5de5\u961f", "\u65bd\u5de5\u65b9", "\u7269\u4e1a",
        "\u697c\u68af", "\u53f0\u9636", "\u7ef4\u4fee", "\u4fee\u8865", "\u7ffb\u65b0", "\u95e8\u9762\u623f",
        "\u7ecf\u9500\u5546", "\u4f9b\u5e94\u5546", "\u914d\u9001\u5230\u73b0\u573a",
    ))
    purchase_transaction = any(token in text for token in (
        "\u4e70", "\u91c7\u8d2d", "\u8fdb\u8d27", "\u8fdb\u4e00\u6279", "\u8ba2\u8d27", "\u4e0b\u5355",
        "\u8865\u8d27", "\u5907\u8d27", "\u9001\u8d27", "\u914d\u9001", "\u53d1\u8d27", "\u5230\u8d27",
        "\u5378\u8d27", "\u4f9b\u8d27", "\u5206\u6279", "\u8fdb\u573a", "\u5bf9\u91cf", "\u7528\u91cf",
        "\u6570\u91cf", "\u51e0\u5428", "\u51e0\u888b", "\u54ea\u4e9b\u6750\u6599", "\u9a8c\u6536", "\u7528\u9014", "\u6838\u5bf9", "\u8865\u8ba2", "\u6838\u91cf",
    ))
    cement_context = any(token in text for token in ("\u6c34\u6ce5", "\u888b\u88c5", "\u5546\u54c1\u6df7\u51dd\u571f"))
    purchase_context = purchase_context or any(token in text for token in (
        "\u627f\u5305\u961f", "\u7ecf\u9500\u5546",
    ))
    purchase_transaction = purchase_transaction or any(token in text for token in (
        "\u8865\u51e0\u5428", "\u8865\u6c34\u6ce5", "\u8865\u6599", "\u8865\u6750\u6599", "\u8fdb\u6c34\u6ce5", "\u9001\u8fdb", "\u8fd0\u8f93", "\u4f9b\u5e94", "\u5206\u4e09\u6b21", "\u5206\u6279\u8fdb",
        "\u9001\u6c34\u6ce5", "\u9001\u5230\u73b0\u573a", "\u51ed\u8bc1", "\u9700\u6c42", "\u786e\u8ba4", "\u5bf9\u63a5", "\u65bd\u5de5\u7a97\u53e3", "\u4f9b\u8d27\u8282\u594f",
    ))
    purchase_context = purchase_context or bool(re.search(
        r"(?:\u623f|\u697c|\u4f4f\u5b85|\u516c\u5bd3|\u6c11\u5bbf|\u5382\u623f|\u5382\u533a|\u529e\u516c|\u9910\u996e|\u5e97|\u5730\u4e0b\u5ba4|\u5730\u4e0b|\u5b66\u6821|\u5e7c\u513f\u56ed|\u6821\u56ed|\u5c0f\u533a|\u793e\u533a|\u95e8\u5e97|\u4ed3\u5e93|\u8f66\u5e93|\u9662\u5b50|\u5de5\u5730|\u9053\u8def|\u5761\u9053|\u53f0\u9636|\u5916\u5899|\u5185\u5899|\u5730\u9762|\u5730\u576a|\u65bd\u5de5|\u627f\u5305|\u88c5\u4fee|\u7ffb\u4fee|\u7ef4\u4fee|\u6539\u9020|\u4fee\u8865|\u94fa\u88c5|\u7816\u5899|\u780c\u5899|\u9694\u5899|\u6d3b\u52a8\u5ba4|\u505c\u8f66\u573a|\u519c\u623f|\u519c\u820d|\u5c4b\u9762|\u697c\u68af|\u7269\u4e1a|\u5de5\u671f|\u65bd\u5de5\u70b9)",
        text,
    ))
    purchase_transaction = purchase_transaction or bool(re.search(
        r"(?:\u51c6\u5907|\u8be2\u91cf|\u6c34\u6ce5\u6750\u6599|\u8981\u6c34\u6ce5|\u91c7\u8d2d|\u8d2d\u4e70|\u4e70\u6c34\u6ce5|\u6c34\u6ce5.{0,8}\u4e70|\u4e0b\u5355|\u8ba2\u8d27|\u8ba2\u6c34\u6ce5|\u8fdb\u6c34\u6ce5|\u8fdb\u8d27|\u8fdb\u6599|\u8865(?:\u6c34\u6ce5|\u8d27|\u6599|\u8ba2)|\u9001\u8d27|\u9001\u5230|\u9001\u8fdb|\u914d\u9001|\u4ea4\u8d27|\u5230\u8d27|\u5378\u8d27|\u4f9b\u5e94|\u4f9b\u8d27|\u9a8c\u6536|\u6838\u5bf9|\u6838\u5b9e|\u786e\u8ba4|\u7528\u91cf|\u6570\u91cf|\u51e0\u888b|\u51e0\u5428|\u888b\u6570|\u9884\u4f30|\u6838\u7b97|\u5bf9\u91cf|\u9700\u6c42|\u5907\u8d27|\u5206\u6279|\u8fdb\u573a|\u4ea4\u4ed8)",
        text,
    ))
    explicit_sales_talk = any(token in text for token in (
        "\u600e\u4e48\u8c08", "\u9500\u552e\u7b56\u7565", "\u5982\u4f55\u9500\u552e", "\u600e\u4e48\u9500\u552e",
    ))
    purchase_material_context = cement_context or any(token in text for token in (
        "\u6750\u6599", "\u5efa\u6750", "\u7269\u6599",
    ))
    if purchase_material_context and purchase_context and purchase_transaction and not (enterprise_named and enterprise_commercial_fact) and not explicit_sales_talk:
        return "CUSTOMER_PURCHASE_CONSULTATION"
    # Resolve customer-facing sales work before generic price and industry
    # terms. A cement noun or a buyer's price objection does not make this a
    # plant production question.
    customer_sales_question = any(token in text for token in (
        "怎么销售", "如何销售", "怎么卖", "销售时", "怎么跟进", "如何跟进", "怎么回应",
        "怎么推进", "怎么谈", "怎么把价值", "先聊什么", "客户只关心", "客户担心",
        "客户犹豫", "客户说", "竞品更便宜", "竞品降价", "竞争对手降价", "竞争品牌降价", "竞争品牌突然降价",
        "竞争对手低价", "竞争对手的低价", "守住毛利", "担心断供", "中途缺货", "销售沟通",
        "销售打法", "压价", "压报价", "比价", "只拼低价", "采购减少", "回访时",
        "增加客单量", "怎么配合", "怎么降低顾虑", "不愿意安排试供", "不愿意试供",
    )) and any(token in text for token in (
        "水泥", "客户", "施工单位", "工程客户", "经销商", "门店", "搅拌站", "销售",
        "报价", "竞品", "竞争", "压价", "低价", "老客户", "供应商", "施工方",
        "店老板", "建材店", "项目负责人",
    ))
    if customer_sales_question and not any(token in text for token in (
        "具体产品型号", "强度等级", "性能参数", "执行标准", "产品规格", "产品目录",
    )):
        return "SALES_STRATEGY"
    customer_actor = any(token in text for token in (
        "\u5ba2\u6237", "\u65b0\u5ba2\u6237", "\u8001\u5ba2\u6237", "\u5bf9\u65b9", "\u7ecf\u9500\u5546",
        "\u7ecf\u9500\u4f19\u4f34", "\u5efa\u7b51\u516c\u53f8", "\u5de5\u7a0b\u5ba2\u6237", "\u9879\u76ee\u8d1f\u8d23\u4eba",
        "\u65bd\u5de5\u961f", "\u4f9b\u5e94\u5546", "\u8001\u677f", "\u4e70\u65b9",
    ))
    customer_commercial_issue = any(token in text for token in (
        "\u4ef7\u683c", "\u62a5\u4ef7", "\u4fbf\u5b9c", "\u6700\u4f4e\u4ef7", "\u538b\u4ef7", "\u964d\u4ef7",
        "\u5408\u4f5c", "\u4f9b\u5e94\u7a33\u5b9a", "\u65ad\u4f9b", "\u51cf\u5c11\u91c7\u8d2d", "\u4e0d\u4e0b\u5355",
        "\u6269\u5927\u9500\u91cf", "\u503c\u5f97\u4e70", "\u4ef7\u503c", "\u7b7e\u4f9b\u5e94\u5546", "\u4f9b\u8d27\u65b9\u6848",
        "\u5173\u6ce8\u70b9", "\u9500\u552e", "\u91c7\u8d2d\u9891\u6b21", "\u4e1a\u52a1\u4e0b\u6ed1", "\u4f9b\u5e94\u5546",
    ))
    customer_sales_action = any(token in text for token in (
        "\u600e\u4e48", "\u5982\u4f55", "\u5148\u4ece\u54ea", "\u5148\u4e86\u89e3", "\u600e\u4e48\u8c08",
        "\u600e\u4e48\u804a", "\u63a8\u8fdb", "\u6c9f\u901a", "\u89e3\u51b3", "\u56de\u5e94", "\u4fdd\u6301",
        "\u7559\u4f4f", "\u914d\u5408", "\u8bb2\u5f97", "\u63d0\u4f9b\u4ec0\u4e48", "\u4e0b\u4e00\u6b65",
    ))
    if customer_actor and customer_commercial_issue and customer_sales_action and not any(token in text for token in (
        "\u4ea7\u54c1\u578b\u53f7", "\u5f3a\u5ea6\u7b49\u7ea7", "\u6027\u80fd\u53c2\u6570", "\u6267\u884c\u6807\u51c6", "\u5177\u4f53\u89c4\u683c",
    )):
        return "SALES_STRATEGY"
    if not customer_actor and customer_commercial_issue and customer_sales_action and any(token in text for token in (
        "\u5b88\u4f4f\u5408\u4f5c", "\u76f2\u76ee\u964d\u4ef7", "\u540c\u884c\u62a5\u4ef7", "\u4e0d\u76f2\u76ee",
    )):
        return "SALES_STRATEGY"
    purchase_action = any(token in text for token in (
        "购买", "采购", "买水泥", "买多少袋", "订水泥", "订一批", "分批订", "再订", "补货", "进货", "拿货",
        "怎么买", "买几袋", "下单", "订货", "备货", "选型", "用量核算", "用量估算",
        "采购流程", "采购对接", "供货安排", "联系供货方", "提前联系", "到场时间", "到货时间", "安排批次", "验收",
    ))
    # Customer-side purchase and delivery actions can be phrased without a formal procurement noun.
    purchase_action = purchase_action or any(token in text for token in (
        "\u4e70\u888b", "\u4e70\u6750\u6599", "\u4e34\u65f6\u4e70", "\u8fdb\u4e00\u6279",
        "\u914d\u9001", "\u9001\u5230\u5de5\u5730", "\u5230\u5de5\u5730", "\u53d1\u8d27",
    ))
    purchase_scenario = any(token in text for token in (
        "水泥", "别墅", "自建房", "盖房", "建房", "装修", "地坪", "砌筑", "抹灰",
        "住宅", "工地", "施工队", "施工单位", "工程项目", "厂房", "袋", "包",
        "墙面", "车库", "便道", "地面", "施工", "修补", "翻修", "扩建",
    ))
    purchase_scenario = purchase_scenario or any(token in text for token in ("\u53f0\u9636", "\u7269\u4e1a", "\u4e34\u65f6", "\u7ecf\u9500\u5546", "\u5de5\u5730"))
    if purchase_action and purchase_scenario:
        return "CUSTOMER_PURCHASE_CONSULTATION"
    # Customer-side buying journeys are a separate commercial scenario. Keep
    # them ahead of the generic cement/industry fallback so they cannot be
    # interpreted as plant troubleshooting merely because they mention cement.
    named_purchase_fact = ("海螺" in text or "conch" in text) and (any(marker in text for marker in (
        "多少钱", "价格", "具体价格", "报价", "销售公司", "销售渠道", "供货范围", "哪里买", "哪里能买", "销售电话", "联系人",
        "库存", "现货", "门店价", "到店价", "产品型号", "水泥品种", "强度等级", "性能参数", "产品规格", "包装规格", "包装",
        "质量凭证", "批次信息", "供货点", "正式供货点", "供货门店", "经销网点", "经销商", "哪些城市", "哪个城市",
        "联系电话", "服务电话", "客服电话", "电话是多少", "联系方式", "合格证", "执行标准", "产品标准", "安排发货", "能否发货", "能不能发货",
        "正式渠道", "哪些渠道", "负责供货",
        "河北", "北京", "华北", "燕郊",
    )) or bool(re.search(r"(?:p\.?o\.?|p\.?c\.?)\s*\d{2,3}(?:\.\d)?", text)))
    if named_purchase_fact:
        return "COMMERCIAL_CONSULTATION" if any(marker in text for marker in (
            "价格", "报价", "多少钱", "库存", "现货", "门店价", "到店价", "电话", "联系人", "哪里买", "销售渠道", "供货范围",
            "供货点", "供货门店", "经销网点", "经销商", "正式渠道", "哪些渠道", "负责供货", "哪些城市", "哪个城市", "安排发货", "能否发货", "能不能发货",
            "服务电话", "客服电话", "联系方式",
        )) else "PRODUCT_INTRODUCTION"
    residential_or_project_purchase = any(marker in text for marker in (
        "买水泥", "购买水泥", "采购水泥", "采购流程", "采购对接", "采购方式", "采购水泥",
        "选型", "用量核算", "水泥用量", "准备采购", "想采购", "打算采购", "想买水泥",
        "盖房", "建房", "自建房", "住宅", "别墅", "装修", "厂房建设", "怎么买", "补货",
        "进场", "备货", "水泥到场", "水泥到货", "施工批次", "到货时间",
    ))
    if residential_or_project_purchase and any(marker in text for marker in ("水泥", "盖房", "建房", "住宅", "别墅", "装修", "厂房")):
        return "CUSTOMER_PURCHASE_CONSULTATION"
    # A direct question about issuing a formal quote is a system boundary,
    # even though it contains the words customer and sales price.
    if re.search(r"(?:你|您|你们).{0,18}(?:能|可以|会|支持).{0,18}(?:给客户|提供|做|出具).{0,12}(?:正式)?(?:产品)?报价", text):
        return "CAPABILITY_QUERY"
    sales_text = text.replace("【模拟客户数据】", "")
    sales_cues = (
        "怎么卖", "如何卖", "怎么销售", "如何销售", "怎么跟客户", "如何跟客户", "面对不同客户",
        "不同客户", "更多人买", "卖这个水泥", "客户说.*便宜", "只关心价格", "犹豫不签", "工程客户",
        "经销商", "渠道销售", "销售策略", "销售打法", "客户异议", "只比较最低价", "只看最低价",
        "价格敏感", "采购负责人", "怎么把水泥卖给我", "怎么把这个水泥卖给我", "卖给我",
    )
    if any(re.search(cue, sales_text) for cue in sales_cues):
        # Keep compound fact + sales questions on the factual retrieval route;
        # the request text still carries the sales component to DeepSeek.
        if not any(marker in sales_text for marker in (
            "质量怎么样", "产品性能", "质量如何", "有哪些性能", "参数是多少", "性能指标", "强度等级",
        )):
            return "SALES_STRATEGY"
    customer_terms = ("客户", "经销商", "总包", "施工队", "施工单位", "工程项目", "门店", "渠道")
    sales_actions = (
        "复购", "动销", "报价", "压库存", "信任", "销售重点", "采购负责人", "只盯", "拉回项目价值",
        "合作条件", "供货", "客户分层", "客户关系", "成交", "销售转化", "销售增长", "拜访",
        "跟进客户", "怎么谈", "如何谈", "销售话术", "放进备选", "备选供应商", "进入名单", "进名单",
    )
    if any(term in sales_text for term in customer_terms) and any(action in sales_text for action in sales_actions):
        if not any(marker in sales_text for marker in ("质量怎么样", "产品性能", "性能指标", "强度等级", "具体参数")):
            return "SALES_STRATEGY"
    if is_polite_acknowledgement(text):
        return "GENERAL_GREETING"
    if ("海螺" in text or "conch" in text) and any(marker in text for marker in ("集团", "股份", "主体")) and any(
        marker in text for marker in (
            "同一个主体", "同一主体", "同一家",
            "同一个公司", "一个单位", "是不是一个",
            "有什么区别", "是什么关系", "什么关系",
        )
    ):
        return "ENTERPRISE_PRACTICE_QUERY"
    if ("海螺" in text or "conch" in text) and any(
        marker in text for marker in (
            "优势", "为什么牛", "强在哪", "厉害在哪",
            "竞争力", "好在哪里", "最牛", "最厉害",
            "最突出", "厉害吗", "实力怎么样",
            "水平如何", "做得怎么样", "口碑怎么样",
        )
    ):
        return "ENTERPRISE_PRACTICE_QUERY"
    # Questions about facts already supplied by this customer belong to the
    # session ledger. They do not require industry evidence retrieval.
    if any(marker in text for marker in (
        "稳定上传", "间歇上传", "未安装终端", "已装终端", "已安装定位终端",
        "安装定位终端", "定位终端覆盖率", "预算上限",
    )) and any(
        marker in text for marker in ("占比", "比例", "百分比", "总数", "多少", "差额")
    ):
        return "CURRENT_CONTEXT_QUERY"
    if any(marker in text for marker in ("弱覆盖", "网络覆盖", "换班窗口", "施工窗口")) and any(
        marker in text for marker in ("影响", "怎么安排", "如何安排", "怎么调整", "如何调整")
    ) and any(marker in text for marker in ("试点", "线路", "切换", "回退", "施工")):
        return "SOLUTION_CONSULTATION"
    if "可追溯" in text and any(marker in text for marker in ("目标", "验收")) and any(
        marker in text for marker in ("差多少", "相差", "差距", "差值")
    ):
        return "CURRENT_CONTEXT_QUERY"
    # A general process question is knowledge seeking; symptom words such as
    # energy use or quality must not turn it into diagnosis without a stated
    # site problem or request to troubleshoot.
    process_objects = ("回转窑", "窑系统", "水泥粉磨", "生料配比", "熟料", "带式输送", "输送带", "输送机")
    general_question_cues = ("通常", "一般", "哪些因素", "有什么影响", "主要关注", "关注哪些", "观察哪些", "趋势")
    if any(term in text for term in process_objects) and any(cue in text for cue in general_question_cues):
        return "INDUSTRY_QA"
    if any(term in text for term in ("运输线路", "试点线路", "一条线路")) and any(
        cue in text for cue in ("试点", "范围", "怎么定", "如何定", "怎么确定", "如何确定")
    ):
        return "SOLUTION_CONSULTATION"
    if any(term in text for term in ("运输调度", "运输任务", "矿山车辆")) and any(
        cue in text for cue in ("一期", "试点", "先把", "先连", "先采")
    ) and any(cue in text for cue in ("数据", "字段", "任务", "线路")):
        return "SOLUTION_CONSULTATION"
    if re.search(r"(?:你|您|砼小智).{0,12}(?:能|可以|会|是否能|能不能).{0,12}(?:确认|审批|决定).{0,8}(?:报价|采购|合同)", text):
        return "CAPABILITY_QUERY"
    if re.search(r"(?<!\d)\d+(?:\.\d+)?\s*(?:亿元|万元|万|元)", text) and any(
        marker in text for marker in ("预算", "总额", "批复", "投资金额", "金额")
    ):
        return "COMMERCIAL_CONSULTATION"
    if any(marker in text for marker in ("预算", "投入", "经费")) and any(
        marker in text for marker in ("多少", "究竟", "到底", "是多少", "上限", "总额", "边界")
    ):
        return "COMMERCIAL_CONSULTATION"
    # Casual self-referential questions belong to the conversational path; they
    # do not inherit the previous customer industry or trigger Knowledge RAG.
    if re.search(r"(?:你|您)([\u4e00-\u9fff]{1,3})不\1(?:吗|嘛)?[？?。]?$", text):
        return "GENERAL_GREETING"
    if ("海螺" in text or "conch" in text) and any(
        marker in text for marker in ("产品", "水泥品种", "产品型号", "产品目录", "商品型号")
    ) and any(marker in text for marker in ("哪些", "什么", "有什么", "有哪些", "介绍", "目录", "型号", "品种")):
        return "PRODUCT_INTRODUCTION"
    if re.search(r"(?:你|您|你们).{0,8}(?:能|可以).{0,6}介绍.{0,6}(?:企业|公司)", text):
        return "CAPABILITY_QUERY"
    # Resolve explicit sales asks and company/capability introductions before
    # the system-meta router. These are compositional intent cues, so a user
    # can phrase them freely without depending on a list of exact sentences.
    if any(term in text for term in ("报价单", "报价", "收费", "价格", "采购成本", "预算多少")) and not re.search(
        r"(?:你|您|你们).{0,8}(?:能|可以|会|支持).{0,10}(?:报价|提供报价|报价格)", text
    ):
        return "COMMERCIAL_CONSULTATION"
    if re.search(r"(?:你们|系统|数字员工|助手).{0,8}(?:能|可以|具备|支持).{0,8}(?:做什么|做哪些|哪些事情|哪些能力|什么能力)", text):
        return "CAPABILITY_INTRODUCTION"
    capability_context = any(marker in text for marker in ("能力", "解决方案", "功能", "业务功能"))
    system_workflow_context = any(marker in text for marker in ("系统", "架构", "模型")) and any(
        marker in text for marker in ("运行方式", "工作方式", "技术架构", "怎么工作", "如何工作")
    )
    if not capability_context and not system_workflow_context and (
        re.search(
            r"(?:你们(?:的|这家)?|贵公司|背后的企业|这家企业).{0,10}(?:是谁|什么公司|什么企业|介绍|了解|概况|基本情况|做什么|主营|定位)",
            text,
        ) or re.search(r"(?:介绍|了解|说说|概述|说明).{0,10}(?:你们|贵公司|这家企业|企业|公司)(?:的|背景|情况)?", text)
    ):
        return "ENTERPRISE_INTRODUCTION"
    system_meta_intent = classify_system_meta_intent(text)
    if system_meta_intent:
        return system_meta_intent
    if any(marker in text for marker in (
        "循环负荷", "标准稠度", "安定性", "凝结时间", "水化热", "水灰比", "熟料矿物", "熟料煅烧",
    )):
        return "INDUSTRY_QA"
    if any(x in text for x in ("总结", "汇总", "给领导", "整理历史", "复盘", "回顾", "归纳", "会议摘要", "汇报摘要", "前面谈到", "已知条件", "已确认的信息")):
        return "HISTORY_SUMMARY"
    if any(marker in text for marker in ("是不是需要", "是否需要", "要不要", "需不需要", "一次性更换", "全部更换", "都换掉", "全部换新")):
        return "SOLUTION_CONSULTATION"
    if any(x in text for x in ("对比", "哪个好", "哪个更", "哪个", "哪种更", "怎么选", "优缺点", "排一下优先级")) or (
        ("比较" in text and any(x in text for x in ("方案", "路线", "方式", "哪个", "优缺点"))) or
        "有什么区别" in text and any(x in text for x in ("方案", "系统", "实施", "设备", "路线", "做法", "方式"))
    ):
        return "SOLUTION_COMPARISON"
    if re.search(r"(?:预算|投入|经费).{0,16}(?:怎么|如何|安排|控制|调整|有限|不足|只剩)", text):
        return "COMMERCIAL_CONSULTATION"
    if any(x in text for x in ("多少钱", "报价", "价格", "报价单", "卖多少钱", "收费", "费用", "采购成本", "预算多少")) or re.search(r"预算\s*\d", text) or "万元能" in text:
        return "COMMERCIAL_CONSULTATION"
    if any(x in text for x in ("你好", "您好", "早上好", "下午好", "晚上好", "在吗", "在线吗", "嗨", "砼小智")) and len(text) < 22:
        return "GENERAL_GREETING"
    if any(x in text for x in ("ai都是噱头", "人工智能是噱头", "不相信ai", "ai不靠谱", "担心ai没用")):
        return "SALES_OBJECTION"
    if any(marker in text for marker in ("保证", "承诺", "确保")) and any(
        marker in text for marker in ("节能", "节约", "降低", "减少", "提升", "提高", "改善", "效果", "回本", "投资回收", "投资回报", "roi")
    ):
        # Quantified outcome assurances are evidence questions even when phrased
        # as a negotiation statement; do not downgrade them to generic chat.
        return "INDUSTRY_QA"
    if any(x in text for x in ("能做哪些", "能做什么", "哪些事情", "系统具备", "有哪些能力", "哪些能力", "能力总览", "核心能力", "业务功能", "功能总览", "如何帮助", "辅助现场诊断", "数字化解决方案能力", "系统能力")):
        if "海螺" in text or "conch" in text:
            return "ENTERPRISE_INTRODUCTION"
        return "CAPABILITY_INTRODUCTION"
    product_terms = ("产品", "水泥品种", "水泥型号", "产品型号", "产品目录", "商品型号", "sku")
    product_question_terms = ("有哪些", "有什么", "哪些产品", "产品目录", "型号", "品种", "产品清单", "产品是", "产品介绍", "的产品", "对外销售", "商品型号", "产品吗", "有没有", "是否有")
    recommendation_request = any(x in text for x in ("推荐", "最好的", "适合我", "帮我选", "给我推"))
    if not recommendation_request and any(x in text for x in product_terms) and any(x in text for x in product_question_terms):
        return "PRODUCT_INTRODUCTION"
    if ("海螺" in text or "conch" in text) and any(x in text for x in (
        "介绍", "主要业务", "从事哪些业务", "公开实践", "智能制造", "数字化转型", "数字化矿山", "企业概况", "企业介绍",
    )):
        return "ENTERPRISE_INTRODUCTION"
    if detect_intro_mode(text) or (
        any(x in text for x in ("你们公司", "贵公司", "你们的企业", "你们企业", "你们这家公司", "背后的企业", "业务范围", "主营方向"))
        and any(x in text for x in ("介绍", "什么", "概述", "了解", "说说", "做什么", "定位"))
    ) or ("你们" in text and any(x in text for x in ("介绍", "了解", "说说")) and not any(x in text for x in ("设备", "现场", "回转窑", "磨机", "矿山", "生产线"))):
        return "CAPABILITY_INTRODUCTION" if detect_intro_mode(text) == "capabilities" else "ENTERPRISE_INTRODUCTION"
    if any(x in text for x in ("怎么做", "如何做", "怎么实现", "怎样实现", "实施路线", "路线如何", "按什么路线", "分阶段实施", "怎么分阶段", "分几阶段", "解决方案", "推荐方案", "改进方案", "实施方案", "建议一个", "优化", "降低", "减少", "提高", "改善办法", "排查方案", "怎样安排改造", "怎么开展", "怎样开展", "落地路线", "应该从哪", "先从哪里", "第一阶段", "数据质量核查", "核查是否合适")):
        return "SOLUTION_CONSULTATION"
    if any(x in text for x in ("斗式提升机", "提升机")) and any(
        marker in text for marker in ("巡检", "检修", "维护", "记录")
    ):
        return "SOLUTION_CONSULTATION"
    if any(x in text for x in (
        "煤耗", "电耗", "耗电", "跳停", "停机", "故障", "质量波动", "不稳定", "配矿",
        "运输调度", "车辆调度", "车辆台账", "运输台账", "设备异常", "诊断", "吨产品", "温度波动", "人工经验", "靠人", "停得频繁",
        "车乱跑", "车经常乱跑", "矿上的车经常乱跑", "车辆乱跑", "车老乱跑", "车辆管理粗放", "调度很乱", "车经常跑错",
    )):
        return "PROBLEM_DIAGNOSIS"
    if re.search(r"(?:没有|没|缺少|暂时无|不想|不能).{0,12}(?:dcs|mes|gps|定位|设备|数据|网络|终端|改造|停产)", text) and any(
        marker in text for marker in ("怎么办", "能不能", "可以吗", "怎么", "如何", "是否", "还能")
    ):
        return "SOLUTION_CONSULTATION"
    if "模拟客户数据" in text and re.search(r"\d", text):
        return "INDUSTRY_QA"
    # The self-contained general-question fallback must follow explicit
    # current-turn business classification. Otherwise broad interrogatives
    # preempt product, commercial, solution and greeting intents.
    if is_general_knowledge_question(text):
        return "GENERAL_KNOWLEDGE_QUERY"
    if not any(marker in text for marker in (
        "水泥", "熟料", "矿山", "矿车", "运输", "调度", "车辆", "设备", "生产", "工艺", "工序",
        "能耗", "煤耗", "电耗", "质量", "企业", "海螺", "现场", "项目", "预算", "报价", "终端",
        "定位", "任务", "dcs", "mes", "烧成", "窑系统", "热工", "粉磨", "装载", "卸载", "数字化", "故障", "检修",
        "停产", "停电", "维护", "换班", "施工", "审批", "安装", "覆盖", "厂区", "弱覆盖",
        "半年", "个月", "阶段性", "目标周期", "验证目标",
    )):
        return "OUT_OF_SCOPE"
    return "INDUSTRY_QA"


def is_polite_acknowledgement(message: str) -> bool:
    """Recognize short social acknowledgements without pulling in project scope."""
    text = str(message or "").strip().lower()
    if not text or any(marker in text for marker in (
        "水泥", "熟料", "矿山", "矿车", "运输", "调度", "设备", "生产", "工艺",
        "企业", "海螺", "预算", "终端", "定位", "项目", "协议", "数据",
    )):
        return False
    compact = re.sub(r"[\s，。！？、,.!?；;：:~～]+", "", text)
    token = r"(?:谢谢(?:你|您)?|多谢(?:你|您)?|感谢(?:你|您)?|辛苦了|收到|明白了|好的|好|行|可以|不客气)"
    return bool(compact and re.fullmatch(rf"(?:{token}){{1,3}}", compact))


def is_general_knowledge_question(message: str) -> bool:
    """Identify a self-contained general question without inheriting plant context."""
    text = str(message or "").strip().lower()
    if not text or any(term in text for term in (
        "水泥", "熟料", "矿山", "矿车", "运输", "调度", "车辆", "设备", "生产", "工艺", "企业",
        "海螺", "conch", "能耗", "煤耗", "电耗", "质量", "项目", "预算", "终端", "定位",
        "任务", "dcs", "mes", "烧成", "粉磨", "施工", "网络覆盖", "停产", "停电",
        "实施", "方案", "线路", "路线", "试点", "现场", "换班", "窗口", "接口", "调研",
        "窑", "风机", "磨机", "皮带", "产线", "工序", "轨迹", "车辆", "车", "司机", "矿区",
        "台账", "作业", "停留", "阶段", "数据", "设备", "工程", "提升机", "巡检", "记录",
    )):
        return False
    opinion_cues = ("你觉得", "你认为", "你相信", "你怎么看", "意义", "价值", "有什么用")
    if any(marker in text for marker in opinion_cues):
        return True
    if not any(marker in text for marker in (
        "为什么", "为何", "是什么", "什么是", "怎么回事", "怎么形成", "如何形成", "怎么", "如何",
        "哪些", "谁", "何时", "哪一", "哪里", "多少", "请解释", "解释一下", "请介绍",
        "介绍一下", "讲讲", "请说说", "检索", "搜索", "查询", "像什么", "吗", "？", "?",
    )):
        return False
    content = text
    for marker in ("解释一下", "介绍一下", "请说说", "讲讲", "为什么", "为何", "是什么", "怎么回事", "怎么形成", "如何形成", "如何", "怎么", "哪些", "像什么", "什么", "为什么", "吗", "呢", "是", "的"):
        content = content.replace(marker, "")
    content = re.sub(r"[\s，。！？、,.!?；;：:]+", "", content)
    return len(content) >= 2


def is_general_opinion_request(message: str) -> bool:
    """Recognize open-domain stance requests without requiring a question mark."""
    text = str(message or "").strip().lower()
    if not text or any(term in text for term in (
        "水泥", "熟料", "矿山", "矿车", "运输", "调度", "车辆", "设备", "生产", "工艺", "企业",
        "海螺", "conch", "能耗", "煤耗", "电耗", "质量", "项目", "预算", "终端", "定位",
        "任务", "dcs", "mes", "烧成", "粉磨", "施工", "网络覆盖", "停产", "停电",
    )):
        return False
    explicit_opinion = any(marker in text for marker in (
        "你觉得", "你认为", "你相信", "你怎么看", "你的看法", "有什么意义", "意义是什么", "有何意义",
    ))
    if explicit_opinion:
        return True
    # Brief reflective metaphors are open conversation even when the user does
    # not phrase them as a question. Keep this compositional and exclude all
    # industrial/company/project terms above.
    abstract_subject = r"(?:人生|生活|歲月|岁月|時間|时间|命運|命运|梦想|理想|希望|坚持|努力|成长|世界|青春)"
    metaphor = r"(?:如|像|仿佛|犹如|恰似)"
    # Require a recognizable metaphor object. A broad arbitrary suffix match
    # treated malformed fragments such as "人生如萌" as complete opinions,
    # masking genuinely ambiguous input that should receive a short clarifier.
    metaphor_object = r"(?:梦|梦境|戏|歌|诗|旅程|旅途|白纸|舞台|棋局|流水|长河|镜子|修行|赌局|幻境)"
    return bool(re.search(abstract_subject + r".{0,4}" + metaphor + r".{0,2}" + metaphor_object, text))


def is_general_small_talk_statement(message: str) -> bool:
    """Recognize brief everyday observations without inheriting industrial scope."""
    text = str(message or "").strip().lower()
    if not text or any(term in text for term in (
        "水泥", "熟料", "矿山", "矿车", "运输", "调度", "车辆", "设备", "生产", "工艺", "企业",
        "海螺", "conch", "能耗", "煤耗", "电耗", "质量", "项目", "预算", "终端", "定位",
        "任务", "dcs", "mes", "烧成", "粉磨", "施工", "网络覆盖", "停产", "停电",
    )):
        return False
    casual_context = (
        "天气", "气温", "降温", "冷", "热", "下雨", "下雪", "刮风", "累", "疲惫", "辛苦",
        "风挺舒服", "风很舒服", "风有点舒服", "微风舒服",
        "想家", "回家", "想念", "无聊", "开心", "难过", "烦", "困", "紧张",
        "心情", "状态不错", "休息", "起得太早", "安静下来", "月亮", "星星", "夕阳",
        "时间过得", "日子过得", "今天过得",
    )
    if any(marker in text for marker in casual_context) and len(text) <= 48:
        return True
    # Everyday observations and self-reports are open conversation even when
    # they do not use one of the common explicit mood words. Keep this bounded
    # to short first-person/time/weather/nature statements and keep industrial
    # vocabulary excluded above.
    everyday_statement = re.search(
        r"^(?:(?:我|今天|今晚|最近|这两天|周末|早上|下班路上).{0,18}"
        r"(?:不错|挺好|很好|不太好|有点|终于|真亮|真美|舒服|紧张|累|想|怀念|休息|起得|可以)"
        r"|(?:有时候|偶尔).{0,18}(?:想|会想|安静|怀念|回忆))",
        text,
    )
    if everyday_statement and len(text) <= 48:
        return True
    # Personal longing is an emotional self-disclosure, not an industrial
    # request. Recognize the construction rather than one specific person or
    # demonstration sentence; business vocabulary was excluded above.
    personal_longing = re.search(
        r"^我(?:最近|今天)?(?:有点|很|特别)?"
        r"想(?:念)?(?:我|你|他|她|家|回家|家人|父母|孩子|朋友|亲人|对象|女朋友|男朋友)"
        r".{0,8}(?:了|呢|啊|呀|。|！|!|…)?$",
        text,
    )
    return bool(personal_longing) and len(text) <= 48


def classify_domain_intent(message: str) -> str:
    """Return a fine-grained current-turn topic, independent of session history."""
    text = str(message or "").strip().lower()
    system_meta_intent = classify_system_meta_intent(text)
    if system_meta_intent:
        return system_meta_intent
    if any(marker in text for marker in (
        "循环负荷", "标准稠度", "安定性", "凝结时间", "水化热", "水灰比", "熟料矿物", "熟料煅烧",
    )):
        return "CEMENT_PRODUCTION"
    # Name the current cement production topic before consulting session scope.
    # An explicit production question remains current even after a mining turn.
    if any(marker in text for marker in ("水泥", "熟料", "生产线", "生产过程", "生产工艺")) and (
        any(marker in text for marker in ("产能", "产量", "高产", "提产", "增产", "产出", "生产效率"))
        or ("生产" in text and any(marker in text for marker in ("高效", "效率提升", "效率高")))
    ):
        return "CEMENT_PRODUCTION"
    if any(marker in text for marker in ("水泥", "熟料", "生产线", "生产过程", "生产工艺", "熟料烧成")) and any(
        marker in text for marker in ("能耗", "煤耗", "电耗", "能效", "能源", "烧成", "粉磨", "工序", "工艺")
    ):
        return "CEMENT_PRODUCTION"
    if any(marker in text for marker in ("窑系统", "熟料烧成", "篦冷机", "水泥磨", "生料磨", "水泥包装")) and any(
        marker in text for marker in ("运行", "工艺", "检修", "恢复", "生产", "数据", "趋势", "波动", "记录", "观察", "参数", "异常")
    ):
        return "CEMENT_PRODUCTION"
    rules = (
        ("MINING_TRANSPORT_DISPATCH", ("运输调度", "派车", "车辆调度", "车经常乱跑", "车辆乱跑", "运输靠人工", "矿上的车")),
        ("MINING_VEHICLE_MANAGEMENT", ("车辆管理", "车辆定位", "车队管理", "车辆台账")),
        ("MINING_ORE_BLENDING", ("配矿", "矿石品位", "矿石混配")),
        ("MINING_BLASTING", ("爆破", "钻孔")),
        ("EQUIPMENT_MAINTENANCE", ("预测性维护", "故障预警", "设备维护", "频繁停机", "设备故障", "设备管理")),
        ("KILN_ENERGY", ("回转窑", "煤耗", "烧成能耗", "窑系统能耗")),
        ("EQUIPMENT_MAINTENANCE", ("预测性维护", "故障预警", "设备维护", "频繁停机", "设备故障", "设备管理", "跳停")),
        ("QUALITY_STABILITY", ("质量波动", "质量不稳定", "强度波动", "熟料质量")),
        ("MILL_EFFICIENCY", ("磨机", "水泥磨", "生料磨", "粉磨电耗")),
        ("BUDGET", ("预算", "万元", "投资额", "预算上限")),
        ("IMPLEMENTATION_TIMELINE", ("周期", "工期", "半年", "个月", "什么时候完成")),
        ("ROI_CONSULTATION", ("roi", "投资回报", "收益", "回本", "节省多少钱")),
        ("BIDDING", ("招标", "投标", "采购流程", "技术标")),
        ("MES", ("mes", "制造执行系统")),
        ("DCS", ("dcs", "分布式控制", "控制系统数据")),
        ("DIGITAL_TRANSFORMATION", ("数字化转型", "智能制造", "数字化矿山", "数字工厂", "数字化建设")),
    )
    for label, markers in rules:
        if any(marker in text for marker in markers):
            return label
    if classify_current_turn_intent(text) == "HISTORY_SUMMARY":
        return "HISTORY_SUMMARY"
    if classify_current_turn_intent(text) == "ENTERPRISE_INTRODUCTION":
        return "ENTERPRISE_INTRODUCTION"
    if classify_current_turn_intent(text) == "PRODUCT_INTRODUCTION":
        return "PRODUCT_INTRODUCTION"
    if classify_current_turn_intent(text) in {"SOLUTION_CONSULTATION", "SOLUTION_COMPARISON"}:
        return "SOLUTION_PLANNING"
    if classify_current_turn_intent(text) == "PROBLEM_DIAGNOSIS":
        return "INDUSTRIAL_PROBLEM_DIAGNOSIS"
    if classify_current_turn_intent(text) == "SALES_OBJECTION":
        return "SALES_OBJECTION"
    current_intent = classify_current_turn_intent(text)
    if current_intent in {
        "COMMERCIAL_CONSULTATION", "GENERAL_GREETING", "CAPABILITY_INTRODUCTION",
        "CAPABILITY_QUERY", "GENERAL_OPINION", "CURRENT_CONTEXT_QUERY",
        "CUSTOMER_PURCHASE_CONSULTATION", "SALES_STRATEGY", "SALES_EXECUTION",
    }:
        return current_intent
    if current_intent == "GENERAL_KNOWLEDGE_QUERY" or is_general_knowledge_question(text):
        return "GENERAL_KNOWLEDGE_QUERY"
    if text:
        return "INDUSTRY_QA"
    return "UNCLASSIFIED"


def is_intro_request(message: str) -> bool:
    return detect_intro_mode(message) is not None


def render_system_intro() -> str:
    architecture = " → ".join(ARCHITECTURE)
    items = "\n".join(f"{index}. {item}" for index, item in enumerate(SYSTEM_MODES, 1))
    return (
        f"【系统定位】\n{NAME} 是一套面向水泥建材行业的虚拟销售工程师系统，"
        "把需求诊断、可核验检索、可信决策、方案输出与数字人交互串成一条链路。\n\n"
        f"【系统链路】\n{architecture}。\n\n"
        f"【系统模块】\n{items}\n\n"
        "系统默认使用本地受限模板，只有在配置云模型后才启用 LLM 润色；证据与产品事实始终来自知识库，不来自模型。"
    )


def render_capability_intro() -> str:
    items = "\n".join(f"{index}. {item}" for index, item in enumerate(CAPABILITY_MODES, 1))
    return (
        f"【能力总览】\n{NAME} 的核心能力分为以下六类：\n\n{items}\n\n"
        "所有能力都以“有证据才推荐”为前提：证据不足时只给数据清单与下一步行动，不给产品结论。"
    )


def render_intro(mode: str = "enterprise") -> str:
    if mode == "system":
        return render_system_intro()
    if mode == "capabilities":
        return render_capability_intro()
    return render_company_intro()


def render_product_boundary_intro(*, conch_named: bool = False) -> str:
    """Give a truthful product response when no verified catalog is available."""
    if conch_named:
        subject = "海螺相关企业"
        boundary = "当前接入的已审核企业资料用于说明公开业务与数字化能力方向，没有可核验的完整水泥产品目录、型号清单或授权报价。"
    else:
        subject = "本演示系统"
        boundary = "砼智销是销售客服数字员工演示系统，不是水泥制造或经销主体，因此没有自营水泥SKU、产品型号或报价。"
    return (
        f"您想了解{subject}的具体产品。{boundary}"
        "我可以继续按已登记的公开资料核对具体品种或能力；如果您有产品名称、企业主体或资料链接，也可以发给我，我会按来源逐项确认。"
    )


def render_conch_public_intro(
    message: str, evidence: list[object], *, repeat_customer_context: bool = False,
    intent_override: str | None = None,
) -> str:
    """Answer a named Conch profile/product question from retrievable source excerpts.

    The caller performs the normal Knowledge API and local enterprise searches
    first. This response neither recommends a product nor treats the industry
    Evidence Gate as satisfied.
    """
    text = str(message or "")
    intent = intent_override or classify_current_turn_intent(text)
    product_query = intent == "PRODUCT_INTRODUCTION"
    price_query = intent == "COMMERCIAL_CONSULTATION" and any(
        marker in text for marker in ("多少钱", "价格", "报价", "收费", "费用")
    )
    allowed = []
    allowed_organizations = {"安徽海螺集团有限责任公司", "安徽海螺水泥股份有限公司"}
    for item in evidence or []:
        metadata = getattr(item, "metadata", {}) or {}
        organization = metadata.get("source_organization") or metadata.get("organization")
        review = metadata.get("review_status")
        if review == "approved" and (
            metadata.get("enterprise_id") == "conch" or organization in allowed_organizations
        ):
            allowed.append(item)

    if intent == "ENTERPRISE_INTRODUCTION" and allowed:
        # Build an editorially structured intro from approved retrieved excerpts;
        # do not repeat the persona greeting or paste entire retrieval chunks.
        sections = ["企业概况与主要业务"]
        source_lines: list[str] = []
        for item in allowed[:3]:
            metadata = getattr(item, "metadata", {}) or {}
            organization = metadata.get("source_organization") or metadata.get("organization") or "来源组织待核实"
            content_entity = metadata.get("mentioned_entity") or organization
            source_type = str(metadata.get("source_type") or "").upper()
            source_label = "企业官方资料" if source_type == "OFFICIAL_ENTERPRISE" else "已审核企业公开资料"
            excerpt = " ".join(str(getattr(item, "content", "") or "").split())
            sentences = [part.strip() for part in re.split(r"(?<=[。！？；])", excerpt) if part.strip()]
            excerpt = "".join(sentences[:2])[:220]
            if excerpt:
                sections.append(f"- {excerpt}")
                source_lines.append(f"- 来源：{organization}（{source_label}）；内容主体：{content_entity}；审核状态：已审核。")
        sections.extend(["资料来源与核验状态", *source_lines])
        if any(marker in text for marker in ("媒体", "报道", "新闻", "央视", "新华社")) and not any(
            str((getattr(item, "metadata", {}) or {}).get("source_type") or "").upper() == "MEDIA" for item in allowed
        ):
            sections.append("独立媒体报道来源不足；本轮检索到的是企业公开资料，不能归类为独立报道。")
        sections.append("海螺集团与安徽海螺水泥股份有限公司在资料中按不同主体分别标注。公开资料不表示砼智销与其存在合作或代理关系，也不构成产品报价或项目承诺。")
        sections.append("你更想继续了解主要业务，还是查一项具体的公开数字化实践？")
        return "\n".join(sections)

    if product_query or price_query:
        response = render_product_boundary_intro(conch_named=True)
        if allowed:
            response += "\n\n本轮已检索海螺相关公开资料；目前命中的资料用于说明企业业务或数字化方向，没有可核验的完整水泥产品目录，因此我不会把数字化平台或行业能力当作水泥 SKU。"
        else:
            response += "\n\n本轮没有取得可展示的已审核海螺产品资料，不能据此判断具体品种或价格。"
        return response

    if not allowed:
        return (
            "我已按您问的海螺企业方向执行检索，但本轮没有返回可用于企业介绍的已审核海螺来源片段。"
            "为避免把海螺集团与海螺水泥股份有限公司混为一谈，我先不补写经营范围；您可以指定集团或上市公司，或提供希望核对的公开资料。"
        )

    # Prefer exact company-report evidence over a generic enterprise-layer
    # boundary card, while retaining a second distinct source when available.
    def source_rank(item: object) -> tuple[int, float]:
        metadata = getattr(item, "metadata", {}) or {}
        content = str(getattr(item, "content", ""))
        requested_terms = ("智能制造", "数字化", "矿山", "转型")
        exact_topic = any(term in text for term in requested_terms) and any(term in content for term in requested_terms)
        named_cement = "海螺水泥" in text and metadata.get("source_organization") == "安徽海螺水泥股份有限公司"
        return (int(exact_topic or named_cement), float(getattr(item, "score", 0.0) or 0.0))

    allowed.sort(key=source_rank, reverse=True)
    lines = [
        "继续结合前面核验的海螺公开资料，您问的方向包括："
        if repeat_customer_context else
        "我按本轮检索到的公开资料介绍，并把主体与来源分开标注：",
    ]
    for item in allowed[:2]:
        metadata = getattr(item, "metadata", {}) or {}
        organization = metadata.get("source_organization") or metadata.get("organization") or "来源组织未标明"
        mentioned_entity = metadata.get("mentioned_entity") or organization
        source_type = str(metadata.get("source_type") or "").upper()
        if source_type == "OFFICIAL_ENTERPRISE":
            source_label = "企业官方资料"
        elif source_type == "MEDIA":
            source_label = "媒体来源"
        elif source_type == "GOVERNMENT":
            source_label = "政府公开资料"
        elif source_type == "INDUSTRY_PUBLICATION":
            source_label = "行业出版资料"
        else:
            source_label = "已审核公开资料"
        excerpt = " ".join(str(getattr(item, "content", "")).split())
        # Present one bounded, source-grounded claim instead of dumping a
        # retrieval chunk into the conversation. The complete passage remains
        # inspectable in Workbench under its Evidence source.
        sentences = [part.strip() for part in re.split(r"(?<=[。！？；])", excerpt) if part.strip()]
        excerpt = "".join(sentences[:2])
        if len(excerpt) > 260:
            excerpt = excerpt[:257].rstrip(" ，。；") + "…"
        if excerpt and repeat_customer_context:
            # Detailed organization/document/review metadata remains attached to
            # each Evidence item and is rendered in Expert Mode. Keep the
            # customer-facing continuation focused on the new information.
            lines.append(f"- {excerpt}")
        elif excerpt:
            lines.append(f"- 来源：{organization}（{source_label}）；内容主体：{mentioned_entity or organization}。{excerpt}")
    if repeat_customer_context:
        lines.append("公开资料不代表隶属、代理或产品承诺。")
    else:
        lines.append(
            "海螺集团与安徽海螺水泥股份有限公司是不同主体；以上按返回资料的来源组织逐条说明。"
            "这些公开资料不构成砼智销与海螺之间的隶属或代理关系，也不代表产品报价或项目承诺。"
        )
    asks_media = any(marker in text for marker in ("媒体", "报道", "宣传"))
    if asks_media:
        media_sources = [
            item for item in allowed
            if str((getattr(item, "metadata", {}) or {}).get("source_type") or "").upper()
            in {"MEDIA", "GOVERNMENT", "INDUSTRY_PUBLICATION"}
        ]
        if media_sources:
            lines.append("媒体/公开报道：以下内容仅按已核验的媒体、政府或行业出版来源说明；企业官方稿件仍标记为官方来源，不等同于独立媒体报道。")
            for item in media_sources[:2]:
                metadata = getattr(item, "metadata", {}) or {}
                lines.append(f"- 来源：{metadata.get('source_organization') or '来源未标明'}；{' '.join(str(getattr(item, 'content', '')).split())[:280]}")
        else:
            lines.append("媒体/公开报道边界：当前已核验资料主要支持企业基本情况；独立媒体报道来源不足，因此不扩写未核验的宣传评价。")
    if any(term in text for term in ("矿山", "采矿", "矿车", "运输调度")):
        lines.append("您想继续了解矿山运输、矿山调控，还是相关数据要求？")
    elif any(term in text for term in ("数字化", "智能制造", "智能工厂", "生产管理", "工业互联网")):
        lines.append("您希望我接着展开智能工厂、数字化矿山，还是生产管理方向？")
    else:
        lines.append("您想继续了解企业业务、公开实践，还是具体产品资料？")
    return "\n\n".join(lines)


def render_company_intro() -> str:
    capabilities = "需求诊断、行业知识检索、证据约束决策、方案梳理和数字人语音交互"
    return (
        f"【企业定位】我是砼智销（TongBot），本次大赛中的水泥建材行业虚拟销售客服数字员工演示系统。"
        f"{POSITIONING}\n【技术架构】SalesAgent 代理串联需求提取、Knowledge API 与 RAG、Evidence Gate 和 Decision Policy；大语言模型只辅助表达，TongBot 与 Edge TTS 负责语音交互。"
        f"\n【核心能力】当前系统覆盖{capabilities}。"
        "演示环境接入了海螺公开资料适配层用于核验相关公开信息，但这不代表本系统运营方隶属于海螺集团或海螺水泥股份有限公司。"
        "您更想了解砼智销的能力，还是海螺公开资料中的业务与数字化方向？"
    )
