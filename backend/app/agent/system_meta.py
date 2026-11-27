"""Deterministic routing and truthful responses for system-meta questions.

These are questions about the running SalesAgent, not the customer's plant.
They are answered from runtime configuration and the released architecture;
they never enter industrial extraction, Ontology, retrieval, or solution planning.
"""
from __future__ import annotations

import re
from typing import Any


_META_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("IDENTITY_QUERY", (
        "你是谁", "你叫什么", "你叫什么名字", "你是人工客服吗", "你是不是人工客服",
        "你是真人吗", "你是数字人吗", "你的身份是什么", "你是干什么的", "你是干嘛的",
        "你到底是干什么的", "你到底干什么的", "你到底干啥的", "你干什么的", "你干嘛的",
    )),
    ("MODEL_INFO_QUERY", (
        "你用的什么模型", "你使用什么模型", "你用什么模型", "你是什么模型",
        "你使用的模型", "你们用的什么模型", "你们使用什么模型", "你们用了哪些大模型",
        "你们用了什么大模型", "你们的大模型是什么", "当前使用的模型", "当前会话使用的模型",
        "你是deepseek", "你是gpt", "是不是本地模式", "当前是不是本地模式",
        "云端大模型",
    )),
    ("CAPABILITY_QUERY", (
        "你能做什么", "你有什么能力", "你能做哪些", "你能回答水泥问题吗",
        "你能介绍企业吗", "你可以介绍企业吗", "你支持哪些功能", "你能帮我做什么",
        "你能帮我们解决什么", "你能帮我们解决哪些", "你的核心能力是什么", "核心能力是什么",
        "你和普通聊天机器人有什么区别", "你跟普通聊天机器人有什么区别",
    )),
    ("ARCHITECTURE_QUERY", (
        "你的知识从哪里来", "知识从哪里来", "你是rag还是agent", "你是rag还是代理",
        "为什么不用一个大模型直接回答", "为什么不直接用一个大模型回答",
        "谁决定最终方案", "最终方案谁决定", "你的 evidence 是什么", "你的 evidence是什么意思", "你的evidence是什么意思",
        "证据是什么意思", "你怎么做推荐", "你们用了哪些技术", "数据会发到云端吗",
        "数据会不会发到云端", "会把数据发到云端吗", "你会把数据发到云端吗",
        "本地模式", "云端模式", "大模型挂了还能不能用", "deepseek挂了还能不能用",
        "系统架构", "系统是怎么工作的", "模型和知识库分别负责什么",
        "你凭什么这么推荐", "你凭什么这么说", "刚才的依据是什么", "刚才这条建议有什么证据",
        "你说的这个有证据吗", "这条结论的证据", "资料来源是什么", "刚才那条建议的资料来源",
    )),
    ("SYSTEM_META_QUERY", (
        "系统的运行方式", "系统运行方式", "模型路由和知识库", "系统用了什么技术",
    )),
)


def is_previous_model_call_query(message: str) -> bool:
    text = re.sub(r"\s+", " ", str(message or "").strip().lower())
    has_previous_turn = any(marker in text for marker in ("刚才", "上一轮", "前一轮", "上一次", "刚刚"))
    has_actual_call = any(marker in text for marker in ("实际调用", "真正调用", "实际使用", "真正使用", "调用了", "使用了"))
    asks_model = any(marker in text for marker in ("哪个模型", "什么模型", "哪种模型", "哪个大模型", "什么大模型"))
    return has_previous_turn and (has_actual_call or asks_model) and "模型" in text


def classify_system_meta_intent(message: str) -> str | None:
    """Return a specific system-meta intent, with no dependence on history."""
    text = re.sub(r"\s+", " ", str(message or "").strip().lower())
    if not text:
        return None
    capability_overview = any(marker in text for marker in ("核心能力", "解决方案能力", "业务功能", "系统能力"))
    direct_self_question = bool(
        re.search(r"(?:你|您|你们|系统).{0,8}(?:能(?!力)|可以|会|支持|适合|有什么)", text)
        or re.search(r"(?:核心)?能力.{0,4}(?:是什么|有哪些|有多少)", text)
    )
    if capability_overview and not direct_self_question:
        return "CAPABILITY_INTRODUCTION"
    self_reference = bool(re.search(r"(?:你|您|你们|砼小智|这个系统|这套系统|本系统|当前系统|这个助手|\bthis\b)", text))
    if any(marker in text for marker in ("你们的企业", "你们企业", "你们公司", "贵公司", "背后的企业")) and any(
        marker in text for marker in ("介绍", "了解", "说说", "概况")
    ):
        return "ENTERPRISE_INTRODUCTION"
    if re.search(r"(?:你|您|你们).{0,6}(?:能|可以).{0,4}介绍.{0,4}(?:企业|公司)", text):
        return "CAPABILITY_QUERY"
    if is_previous_model_call_query(text):
        return "MODEL_INFO_QUERY"
    asks_runtime_status = any(marker in text for marker in (
        "运行正常", "正常吗", "是否正常", "健康吗", "健康状态", "运行状态", "在线吗", "可用吗", "是否可用",
    ))
    names_knowledge_api = any(marker in text for marker in ("knowledge api", "knowledgeapi", "知识api", "知识服务"))
    if names_knowledge_api and asks_runtime_status:
        return "ARCHITECTURE_QUERY"
    if any(marker in text for marker in ("企业", "公司", "集团")) and any(
        marker in text for marker in ("介绍", "了解", "说说", "概况", "业务范围", "做什么", "主营", "定位")
    ):
        return "ENTERPRISE_INTRODUCTION"
    # Public facts about a named company belong to retrieval, even if the
    # sentence is phrased as a request to the assistant to introduce them.
    if ("海螺" in text or "conch" in text) and any(token in text for token in (
        "公开", "年报", "绿色低碳", "智能工厂", "数字化转型", "数字化矿山", "经营板块",
        "客户", "实践", "披露", "来源", "产能", "业务",
    )):
        return "ENTERPRISE_INTRODUCTION"
    if self_reference and re.search(r"(?:普通|通用).{0,5}(?:大模型|模型)|大模型|通用模型|聊天机器人|chatgpt|gpt", text) and re.search(
        r"(?:区别|不同|相比|比较|差别|边界)", text
    ):
        return "CAPABILITY_QUERY"
    # In an ongoing conversation, the demonstrative "这" can refer to this
    # assistant. Keep this comparison shape distinct from a general question
    # about the named model itself (for example, "ChatGPT是什么").
    if re.search(r"这(?:和|跟).{0,20}(?:普通|通用)?(?:大模型|模型|聊天机器人|chatgpt|gpt).{0,10}(?:区别|不同|差别)", text):
        return "CAPABILITY_QUERY"
    if re.search(r"(?:为什么|为何).{0,24}(?:大模型|模型).{0,16}(?:直接|回答|替代)|(?:为什么|为何).{0,24}(?:直接|回答).{0,16}(?:大模型|模型)", text):
        return "ARCHITECTURE_QUERY"
    current_model_use = bool(re.search(
        r"(?:你|您|你们|砼小智|本系统|这个系统|当前系统).{0,12}(?:现在|当前|本轮|实际|正在)?"
        r".{0,4}(?:使用|调用|运行|启用|接入|用|是).{0,12}"
        r"(?:大语言模型|大型语言模型|大模型|模型|llm|deepseek|chatgpt|gpt|claude|gemini)", text
    )) and any(mark in text for mark in ("吗", "么", "？", "?", "哪", "什么", "是不是", "是否"))
    if current_model_use or ((self_reference or re.search(r"(?:当前|现在|本轮|本次|实际|正在|底层).{0,12}(?:运行|使用|启用|调用|用|模型)", text)) and re.search(r"(?:当前|现在|本轮|本次|实际|正在).{0,12}(?:运行|使用|启用|调用|用).{0,10}(?:模型|大模型)|(?:模型|大模型).{0,8}(?:是什么|哪一种|哪种|哪个)|(?:哪种|哪个|什么).{0,8}(?:模型|大模型)", text)):
        return "MODEL_INFO_QUERY"
    system_component = any(token in text for token in ("knowledge api", "知识库", "rag", "deepseek", "云端模型", "表达模型"))
    runtime_failure = any(token in text for token in ("没网络", "无网络", "断网", "挂了", "故障", "不可用", "超时", "失败"))
    if system_component and runtime_failure:
        return "ARCHITECTURE_QUERY"
    if self_reference and "证据" in text and any(token in text for token in ("结论", "事实", "来源")) and any(token in text for token in ("补", "编", "造", "自己", "凭什么")):
        return "ARCHITECTURE_QUERY"
    if re.search(r"(?:你|您|你们).{0,12}(?:刚才|前面|上一轮|提到|说的|回答的).{0,16}(?:依据|证据|来源|出处)", text):
        return "ARCHITECTURE_QUERY"
    implied_self_question = text.startswith(("能否", "能不能", "可以", "可不可以", "是否能", "能")) and any(
        marker in text for marker in ("吗", "么", "？", "?")
    )
    if (self_reference or implied_self_question) and any(token in text for token in ("保证", "承诺", "正式报价", "报价单")) and any(token in text for token in ("效果", "效率", "收益", "节省", "产品", "价格", "报价", "多少钱")):
        return "CAPABILITY_QUERY"
    if self_reference and any(token in text for token in ("资料", "证据", "来源", "核实", "核验")) and any(
        token in text for token in ("没有答案", "找不到", "无法核实", "哪些是", "哪些属于", "区分", "分开", "怎么处理", "如何处理", "怎样处理")
    ):
        return "ARCHITECTURE_QUERY"
    if any(token in text for token in ("资料", "证据", "来源")) and any(
        token in text for token in ("没有答案", "找不到", "无法核实")
    ) and any(token in text for token in ("怎么办", "怎么处理", "如何处理", "怎样处理", "会怎样")):
        return "ARCHITECTURE_QUERY"
    if self_reference and re.search(r"(?:你|您|你们).{0,8}(?:能|可以|会|支持|适合).{0,10}(?:做什么|干什么|做哪些|帮助|解决|能力|介绍|查|报价|记住)", text):
        return "CAPABILITY_QUERY"
    # Treat open-endedness and self-evaluation as questions about the assistant,
    # before the generic industry QA fallback. These are intent predicates,
    # not a list of complete customer sentences.
    if self_reference and re.search(r"(?:只会|只能|是否会|会不会|能不能).{0,12}(?:脚本|固定话术|预设|自由|问题|回答)|(?:脚本|固定话术|预设).{0,10}(?:回答|对话|流程)", text):
        return "CAPABILITY_QUERY"
    if self_reference and re.search(r"(?:厉害|聪明|水平|本事).{0,6}(?:吗|呢|如何|怎么样)?[？?！!。.]?$", text):
        return "CAPABILITY_QUERY"
    if self_reference and re.search(r"(?:你|您).{0,8}(?:瞎说|胡说|乱说|编造)", text):
        return "CAPABILITY_QUERY"
    if self_reference and (
        re.search(r"(?:你|您).{0,5}(?:是谁|叫什么|叫什么名字|是干什么的|是干嘛的|到底干啥的|干嘛的)", text)
        or re.search(r"(?:你|您).{0,8}(?:是|平时|主要).{0,8}(?:做什么|干什么|干嘛|什么工作|哪类工作)", text)
        or re.search(r"(?:你|您).{0,8}(?:负责什么工作|做哪类工作|定位是什么)", text)
    ):
        return "IDENTITY_QUERY"
    if any(term in text for term in ("普通通用大模型", "通用大模型和", "普通聊天机器人")) and any(
        term in text for term in ("区别", "边界", "不同", "相比", "比较")
    ):
        return "CAPABILITY_QUERY"
    # Route questions about the assistant's own capabilities before generic
    # industry query classification. These predicates describe dialog intent,
    # not canned answers; current-turn facts such as a named enterprise still
    # take precedence when the user is asking about that enterprise.
    if "海螺" not in text and not re.search(r"(?:海螺|conch).{0,10}(?:产品|公开|年报|实践|来源|业务|客户)", text):
        capability_subject = bool(re.search(r"(?:你|您|你们|系统).{0,8}(?:能|可以|会|支持|适合|能力)", text)) or any(
            token in text for token in ("砼小智", "这个系统", "你们系统", "这套系统")
        )
        capability_predicate = any(token in text for token in (
            "适合", "做什么", "干什么", "干嘛", "介绍", "查到", "查找", "展示", "显示",
            "播出来", "语音", "记住", "记忆", "分阶段", "现场约束", "正式产品报价",
            "报价吗", "报价", "承诺", "保证", "证据依据", "证据来源", "区别", "使用边界",
            "把行业建议", "公开资料来源", "调用外部工具", "调用工具", "使用工具",
        )) or bool(re.search(r"(?:瞎说|胡说|乱说|编造|故障|挂了|不可用|没网络|无网络)", text))
        if capability_subject and capability_predicate:
            return "CAPABILITY_QUERY"
    # Named-company public facts are retrieval questions. Avoid sending them
    # through the generic industrial diagnosis entry point.
    if ("海螺" in text or "conch" in text) and any(token in text for token in (
        "公开", "年报", "绿色低碳", "智能工厂",
        "数字化转型", "数字化矿山", "经营板块", "公开来源", "客户吗",
        "是不是客户", "实践", "披露", "来源为准", "了解", "别编数据",
    ) or (
        ("海螺" in text or "conch" in text)
        and "客户" in text
        and any(token in text for token in ("砼智销", "我们", "你们", "本系统", "合作"))
    )):
        return "ENTERPRISE_INTRODUCTION"
    if "模型路由和知识库" in text:
        return "SYSTEM_META_QUERY"
    for intent, phrases in _META_RULES:
        if any(phrase in text for phrase in phrases):
            return intent
    # A named organization plus an evaluative or introductory question is a
    # request for public enterprise information, even without a fact keyword.
    if re.search(r"(?:海螺|conch)", text) and re.search(
        r"(?:怎么样|如何|什么情况|情况如何|介绍|了解|概况)", text
    ):
        return "ENTERPRISE_INTRODUCTION"
    # Flexible forms for model questions while avoiding industrial questions
    # such as "煤耗预测模型需要哪些参数".
    if re.search(r"(?:你|你们|系统).{0,8}(?:用|使用|运行).{0,8}(?:什么|哪种|哪个).{0,5}(?:大?模型)", text):
        return "MODEL_INFO_QUERY"
    if re.search(r"(?:你|你们).{0,8}(?:是|属于).{0,4}(?:rag|agent|大模型)", text):
        return "ARCHITECTURE_QUERY"
    return None


def render_system_meta_reply(intent: str, llm: Any, message: str = "") -> str:
    """Build a concise, factual answer from the effective runtime provider."""
    configured = bool(getattr(llm, "configured", False))
    provider = str(getattr(llm, "provider", "") or "").strip().lower()
    model = str(getattr(llm, "model", "") or "").strip()
    mode = str(getattr(llm, "mode", "") or "").strip().upper()
    if mode == "ENHANCED" and configured and provider and model:
        provider_label = {"deepseek": "DeepSeek", "openai": "OpenAI"}.get(provider, provider)
        runtime = f"当前会话已启用增强表达，业务回复的人格表达层配置为 {provider_label} 模型 {model}；系统元信息问题本身仍由本地确定性逻辑回答。"
    elif mode == "ENHANCED":
        runtime = "当前已选择增强表达模式，但云端凭据或模型配置不完整，实际回复自动使用本地稳定表达。"
    elif configured and provider and model:
        provider_label = {"deepseek": "DeepSeek", "openai": "OpenAI"}.get(provider, provider)
        runtime = f"当前会话的人格表达层配置为 {provider_label} 模型 {model}。"
    elif configured:
        provider_label = {"deepseek": "DeepSeek", "openai": "OpenAI"}.get(provider, "已配置的大模型")
        runtime = f"当前自然语言表达层使用已配置的{provider_label}表达服务；运行时未提供可核验的模型名称。"
    else:
        runtime = "当前会话的自然语言表达层使用本地受限模板模式（local_template）；云端大模型适配器没有在当前会话启用。"

    identity = "我是砼智销的工业销售数字员工砼小智。"
    architecture = (
        "SalesAgent负责理解当前需求、调用水泥行业知识与Ontology，并由Evidence Gate和Decision Policy控制证据及决策；"
        "表达模型只负责措辞，不决定事实或推荐结论。"
    )
    if intent == "IDENTITY_QUERY":
        return (
            f"{identity}我面向水泥建材行业做销售咨询，能围绕现场问题协助梳理需求、查找可核验的行业资料，"
            "并讨论有边界的实施思路。涉及客户现场和企业事实时，我会说明证据与待核验项。"
        )
    if intent == "MODEL_INFO_QUERY":
        return f"{identity}{runtime}{architecture}"
    if intent == "CAPABILITY_QUERY":
        query = str(message or "").lower()
        if any(marker in query for marker in ("脚本", "固定话术", "预设", "自由提问", "任意问题", "只能")):
            return (
                f"{identity}我可以理解并回应当前这轮提出的问题，不依赖固定问答脚本；"
                "遇到水泥行业事实时会按需检索可核验资料，涉及具体现场方案时会说明条件和待核验项。"
            )
        if any(marker in query for marker in ("厉害", "聪明", "水平", "本事")):
            return (
                f"{identity}是否算“厉害”要看具体任务：我擅长水泥建材场景的需求梳理、证据检索和有边界的方案讨论；"
                "我也有明确局限：现场数据不全时不能替代勘查或承诺实施效果。你可以直接问一个具体问题来检验。"
            )
        if any(marker in query for marker in ("普通聊天机器人", "普通通用大模型", "通用大模型和", "使用边界")):
            return (
                f"{identity}我的定位是水泥建材行业售前咨询：可以结合多轮沟通整理现场约束，检索并展示可追溯资料，"
                "再按证据边界讨论方案和实施条件。与通用聊天工具相比，重点是行业场景和可核验过程；"
                "我不能替代现场勘查，也不会把未经核实的效果或报价说成承诺。"
            )
        if any(marker in query for marker in ("报价", "价格", "正式产品")):
            return f"{identity}我可以协助梳理需求和预算边界，但不能签发正式产品报价或替代授权销售主体定价；正式报价需要由对应企业按产品、数量、交付和商务条件核定。"
        if any(marker in query for marker in ("承诺", "保证", "确定效果")):
            return f"{identity}我会把行业建议、现场待核验条件和已确认事实分开表达，不会把方向性建议说成确定承诺；效率、收益和工期需要用现场基线及双方确认的验收口径核实。"
        if any(marker in query for marker in ("证据依据", "证据来源", "公开资料来源", "查到企业公开资料")):
            return f"{identity}涉及企业或行业事实时，我可以检索已审核资料并在回复和工作台展示来源；如果本轮没有匹配证据，会说明缺口，不会临时找一条无关材料来支撑结论。"
        if any(marker in query for marker in ("数字人语音", "语音播", "播出来")):
            return f"{identity}页面支持对已生成回复进行语音播报，并在播放时联动数字人嘴型；是否出声取决于浏览器音频权限和当前语音服务状态。"
        if any(marker in query for marker in ("记住", "预算约束", "前面确认")):
            return f"{identity}在当前会话内可以延续已确认的预算、停产约束和目标周期；发生更正时按最新确认值更新。会话结束或重置后是否保留，取决于演示环境的会话存储设置。"
        if any(marker in query for marker in ("现场约束", "分阶段咨询")):
            return f"{identity}可以把预算、生产连续性、数据基础和目标周期作为方案边界，协助拆成盘点、试点和后续评估阶段；具体范围与工期仍需现场核验。"
        if "适合" in query and any(marker in query for marker in ("哪类", "哪些", "什么")):
            return f"{identity}适合协助水泥生产、设备运维、质量与矿山物流等场景做需求梳理、行业资料查询和有边界的方案讨论；涉及现场事实或正式推荐时仍需证据与现场条件支持。"
        return (
            f"{identity}我可以协助水泥生产场景问答、需求梳理、行业资料检索、分阶段方案咨询和实施条件评估；"
            "也能在多轮沟通中延续已确认的现场约束，并通过数字人语音播报回复。"
            "具体产品事实和推荐仍以已核验资料及决策规则为准。"
        )
    if intent == "ARCHITECTURE_QUERY":
        query = str(message or "").lower()
        if any(marker in query for marker in ("资料", "证据", "来源", "核实", "核验")) and any(
            marker in query for marker in ("没有答案", "找不到", "无法核实", "哪些是", "哪些属于", "区分", "分开", "怎么处理", "如何处理", "怎样处理")
        ):
            return (
                f"{identity}我会把检索到的已审核资料作为可追溯依据，并把基于现场约束的方向性建议单独标明；"
                "如果没有与当前问题匹配的资料，会说明证据缺口，不会把相近片段当作答案。"
            )
        if any(marker in query for marker in ("云端", "外传", "数据会", "会不会发")):
            if configured:
                boundary = (
                    "当前表达层已配置云模型；发送范围限于经安全白名单处理的结构化摘要和待润色回复，"
                    "不会把完整对话历史、session_id、本地路径或Evidence原文放入表达请求。"
                )
            else:
                boundary = (
                    "当前表达层使用本地模板，本会话没有调用云端大模型。Knowledge API 的部署位置由运行环境配置决定，"
                    "因此我不会据此承诺整个系统的数据一定不离开本机或内网。"
                )
            return f"{identity}{runtime}{boundary}"
        if any(marker in query for marker in ("挂了", "故障", "不可用", "超时")):
            fallback = (
                "云端表达调用失败或超时会回退到已审核的本地候选回复，不会因此阻断聊天。"
                if configured else "当前表达层已经运行在本地模板模式，不依赖云端大模型生成回复。"
            )
            return f"{identity}{runtime}{fallback}SalesAgent仍负责需求理解、证据判断和决策控制。"
        return (
            f"{identity}系统采用SalesAgent编排行业知识检索、Ontology分析、Evidence Gate和Decision Policy；"
            f"{runtime}表达模型只负责把已核验的结果组织成自然语言，不直接判定证据或方案。"
        )
    return (
        f"{identity}{runtime}行业知识来自当前配置的水泥行业知识服务及项目内已审核的企业知识资产；"
        "是否调用外部表达服务只由当前运行配置决定，表达模型不作为业务事实来源。"
    )
