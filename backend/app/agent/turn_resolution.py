"""Deterministic current-turn intent, dialog-act and topic resolution.

This module enriches the existing router/context path. It is not a separate
agent chain and never decides evidence grounding or recommendation permission.
"""
from __future__ import annotations

import re
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.prompts.company_profile import classify_current_turn_intent, classify_domain_intent, is_general_knowledge_question
from app.agent.scene_classifier import classify_scenario, match_scenario_option, scenario_options


MINING_TOPIC = "MINING_TRANSPORT_SOLUTION"
ENTERPRISE_TOPIC = "ENTERPRISE_INTRODUCTION"
PENDING_QUESTION_TTL_TURNS = 3
logger = logging.getLogger(__name__)


def _current_request_anchors(message: str) -> list[str]:
    """Extract a few content anchors without retaining the raw query."""
    current_request = _request_after_topic_switch(message) or str(message or "")
    text = re.sub(r"\s+", "", current_request).lower()
    from app.prompts.company_profile import is_general_small_talk_statement
    if is_general_small_talk_statement(current_request):
        casual_topics = (
            ("天气", ("天气", "气温", "降温", "冷", "热", "下雨", "下雪", "刮风")),
            ("想家", ("想家", "想念家", "家乡")),
            ("时间", ("时间过得", "日子过得", "时光过得", "时间")),
            ("辛苦", ("累", "疲惫", "辛苦", "困")),
        )
        return list(dict.fromkeys(
            label for label, markers in casual_topics
            if any(marker in text for marker in markers)
        ))
    if is_general_knowledge_question(current_request):
        content = text
        for marker in ("为什么", "为何", "是什么", "怎么回事", "怎么形成", "如何形成", "如何", "怎么", "哪些", "什么", "吗", "呢", "是", "的", "？", "?", "。"):
            content = content.replace(marker, "")
        content = re.sub(r"[，、,.!！?？；;：:]", "", content)
        chunks = re.findall(r"[\u4e00-\u9fff]+", content)
        anchors: list[str] = []
        for chunk in chunks:
            if len(chunk) <= 3:
                anchors.extend(chunk)
            anchors.extend(chunk[index:index + 2] for index in range(max(0, len(chunk) - 1)))
        return list(dict.fromkeys(anchor for anchor in anchors if anchor))[:3]
    fillers = (
        "是不是需要", "你只会", "你只能", "按照", "怎么才能", "怎么样才能", "怎么样", 
        "是什么意思", "是什么含义", "含义是什么", "什么意思", "什么情况", "情况如何", "如何", "怎样", "什么", "哪些", "是否", "是不是", "通常经过", "通常", "经过", "在哪里", "在哪", "主要",
        "能不能", "能否", "可以吗", "需要", "全部", "一次性", "我们是一家", "我们是", "干什么", "干嘛", "做什么",
        "你们", "我们", "请问", "请教", "回答问题", "回答", "问题", "企业", "公司", "你刚才说的", "刚才说的", "说的", "刚才的", "之前的", "继续", "接着", "刚才", "提到的", "提到", "意思",
        "集团", "有哪些", "有哪一些", "还没有", "吗", "呢", "在", "内", "把", "才", "能", "你", "您", "的",
    )
    for filler in fillers:
        text = text.replace(filler, " ")
    text = re.sub(r"\d+(?:\.\d+)?\s*(?:万元|万|元|%|个月|年)?", " ", text)
    anchors: list[str] = []
    for chunk in re.findall(r"[a-z0-9_+#.-]+|[\u4e00-\u9fff]+", text):
        if re.fullmatch(r"[a-z0-9_+#.-]+", chunk):
            if len(chunk) >= 2:
                anchors.append(chunk)
            continue
        if 2 <= len(chunk) <= 5:
            anchors.append(chunk)
        # Keep compact content terms as well as longer fragments. Short terms
        # such as "高产" can be the only substantive part of a concise query;
        # generic interrogative/action words are filtered below.
        for size in (4, 3, 2):
            anchors.extend(
                chunk[index:index + size]
                for index in range(max(0, len(chunk) - size + 1))
                if chunk[index:index + size].strip()
            )
    generic = {
        "哪些", "什么", "如何", "怎么", "怎样", "是否", "可以", "应该", "目前", "当前", "问题", "环节", "影响", "变化",
        "先看", "先排", "排查", "可能", "关联", "比较", "参数", "趋势", "观察", "发生", "现场", "通常", "主要", "建议", "至少", "想评估", "怎样用", "帮助识别",
        "需要关注", "什么约束", "如何安排", "怎样影响", "能够", "可以先", "选择", "计划需", "如何设计", "分阶段", "观察和",
        "关键", "安排", "初步", "状态", "检查", "逐月", "升高", "还没", "有产",
    }
    useful = [term for term in set(anchors) if term not in generic and not any(stop in term for stop in generic) and len(term) >= 3]
    # Keep a small number of content-bearing short terms alongside phrases.
    # Long sliding n-grams often have no literal match in a sound paraphrase
    # (for example, "风机振动" vs. "振动变化趋势").
    long_anchors = sorted(set(useful), key=lambda term: (-len(term), text.find(term), term))[:5]
    short_anchors = []
    for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
        short_anchors.extend(
            chunk[index:index + 2]
            for index in range(0, len(chunk) - 1, 2)
            if chunk[index:index + 2] not in generic
        )
    short_anchors = list(dict.fromkeys(short_anchors))[:3]
    return list(dict.fromkeys(long_anchors + short_anchors))[:8]


def _is_short_context_confirmation(message: str, context: dict[str, Any] | None = None) -> bool:
    compact = re.sub(r"\s+", "", str(message or ""))
    prior_answer = str((context or {}).get("last_assistant_answer") or "")
    if len(compact) > 8 or not prior_answer or not any(marker in compact for marker in ("是", "对", "没错", "确实", "不是")):
        return False
    referent = compact.strip("是对没错确实不是")
    return bool(referent and referent in prior_answer)


def classify_dialog_act(message: str, context: dict[str, Any] | None = None) -> str:
    text = str(message or "").strip()
    compact = re.sub(r"[\s，。！？、,.!?；;：:]+$", "", text.replace(" ", ""))
    ctx = context or {}
    if any(marker in compact for marker in ("跳过这个问题", "先不回答", "不方便回答", "暂时不回答", "不想回答", "先跳过")):
        return "CANCEL_PENDING_QUESTION"
    if _is_short_context_confirmation(compact, ctx):
        return "ELLIPTICAL_FOLLOWUP"
    if "补充" in compact and any(marker in compact for marker in ("怎么设计", "如何设计", "设计一期", "怎么安排一期")):
        return "REQUEST_PLAN"
    if re.search(r"^(?:不是|不对|更正|改成|说错了|刚才说错|准确说|应该说|修正一下|补充一下|预算改成|我前面表达不准确)", compact) or any(
        marker in compact for marker in ("前面说错", "刚才说错", "补充更正", "最新盘点", "表达不准确", "缩短为", "缩短到", "延长至", "延长到", "改为")
    ) or re.search(r"[^，。；]{1,16}不是[^，。；]{1,16}[，,、]?是", compact):
        return "CORRECTION"
    if any(marker in compact for marker in (
        "继续刚才", "继续之前", "继续前面", "接着刚才", "接着之前", "接着前面",
        "回到刚才", "回到前面", "继续上一个话题", "接着说完", "沿用前面",
    )):
        return "CONTINUE_PREVIOUS_TOPIC"
    if any(marker in compact for marker in ("先不聊", "先不讨论", "先不談", "暂时不谈", "暂时不聊", "换个话题", "说点别的", "切到", "切回", "换到", "我们先说", "暂时放下", "另一个问题")) or ("之前" in compact and "先讲" in compact) or ("回到" in compact and len(compact) <= 30):
        return "TOPIC_SWITCH"
    if _is_summary_request(compact):
        return "REQUEST_SUMMARY"
    if any(marker in compact for marker in ("是什么意思", "是什么含义", "含义是什么", "怎么理解", "原理是什么")):
        return "QUESTION"
    if any(marker in compact for marker in ("类似案例", "相似案例", "有没有案例", "有无案例", "相关案例")):
        return "QUESTION"
    has_phase_one_constraints = (
        any(marker in compact for marker in ("\u9884\u7b97", "\u4e07\u5143"))
        and any(marker in compact for marker in ("\u4e0d\u80fd\u505c\u4ea7", "\u4e0d\u505c\u4ea7", "\u4e0d\u5f71\u54cd\u751f\u4ea7"))
        and any(marker in compact for marker in ("6\u4e2a\u6708", "\u516d\u4e2a\u6708", "\u534a\u5e74"))
        and any(marker in compact for marker in ("\u600e\u4e48\u8bbe\u8ba1", "\u5982\u4f55\u8bbe\u8ba1", "\u8bbe\u8ba1\u4e00\u671f", "\u4e00\u671f\u65b9\u6848", "\u600e\u4e48\u5b89\u6392"))
    )
    if has_phase_one_constraints:
        return "REQUEST_PLAN"
    if _is_contextual_followup(compact, ctx):
        return "ELLIPTICAL_FOLLOWUP"
    if len(compact) <= 42 and any(marker in compact for marker in (
        "刚才", "前面提到", "前面说", "上一轮", "上次你", "继续说", "接着说",
        "没听懂", "大白话", "说通俗", "说简单点", "说得简单",
    )):
        return "ELLIPTICAL_FOLLOWUP"
    if _enterprise_referent(compact, ctx) or compact in {"继续", "第二个", "第一个", "第三个", "这个怎么做", "那预算呢"} and (
        ctx.get("last_assistant_topic") or ctx.get("last_assistant_offered_options")
    ):
        return "ELLIPTICAL_FOLLOWUP"
    # A mention of a missing "data summary" is an information update, not a
    # request to summarize the conversation. Require an explicit summary act.
    if any(marker in compact for marker in (
        "采集哪些数据", "需要采集什么数据", "需要哪些数据", "数据清单", "采哪些数据",
        "第一阶段要采", "车辆定位数据", "哪些字段", "最少需要什么数据", "准备哪些现场数据",
        "台账字段", "留存什么数据", "采集什么信息", "还要补充哪些数据", "需要上传哪些信息",
    )):
        return "REQUEST_DATA_REQUIREMENT"
    if any(marker in compact for marker in (
        "分阶段", "实施路线", "按什么路线", "怎么实施", "如何实施", "怎么落地", "实施方案", "路线怎么",
        "从哪一步开始", "按阶段", "实施顺序", "怎么规划", "怎么推进", "怎么设计", "分几期", "分三期",
        "怎么安排", "如何分期", "分期落地", "规划数字化建设", "怎么应对", "应对措施",
    )) or re.search(r"(?:给我|给出|提供).{0,12}(?:方案|方向|建议|路线|做法)|可行方向|实施建议", compact):
        return "REQUEST_PLAN"
    if any(marker in compact for marker in (
        "是不是", "是否需要", "是否都要", "是否应该", "要不要", "需不需要", "能不能先", "可不可以先",
        "能否先", "必须全部", "需要全部更换吗", "是否必须",
    )) or re.search(r"(?:需要|必须|可以|能不能|能否).{0,18}吗$", compact):
        return "REQUEST_CONFIRMATION"
    if any(marker in compact for marker in ("对比", "有什么区别", "哪个更适合", "优缺点")):
        return "REQUEST_COMPARISON"
    if any(mark in text for mark in ("？", "?")) or any(marker in compact for marker in ("什么", "哪些", "怎么", "如何", "为什么", "多少", "哪种", "能不能", "可以吗", "是否")):
        return "QUESTION"
    return "INFORM"


def _request_after_topic_switch(message: str) -> str | None:
    """Return a substantive current-turn clause after a topic-switch preface."""
    text = str(message or "").strip()
    compact = text.replace(" ", "")
    markers = (
        "暂时放下", "先不聊", "先不讨论", "暂时不谈", "换个话题", "切到", "切回",
        "换到", "说点别的", "回到", "另一个问题",
    )
    marker = next((item for item in markers if item in compact), None)
    position = compact.find(marker) if marker else -1
    if position < 0:
        return None
    tail = compact[position:]
    # Strip the transition preface up to the first clause boundary. A question
    # without a boundary is kept intact when its request predicate is explicit.
    parts = re.split(r"[，,：:；;。]", tail, maxsplit=1)
    clause = parts[1].strip() if len(parts) > 1 else ""
    if not clause:
        if marker in {"回到", "切回"}:
            topic_hint = parts[0][len(marker):].strip()
            if topic_hint and any(token in topic_hint for token in ("矿山", "矿区", "矿车", "运输调度")):
                return topic_hint
        return None
    request_markers = (
        "怎么", "如何", "怎样", "哪些", "哪个", "什么", "是否", "能否", "可以", "请", "介绍", "说明", "设计", "分析", "比较", "为什么",
    )
    explicit_return = clause.startswith("回") and any(
        token in clause for token in ("矿山", "矿区", "矿车", "运输调度", "海螺", "企业")
    )
    if not (explicit_return or any(item in clause for item in request_markers) or "?" in clause or "？" in clause):
        return None
    if explicit_return:
        return re.sub(r"^回(?:到)?", "", clause)
    if marker in {"回到", "切回"}:
        topic_hint = parts[0][len(marker):].strip()
        if topic_hint:
            return topic_hint + " " + clause
    return clause


def _pending_question_descriptor(question: str, resolution: dict[str, Any], turn: int) -> dict[str, Any] | None:
    """Describe the semantic answer slot implied by the assistant's last question."""
    value = re.sub(r"\s+", "", str(question or ""))
    if not value:
        return None
    intent = str(
        resolution.get("parent_intent")
        or resolution.get("intent")
        or resolution.get("semantic_intent")
        or ""
    )
    topic = str(resolution.get("current_turn_topic") or "UNKNOWN")
    compact_question = re.sub(r"\s+", "", value)
    if re.search(r"主体(?:结构|混凝土)?.{0,4}(?:是否|用不用|采用吗|使用吗).{0,6}(?:商品混凝土|商混)", compact_question):
        return {
            "type": "PURCHASE_SLOT_FILL", "asked_turn": turn,
            "topic": "CUSTOMER_PURCHASE", "parent_topic": "CUSTOMER_PURCHASE",
            "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION",
            "expected_slot": "ready_mixed_concrete_for_main_structure",
            "expected_slots": ["ready_mixed_concrete_for_main_structure"],
            "accepted_values": [True, False], "options": [], "question": value[:240],
        }
    if any(token in compact_question for token in ("项目所在城市", "项目城市", "施工项目在哪个城市", "施工地点在哪个城市")):
        return {
            "type": "PURCHASE_SLOT_FILL", "asked_turn": turn,
            "topic": "CUSTOMER_PURCHASE", "parent_topic": "CUSTOMER_PURCHASE",
            "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION",
            "expected_slot": "project_city", "expected_slots": ["project_city"],
            "accepted_values": [], "options": [], "location_role": "PROJECT_LOCATION",
            "question": value[:240],
        }
    if "是指" in value and value.endswith(("吗", "吗?", "吗？")) and any(token in value for token in ("水泥厂", "矿山", "矿上")):
        return {
            "type": "SCENARIO_CONFIRMATION", "asked_turn": turn,
            "topic": "SCENARIO_CONFIRMATION", "parent_topic": topic,
            "parent_intent": intent or "PROBLEM_DIAGNOSIS",
            "scenario_type": "CEMENT_MANUFACTURING" if "水泥" in value else "MINING_OPERATION",
            "expected_slot": "scenario_type", "expected_slots": ["scenario_type"],
            "options": [
                {"number": 1, "label": "是", "value": "CONFIRMED"},
                {"number": 2, "label": "不是", "value": "REJECTED"},
            ],
            "question": value[:240],
        }

    offered_scenario_options: list[dict[str, object]] = []
    offered_scenario_type = ""
    for candidate_type in ("MINING_OPERATION", "CEMENT_MANUFACTURING"):
        candidates = scenario_options(candidate_type)
        mentioned = [
            row for row in candidates
            if any(str(term) in compact_question for term in [row.get("label"), *(row.get("aliases") or [])] if term)
        ]
        if len(mentioned) >= 2:
            offered_scenario_options = mentioned
            offered_scenario_type = candidate_type
            break
    if offered_scenario_options:
        expected_slot = "operating_area" if offered_scenario_type == "MINING_OPERATION" else "process_stage"
        return {
            "type": "SCENARIO_SELECTION", "asked_turn": turn,
            "topic": offered_scenario_type, "parent_topic": topic,
            "parent_intent": intent or "PROBLEM_DIAGNOSIS",
            "scenario_type": offered_scenario_type, "expected_slot": expected_slot,
            "expected_slots": [expected_slot], "options": offered_scenario_options,
            "question": value[:240],
        }
    if "运输调度" in value and any(token in value for token in ("车辆等待", "装卸排队", "派车顺序")):
        options = [
            {"number": 1, "label": "车辆等待", "value": "VEHICLE_WAIT", "aliases": ["等车", "车辆等候"]},
            {"number": 2, "label": "装卸排队", "value": "LOADING_QUEUE", "aliases": ["排队", "装卸等待"]},
            {"number": 3, "label": "派车顺序", "value": "DISPATCH_ORDER", "aliases": ["派车", "车辆安排"]},
        ]
        return {
            "type": "OPTION_SELECTION", "asked_turn": turn,
            "topic": "MINING_TRANSPORT_SOLUTION", "parent_topic": "MINING_TRANSPORT_SOLUTION",
            "parent_intent": intent or "PROBLEM_DIAGNOSIS", "scenario_type": "MINING_OPERATION",
            "expected_slot": "transport_issue", "expected_slots": ["transport_issue"],
            "options": options, "question": value[:240],
        }
    if sum(token in value for token in ("原料配比", "磨机运行", "质量指标")) >= 2:
        options = [
            {"number": 1, "label": "原料配比", "value": "RAW_MATERIAL_MIX", "aliases": ["配比", "原料比例"]},
            {"number": 2, "label": "磨机运行", "value": "MILL_OPERATION", "aliases": ["磨机", "磨机运行"]},
            {"number": 3, "label": "质量指标", "value": "QUALITY_METRICS", "aliases": ["质量", "指标"]},
            {"number": 4, "label": "其他问题", "value": "OTHER_RAW_MEAL_ISSUE", "aliases": ["其他", "别的问题"]},
        ]
        return {
            "type": "OPTION_SELECTION", "asked_turn": turn,
            "topic": "CEMENT_PRODUCTION", "parent_topic": "CEMENT_PRODUCTION",
            "parent_intent": intent or "PROBLEM_DIAGNOSIS", "scenario_type": "CEMENT_MANUFACTURING",
            "expected_slot": "process_issue", "expected_slots": ["process_issue"],
            "options": options, "question": value[:240],
        }
    if any(token in value for token in ("最近一次异常", "发生时间", "具体遇到什么情况")):
        return {
            "type": "PROBLEM_DETAILS", "asked_turn": turn,
            "topic": topic, "parent_topic": topic,
            "parent_intent": intent or "PROBLEM_DIAGNOSIS",
            "scenario_type": str(resolution.get("scenario_type") or "UNKNOWN_SCENARIO"),
            "expected_slot": "diagnostic_details",
            "expected_slots": ["equipment", "occurrence_time", "production_impact"],
            "options": [], "question": value[:240],
        }
    if any(token in value for token in ("客户", "对方")) and any(
        token in value for token in ("类型", "角色", "哪类", "哪一类", "属于", "谁")
    ):
        return {
            "type": "CUSTOMER_CLASSIFICATION", "asked_turn": turn,
            "topic": "CUSTOMER_SEGMENTATION", "parent_intent": "SALES_STRATEGY",
            "expected_slots": ["customer_role", "customer_type"],
            "question": value[:180],
        }
    if any(token in value for token in ("关心", "关注", "在意", "顾虑", "担心", "看重")):
        return {
            "type": "CUSTOMER_CONCERN", "asked_turn": turn,
            "topic": topic, "parent_intent": intent,
            "expected_slots": ["interest_topics", "pain_point"],
            "question": value[:180],
        }
    if any(token in value for token in ("稳定在线", "稳定上传", "在线车辆", "位置上传")):
        return {
            "type": "POSITIONING_COVERAGE", "asked_turn": turn,
            "topic": topic, "parent_intent": intent,
            "expected_slots": ["stable_positioning_vehicles"],
            "question": value[:180],
        }
    if "预算" in value or "投入上限" in value:
        return {
            "type": "BUDGET", "asked_turn": turn, "topic": topic,
            "parent_intent": intent, "expected_slots": ["budget_cap_cny"],
            "question": value[:180],
        }
    if any(token in value for token in ("哪些数据", "什么数据", "数据有", "数据能拿")):
        return {
            "type": "DATA_AVAILABILITY", "asked_turn": turn,
            "topic": topic, "parent_intent": intent,
            "expected_slots": ["available_data"],
            "question": value[:180],
        }
    if any(token in value for token in ("用途", "用在哪", "主要施工", "施工用途")):
        return {"type": "PURCHASE_SLOT_FILL", "asked_turn": turn, "topic": "CUSTOMER_PURCHASE",
                "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "expected_slots": ["project_type"], "question": value[:180]}
    if any(token in value for token in ("所在区域", "哪个地区", "哪个城市", "送货地点", "施工地点")):
        return {"type": "PURCHASE_SLOT_FILL", "asked_turn": turn, "topic": "CUSTOMER_PURCHASE",
                "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "expected_slots": ["region"], "question": value[:180]}
    if any(token in value for token in ("用量", "多少包", "采购数量", "预计数量")):
        return {"type": "PURCHASE_SLOT_FILL", "asked_turn": turn, "topic": "CUSTOMER_PURCHASE",
                "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "expected_slots": ["estimated_purchase_quantity"], "question": value[:180]}
    return None


def _option_selection_descriptor(text: str, resolution: dict[str, Any], turn: int) -> dict[str, Any] | None:
    """Capture numbered assistant choices as a pending customer-need slot."""
    value = str(text or "")
    parts = re.split(r"(?<!\d)([1-9])[.、．)]\s*", value)
    options = []
    for index in range(1, len(parts) - 1, 2):
        number, raw_label = parts[index], parts[index + 1]
        label = re.sub(r"\s+", " ", raw_label).strip(" ：:，,；;?？")
        if not label:
            continue
        compact = re.sub(r"\s+", "", label)
        option_value = (
            "PROCUREMENT" if any(token in compact for token in ("采购", "采购流程", "采购对接")) else
            "PRODUCT_SELECTION" if any(token in compact for token in ("选型", "产品选择", "产品")) else
            "QUANTITY_CALCULATION" if any(token in compact for token in ("用量", "核算", "用量核算")) else
            "OPTION_" + number
        )
        options.append({"number": int(number), "label": label, "value": option_value})
    if len(options) < 2:
        return None
    parent = str(resolution.get("parent_intent") or resolution.get("intent") or "")
    if any(item["value"] in {"PROCUREMENT", "PRODUCT_SELECTION", "QUANTITY_CALCULATION"} for item in options):
        parent = "CUSTOMER_PURCHASE_CONSULTATION"
        topic = "CUSTOMER_PURCHASE"
    else:
        topic = str(resolution.get("current_turn_topic") or "UNKNOWN")
    return {
        "type": "OPTION_SELECTION", "asked_turn": turn, "topic": topic,
        "parent_intent": parent, "expected_slot": "customer_need",
        "expected_slots": ["customer_need"], "options": options,
        "question": value[-180:],
    }


def _pending_slot_answer(
    message: str, pending: dict[str, Any] | None, dialog_act: str,
) -> dict[str, Any] | None:
    """Resolve answer-like short turns against the question the assistant just asked."""
    if not pending:
        return None
    text = str(message or "").strip()
    compact = re.sub(r"[\s，。！？、,.!?；;：:]+", "", text).lower()
    pending_type = str(pending.get("type") or "")
    numbered_choice = pending_type == "OPTION_SELECTION" and bool(re.fullmatch(r"(?:第)?[1-9一二三四五六七八九](?:个|项|条)?", compact))
    if dialog_act not in {"INFORM", "CORRECTION", "ELLIPTICAL_FOLLOWUP"} and not numbered_choice:
        return None
    if pending_type not in {"SCENARIO_SELECTION", "SCENARIO_CONFIRMATION"} and any(
        token in compact for token in (
            "回到矿山", "回矿山", "矿山方案", "矿山调度", "矿车", "运输调度",
            "水泥厂", "水泥生产", "回转窑", "水泥磨", "烧成", "生料制备",
        )
    ):
        return None
    if pending_type in {"OPTION_SELECTION", "SCENARIO_SELECTION"}:
        if pending_type == "SCENARIO_SELECTION":
            selected = match_scenario_option(text, list(pending.get("options") or []))
            if selected:
                expected_slot = str(pending.get("expected_slot") or "scenario_type")
                value = str(selected.get("value") or "")
                return {
                    "type": "SCENARIO_SELECTION", "question_id": pending.get("question_id"),
                    "parent_intent": str(pending.get("parent_intent") or "PROBLEM_DIAGNOSIS"),
                    "parent_topic": str(pending.get("parent_topic") or pending.get("topic") or "UNKNOWN"),
                    "topic": str(pending.get("topic") or "UNKNOWN"),
                    "scenario_type": str(pending.get("scenario_type") or "UNKNOWN_SCENARIO"),
                    "selected_option": value, "selected_label": str(selected.get("label") or ""),
                    "slots": {expected_slot: {"value": value}},
                }

        else:
            if any(token in compact for token in ("回到矿山", "回矿山", "矿山方案", "矿山调度", "矿车", "运输调度")):
                return None
            options = list(pending.get("options") or [])
            digit_words = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
            number_match = re.fullmatch(r"(?:第)?([1-9一二三四五六七八九])(?:个|项|条)?", compact)
            number = int(number_match.group(1)) if number_match and number_match.group(1).isdigit() else (
                digit_words.get(number_match.group(1)) if number_match else None
            )
            selected = next((item for item in options if int(item.get("number") or 0) == number), None) if number else None
            if not selected:
                for option in options:
                    label = re.sub(r"\s+", "", str(option.get("label") or ""))
                    option_value = str(option.get("value") or "")
                    aliases = [re.sub(r"\s+", "", str(alias)) for alias in option.get("aliases") or []]
                    if label and (compact == label or any(alias and alias in compact for alias in aliases)):
                        selected = option
                        break
                    aliases = {
                        "PROCUREMENT": ("采购", "采购流程", "采购对接", "买水泥"),
                        "PRODUCT_SELECTION": ("选型", "产品选择", "产品那个"),
                        "QUANTITY_CALCULATION": ("用量", "核算", "用量核算"),
                    }.get(option_value, ())
                    if label and (compact == label or any(alias in compact for alias in aliases)):
                        selected = option
                        break
            if selected:
                value = str(selected.get("value") or "")
                return {
                    "type": "OPTION_SELECTION", "question_id": pending.get("question_id"),
                    "parent_intent": str(pending.get("parent_intent") or ""),
                    "parent_topic": str(pending.get("parent_topic") or pending.get("topic") or "UNKNOWN"),
                    "topic": str(pending.get("topic") or "UNKNOWN"),
                    "selected_option": value, "selected_label": str(selected.get("label") or ""),
                    "slots": {str(pending.get("expected_slot") or "customer_need"): {"value": value, "original_quote": text}},
                }

    if pending_type == "PROBLEM_DETAILS":
        return {
            "type": "PROBLEM_DETAILS", "question_id": pending.get("question_id"),
            "parent_intent": str(pending.get("parent_intent") or "PROBLEM_DIAGNOSIS"),
            "parent_topic": str(pending.get("parent_topic") or pending.get("topic") or "UNKNOWN"),
            "topic": str(pending.get("topic") or "UNKNOWN"),
            "scenario_type": str(pending.get("scenario_type") or "UNKNOWN_SCENARIO"),
            "slots": {"diagnostic_details": {"value": text, "original_quote": text}},
        }

    if pending_type == "SCENARIO_CONFIRMATION" and dialog_act != "CORRECTION":
        positive = any(marker in compact for marker in ("对", "是", "没错", "就是", "正确"))
        negative = any(marker in compact for marker in ("不是", "不对", "没有", "否"))
        if positive or negative:
            selected = "CONFIRMED" if positive and not negative else "REJECTED"
            return {
                "type": "SCENARIO_CONFIRMATION", "question_id": pending.get("question_id"),
                "parent_intent": str(pending.get("parent_intent") or "PROBLEM_DIAGNOSIS"),
                "parent_topic": str(pending.get("parent_topic") or "UNKNOWN"),
                "topic": str(pending.get("topic") or "SCENARIO_CONFIRMATION"),
                "scenario_type": str(pending.get("scenario_type") or "UNKNOWN_SCENARIO"),
                "selected_option": selected, "selected_label": "是" if selected == "CONFIRMED" else "不是",
                "slots": {"scenario_type": {"value": selected}},
            }
    if pending_type == "CUSTOMER_CLASSIFICATION":
        role = _extract_customer_role(text)
        if role:
            return {
                "type": "CUSTOMER_CLASSIFICATION", "parent_intent": "SALES_STRATEGY",
                "topic": "CUSTOMER_SEGMENTATION", "slots": role,
            }
        # A customer may answer the classification prompt with the decision
        # maker's concern instead of their title. Keep that fact in the same
        # sales conversation rather than letting the older industrial project
        # router reinterpret it as a production issue.
        interest = _extract_customer_interest(text)
        if interest:
            return {
                "type": "CUSTOMER_CONCERN", "parent_intent": "SALES_STRATEGY",
                "topic": "CUSTOMER_SEGMENTATION", "slots": interest,
            }
    if pending_type == "CUSTOMER_CONCERN":
        interest = _extract_customer_interest(text)
        if interest:
            return {
                "type": "CUSTOMER_CONCERN",
                "parent_intent": str(pending.get("parent_intent") or "SALES_STRATEGY"),
                "topic": str(pending.get("topic") or "SALES_STRATEGY"),
                "slots": interest,
            }
    if pending_type == "PURCHASE_SLOT_FILL" and len(compact) <= 48:
        expected_slot = str(pending.get("expected_slot") or "")
        if expected_slot == "ready_mixed_concrete_for_main_structure":
            short = compact.strip("。！？?!，, ")
            uncertain = short in {"还没确定", "没确定", "不确定", "尚未确定", "待定", "差不多"}
            negative = short in {"不是", "不", "否", "不对"} or any(token in compact for token in ("不采用", "不用", "不使用", "不选", "现场搅拌", "现场拌制", "不是商混"))
            positive = short in {"是", "对", "对的", "是的", "嗯", "用"} or any(token in compact for token in ("采用", "使用", "用商混", "用商品混凝土", "是商混", "是的"))
            if uncertain:
                return {"type": "PURCHASE_SLOT_FILL", "question_id": pending.get("question_id"),
                        "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "topic": "CUSTOMER_PURCHASE",
                        "slots": {expected_slot: {"value": None, "answer_status": "UNKNOWN", "source": "CUSTOMER_ASSERTED"}}}
            if negative or positive:
                return {
                    "type": "PURCHASE_SLOT_FILL", "question_id": pending.get("question_id"),
                    "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "parent_topic": "CUSTOMER_PURCHASE",
                    "topic": "CUSTOMER_PURCHASE",
                    "slots": {expected_slot: {"value": not negative, "source": "CUSTOMER_ASSERTED", "original_quote": text}},
                }
        # Purchase qualification can emit either the canonical project_city
        # slot or the older region alias. The displayed question is decisive:
        # this resolver is reached only for the currently open pending slot.
        if expected_slot in {"project_city", "region"}:
            city_aliases = ("呼和浩特", "哈尔滨", "石家庄", "银川", "长春", "沈阳", "兰州", "西安", "郑州", "济南", "太原", "深圳", "北京", "天津")
            city = next((name for name in city_aliases if name in text), None)
            if city:
                return {
                    "type": "PURCHASE_SLOT_FILL", "question_id": pending.get("question_id"),
                    "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION", "parent_topic": "CUSTOMER_PURCHASE",
                    "topic": "CUSTOMER_PURCHASE",
                    "slots": {"project_city": {"value": city, "source": "CUSTOMER_ASSERTED", "location_role": "PROJECT_LOCATION", "original_quote": text}},
                }
        if (re.search(r"\d+(?:\.\d+)?\s*(?:包|袋|吨|噸|平米|平方米|㎡|平)", compact)
                or any(token in compact for token in ("北京", "天津", "河北", "山西", "内蒙古", "华北", "海螺", "主体结构", "砌筑", "抹灰", "地坪", "装修", "厂房", "自建房", "住宅"))):
            return {"type": "PURCHASE_SLOT_FILL", "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION",
                    "topic": "CUSTOMER_PURCHASE", "slots": {}}
    explicit_fleet_total = any(
        token in compact for token in ("车队总数", "车辆总数", "总车数", "一共", "共计", "总计")
    )
    if (
        pending_type == "POSITIONING_COVERAGE" and not explicit_fleet_total
        and re.search(r"\d+(?:\.\d+)?\s*(?:辆|台)", compact)
    ):
        return {"type": pending_type, "parent_intent": pending.get("parent_intent"), "topic": pending.get("topic"), "slots": {}}
    if pending_type == "BUDGET" and re.search(r"(?:\d+(?:\.\d+)?|[一二三四五六七八九十百两]+)\s*(?:万元|万|元)", compact):
        return {"type": pending_type, "parent_intent": pending.get("parent_intent"), "topic": pending.get("topic"), "slots": {}}
    if pending_type == "DATA_AVAILABILITY" and any(
        token in compact for token in ("温度", "电流", "振动", "台账", "历史数据", "在线数据", "没有数据")
    ):
        return {"type": pending_type, "parent_intent": pending.get("parent_intent"), "topic": pending.get("topic"), "slots": {}}
    # Corrections to ordinary project data belong to the fact-update path;
    # slot-specific customer corrections above resolve against their contract.
    if dialog_act == "CORRECTION":
        return None
    return None


def _extract_customer_role(text: str) -> dict[str, Any] | None:
    value = str(text or "").strip()
    compact = re.sub(r"\s+", "", value)
    original_compact = compact
    for marker in ("改成", "改为", "准确说是", "应该是", "不对，是", "是"):
        if marker in compact and (marker != "是" or compact.count("是") > 1):
            compact = compact.rsplit(marker, 1)[-1]
            break
    roles = []
    patterns = (
        ("EXECUTIVE_DECISION_MAKER", r"老板|业主|决策人|拍板|经营负责人"),
        ("PROCUREMENT_LEAD", r"采购(?:经理|负责人|主管)?|采购"),
        ("PROJECT_OR_CONSTRUCTION_LEAD", r"施工单位(?:负责人)?|施工方|项目经理|工程负责人|项目负责人"),
        ("TECHNICAL_LEAD", r"技术负责人|总工|技术经理"),
        ("SITE_OPERATIONS_LEAD", r"现场生产负责人|生产负责人|车间主任|调度负责人"),
        ("DISTRIBUTOR", r"经销商|经销渠道|代理商"),
    )
    for role, pattern in patterns:
        if re.search(pattern, compact):
            roles.append(role)
    if not roles:
        return None
    combined = len(roles) > 1
    primary = "JOINT_DECISION_GROUP" if combined else roles[0]
    display = {
        "EXECUTIVE_DECISION_MAKER": "高层决策者",
        "PROCUREMENT_LEAD": "采购负责人",
        "PROJECT_OR_CONSTRUCTION_LEAD": "项目/施工负责人",
        "TECHNICAL_LEAD": "技术负责人",
        "SITE_OPERATIONS_LEAD": "现场生产负责人",
        "DISTRIBUTOR": "经销渠道客户",
        "JOINT_DECISION_GROUP": "联合决策角色",
    }[primary]
    return {
        "customer_role": {
            "value": primary, "display": display, "roles": roles,
            "original_quote": value[:160], "epistemic_status": "CUSTOMER_ASSERTED",
            "verification_status": "NOT_FIELD_VERIFIED",
            "normalized_from": compact[:100], "correction_source": original_compact[:160],
        }
    }


def _extract_customer_interest(text: str) -> dict[str, Any] | None:
    value = str(text or "").strip()
    compact = re.sub(r"\s+", "", value)
    normalized = compact
    for marker in ("改成", "改为", "其实是", "不对，是", "是"):
        if marker in normalized and (marker != "是" or normalized.count("是") > 1):
            normalized = normalized.rsplit(marker, 1)[-1]
            break
    interests = []
    if any(token in normalized for token in ("价格", "成本", "便宜", "压价")):
        interests.append("PRICE")
    if any(token in normalized for token in ("供货稳定", "供应稳定", "供货不稳定", "供应不稳定", "断供", "供货", "交付稳定")):
        interests.append("SUPPLY_RELIABILITY")
    if any(token in normalized for token in ("质量", "性能", "稳定性")):
        interests.append("QUALITY")
    if not interests:
        return None
    return {
        "interest_topics": {
            "value": interests, "original_quote": value[:160],
            "epistemic_status": "CUSTOMER_ASSERTED",
            "verification_status": "NOT_FIELD_VERIFIED",
        }
    }


def _is_contextual_followup(compact: str, context: dict[str, Any]) -> bool:
    """Recognize short referential follow-ups without swallowing explicit topics."""
    has_prior_context = bool(
        context.get("last_assistant_topic")
        or context.get("temporary_topic")
        or context.get("topic_stack")
        or context.get("last_assistant_answer")
    )
    if not has_prior_context or len(compact) > 34:
        return False
    # Explicitly named domains and systems remain current-turn queries.
    explicit_anchor = (
        "海螺", "水泥", "回转窑", "熟料", "粉磨", "矿山", "矿车", "车辆", "运输",
        "调度", "定位", "dcs", "mes", "5g", "设备", "电机", "风机", "爆破", "配矿",
    )
    if any(token in compact.lower() for token in explicit_anchor):
        return False
    referential_markers = (
        "那怎么办", "怎么办", "那该怎么做", "该怎么处理", "如何处理",
        "这个", "那个", "这一步", "那一步", "那一期", "这期", "刚才", "前面那个",
        "第二步", "第一步", "第三步", "那不做", "不做行不行", "有什么影响", "有什么实际影响", "如果只选一个",
        "先做一期", "一期", "刚才提到", "你刚才说",
        "阶段是什么", "阶段具体是什么", "第一个阶段", "第二个阶段", "第三个阶段",
        "具体点", "说简单点", "通俗一点", "继续说", "接着说", "怎么验收",
        "怎么收", "怎么准备", "需要准备什么", "要准备什么", "怎么安排", "通俗的话", "更通俗",
        "大白话", "说白了", "直接说能确定", "不问我问题",
    )
    if is_general_knowledge_question(compact) and not any(marker in compact for marker in referential_markers):
        return False
    return any(marker in compact for marker in referential_markers)


def _is_summary_request(compact: str) -> bool:
    return bool(
        re.search(r"(?:请|帮我|给我|生成|形成|整理成|写一份|做一份).{0,24}(?:总结|汇总|汇报|摘要|回顾)", compact)
        or ("摘要" in compact and any(token in compact for token in ("生成", "给公司领导", "给领导", "管理层", "根据以上")))
        or ("领导" in compact and any(token in compact for token in ("摘要", "汇报", "汇总")))
        or re.search(r"(?:总结|汇总|回顾).{0,12}(?:目前|当前|本次|项目|方案|信息|需求|要点|一下)", compact)
        or any(marker in compact for marker in ("整理历史", "汇报摘要"))
        or (any(token in compact for token in ("刚才", "前面"))
            and any(token in compact for token in ("我说", "我告诉", "告诉你的", "说过的"))
            and any(token in compact for token in ("情况", "信息", "条件", "内容"))
            and any(token in compact for token in ("有哪些", "是什么", "列一下", "总结")))
        or re.search(r"(?:我|客户).{0,8}(?:刚才|前面).{0,8}(?:告诉|说|提到).{0,8}(?:情况|信息|条件|内容).{0,8}(?:有哪些|是什么|列一下|总结)", compact)
    )


def _enterprise_referent(text: str, context: dict[str, Any]) -> str | None:
    compact = re.sub(r"[\s，。！？、,.!?；;：:]+$", "", text.strip().replace(" ", ""))
    options = set(context.get("last_assistant_offered_options") or [])
    last_topic = context.get("last_assistant_topic") or context.get("temporary_topic")
    if last_topic not in {ENTERPRISE_TOPIC, "ENTERPRISE_BUSINESS", "ENTERPRISE_PUBLIC_PRACTICE", "ENTERPRISE_PRODUCT"}:
        return None
    option_list = list(context.get("last_assistant_offered_options") or [])
    ordinal = {"第一个": 0, "第1个": 0, "第一项": 0, "第二个": 1, "第2个": 1, "第二项": 1,
               "第三个": 2, "第3个": 2, "第三项": 2}.get(compact)
    if ordinal is not None and ordinal < len(option_list):
        return option_list[ordinal]
    aliases = {
        "ENTERPRISE_BUSINESS": {"企业业务", "业务", "企业呢", "业务呢", "主营", "主营业务", "主营业务呢", "企业经营范围", "企业业务呢", "主要业务"},
        "ENTERPRISE_PUBLIC_PRACTICE": {"公开实践", "公开实践呢", "实践", "实践呢", "智能制造实践", "数字化实践"},
        "ENTERPRISE_PRODUCT": {"产品呢", "产品", "具体产品", "产品资料", "具体产品资料", "产品目录", "产品型号"},
    }
    for referent, values in aliases.items():
        if compact in values and (not options or referent in options):
            return referent
    return None


def _is_enterprise_short_followup(text: str, context: dict[str, Any]) -> bool:
    return _enterprise_referent(text, context) is not None


def _has_unresolved_deictic_reference(text: str, context: dict[str, Any]) -> bool:
    """Detect a demonstrative topic that has no active conversational referent."""
    compact = re.sub(r"\s+", "", str(text or ""))
    if not any(marker in compact for marker in ("这个方向", "这类方向", "那个方向", "这个方案", "那类方案", "该方案")):
        return False
    generic_topics = {"", "CASUAL_CHAT", "GENERAL_OPINION", "GENERAL_KNOWLEDGE", "CLARIFICATION", "OUT_OF_SCOPE"}
    topics = (
        str(context.get("last_assistant_topic") or ""),
        str(context.get("temporary_topic") or ""),
        *(str(item or "") for item in context.get("topic_stack") or []),
    )
    pending = context.get("pending_question")
    return not any(topic not in generic_topics for topic in topics) and not bool(pending)


def _is_self_contained_general_goal(text: str) -> bool:
    """A complete non-cement goal is open-domain consulting, not a clarification."""
    compact = re.sub(r"\s+", "", str(text or ""))
    has_goal_owner = any(marker in compact for marker in ("希望", "想", "打算", "需要", "计划"))
    has_action = any(marker in compact for marker in ("提升", "改善", "优化", "降低", "减少", "建设", "分析", "管理", "识别", "预测"))
    has_object = len(compact) >= 9 and not _has_unresolved_deictic_reference(compact, {})
    return has_goal_owner and has_action and has_object


def _topic_for(message: str, intent: str, dialog_act: str, context: dict[str, Any], resolved_referent: str | None = None) -> str:
    text = str(message or "").strip()
    compact = text.replace(" ", "")
    if intent == "GENERAL_KNOWLEDGE_QUERY":
        return "GENERAL_KNOWLEDGE"
    commercial_inquiry = intent in {"COMMERCIAL_CONSULTATION", "CUSTOMER_PURCHASE_CONSULTATION"}
    if (
        is_general_knowledge_question(text)
        and not commercial_inquiry
        and dialog_act not in {"ELLIPTICAL_FOLLOWUP", "CONTINUE_PREVIOUS_TOPIC"}
    ):
        return "GENERAL_KNOWLEDGE"
    from app.prompts.company_profile import is_general_opinion_request, is_general_small_talk_statement
    if (is_general_opinion_request(text) or is_general_small_talk_statement(text)) and dialog_act not in {"ELLIPTICAL_FOLLOWUP", "CONTINUE_PREVIOUS_TOPIC"}:
        return "GENERAL_OPINION"
    if intent == "GENERAL_GREETING":
        return "CASUAL_CHAT"
    if intent == "CUSTOMER_FACT_UPDATE":
        prior = str(context.get("last_assistant_topic") or context.get("temporary_topic") or "")
        return prior if prior and prior not in {"CLARIFICATION", "OUT_OF_SCOPE"} else "INDUSTRIAL_CONSULTATION"
    if intent == "OUT_OF_SCOPE":
        return "CLARIFICATION"
    if intent == "AMBIGUOUS_SHORT_INPUT":
        return "CLARIFICATION"
    if intent in {"SYSTEM_META_QUERY", "MODEL_INFO_QUERY", "CAPABILITY_QUERY", "ARCHITECTURE_QUERY", "IDENTITY_QUERY"}:
        return intent
    if resolved_referent in {"ENTERPRISE_BUSINESS", "ENTERPRISE_PUBLIC_PRACTICE", "ENTERPRISE_PRODUCT"}:
        return resolved_referent
    if intent == "ENTERPRISE_PRACTICE_QUERY":
        if any(marker in compact for marker in ("特点", "品种", "强度等级", "产品性能", "产品目录")):
            return "ENTERPRISE_PRODUCT"
        if any(marker in compact for marker in ("实践", "案例", "数字化", "智能制造", "生产技术", "生产工艺", "工艺优势", "技术优势")):
            return "ENTERPRISE_PUBLIC_PRACTICE"
        return "ENTERPRISE_PUBLIC_PRACTICE"
    if intent == "ENTERPRISE_INTRODUCTION" or _is_enterprise_short_followup(text, context):
        if any(marker in compact for marker in ("业务", "主营", "经营")):
            return "ENTERPRISE_BUSINESS"
        if any(marker in compact for marker in ("产品", "型号", "品种", "特点", "性能")):
            return "ENTERPRISE_PRODUCT"
        if any(marker in compact for marker in ("实践", "案例", "数字化", "智能制造")):
            return "ENTERPRISE_PUBLIC_PRACTICE"
        return ENTERPRISE_TOPIC
    if any(marker in compact.lower() for marker in ("车辆", "矿山", "矿车", "运输", "调度", "定位终端")):
        return MINING_TOPIC
    domain = classify_domain_intent(text)
    if domain not in {"UNKNOWN", "INDUSTRY_QA", "SOLUTION_PLANNING"}:
        return domain
    if dialog_act in {"ELLIPTICAL_FOLLOWUP", "CONTINUE_PREVIOUS_TOPIC"}:
        stack = context.get("topic_stack") or []
        for topic in reversed(stack):
            if str(topic).startswith("MINING_"):
                return str(topic)
        return str(context.get("last_assistant_topic") or context.get("temporary_topic") or "UNKNOWN")
    return domain or "UNKNOWN"


def _answer_type(message: str, intent: str, dialog_act: str, topic: str) -> str:
    compact = str(message or "").replace(" ", "")
    features = _response_request_features(compact)
    if features.get("asks_transport_data_linkage"):
        return "TRANSPORT_DATA_REQUIREMENTS"
    if features.get("asks_transport_pilot_scope"):
        return "MINING_TRANSPORT_ADVISORY"
    if features.get("asks_production_improvement") or features.get("asks_bounded_digital_start"):
        return "IMPLEMENTATION_ADVICE"
    if any(marker in compact for marker in ("风险", "隐患")) and any(marker in compact for marker in ("验收", "验收条件", "验收指标")):
        return "IMPLEMENTATION_PLAN"
    if any(marker in compact for marker in ("不停产", "不能停产", "不影响生产")) and any(marker in compact for marker in ("实施", "施工", "安装", "改造")):
        return "IMPLEMENTATION_PLAN"
    if intent == "MODEL_INFO_QUERY":
        return "SYSTEM_META"
    if features.get("asks_business_followup"):
        return "IMPLEMENTATION_PLAN"
    if features.get("asks_schedule_adjustment"):
        return "IMPLEMENTATION_PLAN"
    if features.get("asks_scope_adjustment"):
        return "IMPLEMENTATION_PLAN"
    if topic == "ENTERPRISE_BUSINESS":
        return "ENTERPRISE_BUSINESS_OVERVIEW"
    if intent == "ENTERPRISE_INTRODUCTION":
        return "ENTERPRISE_INTRODUCTION"
    if topic == "ENTERPRISE_PRODUCT" or intent == "PRODUCT_INTRODUCTION":
        return "PRODUCT_BOUNDARY"
    if dialog_act == "REQUEST_DATA_REQUIREMENT":
        return "TRANSPORT_DATA_REQUIREMENTS" if topic.startswith("MINING_") else "DATA_REQUIREMENTS"
    if dialog_act == "REQUEST_PLAN":
        return "PHASED_IMPLEMENTATION_PLAN" if _has_phased_plan_semantics(compact) else "IMPLEMENTATION_PLAN"
    if intent in {"PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION"} and _response_request_features(compact).get("asks_implementation_strategy"):
        return "IMPLEMENTATION_PLAN"
    if dialog_act == "REQUEST_CONFIRMATION" and any(marker in compact for marker in ("更换", "换新", "一次性")):
        return "ASSET_REUSE_RETROFIT_REPLACE"
    if dialog_act == "CONTINUE_PREVIOUS_TOPIC":
        return "CONTINUE_PREVIOUS_TOPIC"
    return "DIRECT_ANSWER" if dialog_act in {"QUESTION", "REQUEST_COMPARISON", "REQUEST_CONFIRMATION"} else "ADVISORY"


def _has_phased_plan_semantics(compact_request: str) -> bool:
    """Resolve answer shape from the request itself, independent of business topic."""
    return any(marker in compact_request for marker in (
        "分阶段", "分期", "阶段安排", "一期和后续", "一期及后续", "后续建设",
        "分几期", "第一阶段", "一期怎么", "阶段路线", "阶段方案",
    ))


def _response_request_features(message: str, confirmed_constraints: list[str] | tuple[str, ...] = ()) -> dict[str, bool]:
    """Reduce the current request to safe compositional predicates for Layer 9."""
    compact = str(message or "").replace(" ", "").lower()
    constraints = " ".join(str(item) for item in confirmed_constraints)
    asks_schedule = any(token in compact for token in ("排期", "施工时间", "施工窗口", "时间限制", "换班窗口", "短窗口", "时间窗口")) and any(
        token in compact for token in ("调整", "安排", "怎么", "如何", "怎样", "注意", "缩短", "改为")
    )
    is_summary = any(token in compact for token in ("总结", "汇总", "摘要", "汇报", "给领导"))
    return {
        "asks_budget_scope": any(token in compact for token in ("预算", "投入"))
        and any(token in compact for token in ("阶段", "范围", "安排", "建设", "怎么做", "如何")),
        "asks_non_stop_implementation": any(token in compact for token in ("不能停产", "不停产", "不影响生产", "连续生产", "生产不能中断", "不中断生产", "不能中断"))
        and any(token in compact for token in ("怎样", "怎么", "如何", "减少影响", "避免影响", "实施安排"))
        and any(token in compact for token in ("实施", "施工", "安装", "改造", "影响")),
        "asks_schedule_adjustment": asks_schedule,
        "asks_scope_adjustment": any(token in compact for token in ("一期范围", "范围调整", "范围要不要", "范围是否", "要不要调整一期", "一期要不要调整", "一期范围要不要调整")),
        # These predicates describe request shape, not a fixed prompt. They let
        # a transport data/scope question receive bounded advice before asking
        # for the one site-specific detail needed to finalize a choice.
        "asks_transport_data_linkage": (
            any(token in compact for token in ("运输调度", "运输任务", "矿山车辆", "矿车", "运输线路", "调度一期", "运输一期"))
            and any(token in compact for token in ("数据", "字段", "记录", "任务", "位置", "装卸"))
            and any(token in compact for token in ("哪些", "先", "連", "连", "关联", "对应", "采集", "怎么", "如何", "应该"))
        ),
        "asks_transport_pilot_scope": (
            any(token in compact for token in ("运输线路", "试点线路", "线路", "路线"))
            and any(token in compact for token in ("试点", "一条", "单条", "单线路", "并行验证"))
            and any(token in compact for token in ("范围", "选择", "选哪", "怎么定", "如何定", "怎么确定", "如何确定", "稳妥", "圈定", "条件", "筛选", "候选", "标准"))
        ),
        "asks_business_followup": any(token in compact for token in ("商务沟通", "商务推进", "现场调研", "调研安排", "参加角色", "会后产出"))
        and any(token in compact for token in ("下一步", "怎么", "如何", "安排", "推进")),
        "asks_executive_summary": is_summary and any(token in compact for token in ("领导", "公司领导", "管理层")),
        "asks_media_coverage": any(token in compact for token in ("媒体", "报道", "宣传")),
        "requires_budget": is_summary and any(token in compact for token in ("预算", "投入", "经费")),
        "requires_non_stop": is_summary and any(token in compact for token in ("不能停产", "不停产", "生产连续")),
        "requires_time_target": is_summary and any(token in compact for token in ("半年", "周期", "时间目标", "阶段目标")),
        "requires_pending_data": is_summary and any(token in compact for token in ("待核验数据", "待核验", "待补数据", "需补充数据")),
        "asks_summary": is_summary,
        "context_has_continuity_constraint": any(token in constraints for token in ("不能停产", "不停产", "不能停电", "换班窗口")),
        "asks_risk": any(token in compact for token in (
            "风险", "隐患", "風險", "效果不好", "效果不理想", "达不到目标", "没有达到目标",
            "试点失败", "验证失败", "推进不下去", "出现问题",
        )),
        "asks_similar_case": any(token in compact for token in ("类似案例", "相似案例", "有没有案例", "有无案例", "相关案例")),
        "asks_explanation": any(token in compact for token in (
            "为什么", "原因是什么", "解释一下", "说明原因", "依据是什么", "怎么判断",
        )),
        "asks_industry_explanation": any(token in compact for token in (
            "是什么意思", "是什么含义", "含义是什么", "怎么理解", "原理是什么",
        )) and any(token in compact for token in (
            "水泥", "熟料", "烧成", "回转窑", "生料", "粉磨", "能耗", "煤耗", "电耗",
        )),
        "asks_energy_breakdown": any(token in compact for token in (
            "能耗", "煤耗", "电耗", "热耗", "能源消耗",
        )) and any(token in compact for token in ("水泥", "熟料", "生产", "工艺"))
        and any(token in compact for token in (
            "主要", "哪里", "哪些", "構成", "构成", "占比", "哪个环节", "什么环节",
            "哪个工序", "影响能耗", "核算", "怎么计算", "如何计算", "按工序", "单位产品",
        )),
        "asks_acceptance": any(token in compact for token in ("验收", "验收条件", "验收指标", "验收标准")),
        "asks_future_roadmap": any(token in compact for token in ("后续", "未来", "后面", "长期", "扩展")),
        "asks_phased_plan": _has_phased_plan_semantics(compact),
        "asks_implementation_strategy": any(token in compact for token in (
            "怎么做", "如何做", "怎么管理", "如何管理", "怎么改进", "如何改进",
            "怎么推进", "如何推进", "实施路线", "实施方案", "从哪一步开始", "怎么设计", "如何设计", "怎样设计",
            "怎么规划", "如何规划", "怎样规划",
        )) or (
            any(token in compact for token in ("设计", "规划", "安排", "制定"))
            and any(token in compact for token in ("记录", "巡检", "试点", "采集", "流程", "计划", "清单"))
            and any(token in compact for token in ("怎么", "如何", "怎样", "可以", "建议"))
        ) or (
            any(token in compact for token in ("降低影响", "减少影响", "避免影响", "不中断", "降低切换"))
            and any(token in compact for token in ("试点", "采集", "实施", "施工", "改造"))
        ) or (
            any(token in compact for token in ("回退", "切换验证", "恢复原流程"))
            and any(token in compact for token in ("安排", "怎么", "如何", "怎样", "顺序"))
        ),
        "asks_feasibility": any(token in compact for token in ("可行", "能不能", "是否能", "条件")),
        "asks_alternatives": any(token in compact for token in ("比较", "区别", "还是", "替代")),
        "asks_production_improvement": (
            any(token in compact for token in ("水泥", "熟料", "生产线", "生产工艺"))
            and (
                any(token in compact for token in ("产能", "产量", "高产", "提产", "增产", "生产效率"))
                or ("生产" in compact and any(token in compact for token in ("高效", "效率提升", "效率高")))
            )
            and (
                any(token in compact for token in ("怎么", "如何", "怎样", "办法", "措施", "方案", "才能"))
                or any(token in compact for token in ("生产效率", "高效生产"))
            )
        ),
        "asks_process_observation": (
            any(token in compact for token in ("窑", "熟料", "磨机", "粉磨", "设备", "机组"))
            and any(token in compact for token in ("观察", "监测", "趋势", "参数", "记录", "恢复生产"))
            and any(token in compact for token in ("如何", "怎样", "怎么", "哪些", "设计", "安排"))
        ),
        "asks_equipment_triage": (
            any(token in compact for token in ("报警", "告警", "油温", "振动", "温度"))
            and any(token in compact for token in ("停机", "停下来", "继续运行", "观察", "检查"))
            and any(token in compact for token in ("判断", "如何", "怎样", "怎么", "是否", "还是"))
        ),
        "asks_bounded_diagnostic_start": (
            any(token in compact for token in ("诊断", "排查", "盘点"))
            and any(token in compact for token in ("台账", "数据", "记录", "信息"))
            and any(token in compact for token in ("如何", "怎样", "怎么", "启动", "开始"))
        ),
        "asks_bounded_digital_start": (
            any(token in compact for token in ("数字化改造", "数字化建设", "数字化升级", "智能化改造", "数字化转型"))
            and any(token in compact for token in ("没有dcs", "无dcs", "没有mes", "无mes", "没有系统", "没有数据", "缺少系统", "缺少数据"))
            and any(token in compact for token in ("还能", "是否能", "能不能", "可以吗", "怎么开始", "如何开始", "从哪开始"))
        ),
        "asks_equipment_inspection_log": (
            any(token in compact for token in ("巡检", "点检", "检查"))
            and any(token in compact for token in ("记录", "台账", "清单"))
            and any(token in compact for token in ("怎么", "如何", "怎样", "设计", "制定"))
        ),
        "asks_inventory_control": (
            any(token in compact for token in ("备件", "库存", "补货"))
            and any(token in compact for token in ("分级", "盘点", "补货", "规则", "库存"))
            and any(token in compact for token in ("怎么", "如何", "怎样", "建立", "制定"))
        ),
        "asks_product_transition_constraints": (
            any(token in compact for token in ("强度等级", "产品切换", "水泥品种"))
            and any(token in compact for token in ("计划", "切换", "约束"))
            and any(token in compact for token in ("关注", "哪些", "什么", "需要", "如何", "怎样"))
        ),
        "asks_industry_diagnostic_method": (
            any(token in compact for token in (
                "熟料", "回转窑", "窑系统", "磨机", "粉磨", "包装线", "篦冷机", "风机", "皮带", "输送机",
                "配料秤", "余热发电", "水泥厂", "产量", "备件库存", "设备故障", "窑头", "窑尾",
                "交接班", "强度等级", "产品切换", "等待时间", "班次数据", "产量损失",
            ))
            and any(token in compact for token in (
                "偏高", "波动", "下降", "变化", "影响", "异常", "故障", "堵", "对照", "比较", "因素", "原因",
                "排查", "判断", "区分", "评估", "上升", "升高", "漂移",
            ))
            and any(token in compact for token in (
                "怎么", "如何", "怎样", "为什么", "原因是什么", "有什么影响", "怎么排查", "如何排查",
                "怎么判断", "如何判断", "怎么分析", "如何分析", "关注哪些", "看哪些",
            ))
        ),
        "asks_vehicle_dispatch_diagnostic": (
            (any(token in compact for token in ("矿山", "矿上", "矿车", "车辆", "车队", "运输调度"))
             or ("矿上" in compact and "车" in compact))
            and any(token in compact for token in ("乱跑", "跑错", "偏离", "定位异常", "路线异常"))
            and any(token in compact for token in ("怎么办", "如何", "怎么", "处理", "判断"))
        ),
        "asks_operating_trend_review": (
            any(token in compact for token in ("窑", "熟料", "磨机", "粉磨"))
            and any(token in compact for token in ("趋势", "波动", "异常"))
            and any(token in compact for token in ("识别", "判断", "哪些", "怎么", "如何", "怎样"))
        ),
        "asks_continue_previous_topic": False,
    }


def next_question_for_turn(resolution: dict[str, Any], fallback_question: str | None, session: Any | None = None) -> str | None:
    """Use one question tied to the current answer; never fall through to fault prompts for dispatch."""
    features = resolution.get("request_features") or {}
    if features.get("asks_industry_priority"):
        candidate = "您更关注提高产量、稳定质量，还是降低能耗？"
    elif features.get("asks_transport_data_linkage"):
        candidate = "现有记录里，车辆标识、位置时间戳和运输任务编号能否对应到同一趟任务？"
    elif features.get("asks_transport_pilot_scope"):
        candidate = "现有线路中，哪条更容易取得连续定位以及装卸、任务记录样例？"
    elif features.get("asks_knowledge_qa"):
        candidate = None
    elif features.get("asks_schedule_adjustment"):
        candidate = "每次可用的换班窗口大约多长，哪些作业必须在窗口内完成？"
    elif features.get("asks_business_followup"):
        candidate = "矿山调度、生产、安全、设备和信息化接口负责人中，哪些角色可以参加现场调研？"
    elif features.get("asks_scope_adjustment"):
        candidate = "目前车辆总数、稳定上传位置的车辆数和终端型号，是否已有一份盘点清单？"
    else:
        candidate = None
    answer_type = str(resolution.get("requested_answer_type") or "")
    if features.get("asks_production_improvement"):
        candidate = "您目前更关注提高产量、降低煤耗，还是减少设备停机？"
    elif features.get("asks_bounded_digital_start"):
        candidate = "您希望先从设备运行、能耗、质量，还是生产数据可视化中的哪个环节开始？"
    elif features.get("asks_energy_breakdown"):
        candidate = "您想先对照烧成工序的煤耗，还是生料和水泥粉磨工序的电耗？"
    elif candidate is None and not features.get("asks_knowledge_qa"):
        current_problem = getattr(getattr(session, "requirement", None), "problem", None) if session is not None else None
        current_goal = getattr(getattr(session, "requirement", None), "goal", None) if session is not None else None
        topic = str(resolution.get("current_turn_topic") or "")
        if session is not None and topic.startswith("MINING_") and not current_problem and not current_goal:
            candidate = "矿山现场目前最希望优先解决的具体问题是什么？"
        elif answer_type == "PHASED_IMPLEMENTATION_PLAN":
            candidate = "矿区车辆总数大约是多少？其中稳定上传位置的车辆有多少？"
        elif answer_type == "TRANSPORT_DATA_REQUIREMENTS":
            candidate = "目前车辆位置、运输任务和装卸状态分别通过什么方式记录，能否按车辆和班次对应起来？"
        elif answer_type == "ASSET_REUSE_RETROFIT_REPLACE":
            candidate = "现有稳定定位的车辆数量和对应终端型号，是否已经有盘点记录？"
        else:
            if (
                topic.startswith("MINING_")
                and session is not None
                and getattr(getattr(session, "requirement", None), "problem", None) == "运输调度问题"
                and fallback_question
                and any(marker in fallback_question for marker in ("哪台设备", "最近一次异常", "停机或异常"))
            ):
                candidate = "矿区车辆总数大约是多少？其中稳定上传位置的车辆有多少？"
            else:
                candidate = fallback_question
    if session is not None and candidate:
        from app.agent.conversation_progress import question_id, should_suppress_question
        key = question_id(candidate)
        prior = (getattr(session, "asked_questions", {}) or {}).get(key) or {}
        if prior.get("blocking_level") == "IMPORTANT" and int(prior.get("asked_count") or 0) == 1:
            rationale = {
                "implementation_window_duration": "为把分批排期落到可执行的现场窗口，",
                "implementation_window_type": "??????????????",
                "acceptance_baseline": "为把验收口径落到可复核的指标，",
                "transport_data_mapping": "为判断现有记录能否支撑运输闭环，",
            }.get(key, "为了继续核实这一关键条件，")
            candidate = rationale + candidate
        if should_suppress_question(session, resolution, candidate):
            resolution["deferred_question"] = candidate
            return None
    return candidate


def resolve_turn(session: Any, message: str) -> dict[str, Any]:
    context = dict(getattr(session, "local_dialogue_context", {}) or {})
    stack = list(getattr(session, "topic_stack", []) or [])
    text = str(message or "").strip()
    dialog_act = classify_dialog_act(text, {**context, "topic_stack": stack})
    safety_intent = classify_current_turn_intent(text)
    scene = classify_scenario(text)
    prior_scenario = dict(getattr(session, "scenario_state", None) or context.get("scenario_state") or {})
    if not prior_scenario and getattr(session, "turns", None):
        prior_scenario = classify_scenario(str((session.turns[-1] or {}).get("user") or ""))
    if prior_scenario.get("scenario_type") in {None, "UNKNOWN_SCENARIO"}:
        prior_scenario = {}
    turn_number = int(getattr(session, "turn_sequence", 0) or 0)
    audit_trace: list[dict[str, Any]] = [
        {"stage": "raw_user_message", "received": bool(text), "character_count": len(text), "content_logged": False},
        {"stage": "session_context", "turn": turn_number, "prior_scenario_type": prior_scenario.get("scenario_type"),
         "previous_assistant_turn_available": bool(context.get("last_assistant_answer")),
         "pending_status": str((getattr(session, "pending_question", None) or context.get("pending_question") or {}).get("status") or "NONE")},
        {"stage": "scene_classifier", "scenario_type": scene.get("scenario_type"), "subscenario": scene.get("subscenario"),
         "confidence": scene.get("confidence"), "signals": list(scene.get("signals") or [])},
    ]
    requirement = getattr(session, "requirement", None)
    has_active_mining_project = (
        getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH"
        or getattr(requirement, "problem", None) == "运输调度问题"
        or getattr(requirement, "equipment", None) == "运输设备"
    )
    compact_for_mixed_request = re.sub(r"\s+", "", text)
    mixed_mining_fact_and_plan = (
        has_active_mining_project
        and bool(re.search(r"\d+(?:\.\d+)?(?:辆|台|条|趟|个)", compact_for_mixed_request))
        and any(marker in compact_for_mixed_request for marker in ("据此调整", "按此调整", "调整一期", "据此安排", "请据此"))
        and not any(marker in compact_for_mixed_request for marker in ("检索", "查找资料", "文件", "文档", "知识库", "哪份", "审核资料", "来源"))
    )
    if mixed_mining_fact_and_plan:
        # A single turn can both correct project facts and request an updated
        # plan. Resolve the plan as current intent; the ordinary extraction and
        # memory update below still consume the numeric customer statement.
        dialog_act = "REQUEST_PLAN"
    substantive_topic_switch = False
    if dialog_act == "TOPIC_SWITCH":
        current_clause = _request_after_topic_switch(text)
        if current_clause:
            substantive_topic_switch = True
            text = current_clause
            if any(token in current_clause for token in ("矿山", "矿区", "矿车", "运输调度")) and any(
                str(item).startswith("MINING_") for item in stack
            ):
                dialog_act = "CONTINUE_PREVIOUS_TOPIC"
            else:
                dialog_act = classify_dialog_act(text, {**context, "topic_stack": stack})
    pending_question = dict(
        getattr(session, "pending_question", None)
        or context.get("pending_question") or {}
    )
    if not pending_question and context.get("last_assistant_question"):
        # Reconstruct a typed pending slot for sessions created before the
        # PendingQuestion contract was available, using only the last visible
        # assistant question and the immediately preceding user turn.
        legacy_resolution = {
            "intent": context.get("last_parent_intent") or context.get("last_assistant_intent"),
            "current_turn_topic": context.get("last_assistant_topic"),
            "scenario_type": prior_scenario.get("scenario_type"),
        }
        legacy = _pending_question_descriptor(
            str(context.get("last_assistant_question") or ""), legacy_resolution,
            max(0, turn_number - 1),
        )
        if legacy:
            pending_question = _seal_pending_question(
                session, legacy_resolution, legacy,
                str(context.get("last_assistant_question") or ""), max(0, turn_number - 1),
            )
    if pending_question and str(pending_question.get("status", "OPEN")).upper() != "OPEN":
        pending_question = {}
    if pending_question:
        age = turn_number - int(pending_question.get("asked_turn") or turn_number)
        if age > PENDING_QUESTION_TTL_TURNS:
            _archive_pending_question(session, "expired", turn_number)
            pending_question = {}
            audit_trace.append({"stage": "pending_question", "status": "EXPIRED", "matched": False})
    if dialog_act == "CANCEL_PENDING_QUESTION":
        if pending_question:
            _archive_pending_question(session, "cancelled", turn_number)
        pending_question = {}
    allow_pending_resolution = (
        safety_intent not in {"SECURITY_REQUEST", "UNKNOWN_FACT_REQUEST"}
        and not substantive_topic_switch
        and dialog_act not in {"TOPIC_SWITCH", "CANCEL_PENDING_QUESTION"}
        and (dialog_act != "CORRECTION" or pending_question.get("type") in {"CUSTOMER_CONCERN", "CUSTOMER_CLASSIFICATION", "PURCHASE_SLOT_FILL"})
    )
    pending_answer = _pending_slot_answer(text, pending_question, dialog_act) if allow_pending_resolution else None
    explicit_conch_product_overview = safety_intent == "CONCH_PRODUCT_OVERVIEW"
    if explicit_conch_product_overview:
        pending_answer = None
        if pending_question:
            _archive_pending_question(session, "superseded_by_explicit_enterprise_request", turn_number)
        pending_question = {}
        intent = "CONCH_PRODUCT_OVERVIEW"
        dialog_act = "QUESTION"
        parent_intent = "CUSTOMER_PURCHASE_CONSULTATION" if (
            (getattr(session, "customer_fact_ledger", {}) or {}).get("purchase_intent", {}).get("value")
            or (getattr(session, "customer_fact_ledger", {}) or {}).get("project_type", {}).get("scope") == "CUSTOMER_PURCHASE"
        ) else None
        resolved_referent = None
        audit_trace.append({"stage": "current_request_priority", "intent": "CONCH_PRODUCT_OVERVIEW", "pending_question_superseded": True})
    if pending_answer:
        audit_trace.append({"stage": "follow_up_resolver", "matched": True,
                            "question_id": pending_answer.get("question_id"),
                            "resolution_type": pending_answer.get("type"),
                            "selected_option": pending_answer.get("selected_option"),
                            "expected_slot": pending_question.get("expected_slot")})
    else:
        audit_trace.append({"stage": "follow_up_resolver", "matched": False,
                            "question_id": pending_question.get("question_id") if pending_question else None,
                            "explicit_correction_or_switch": dialog_act in {"CORRECTION", "TOPIC_SWITCH"}})
    if safety_intent in {"SECURITY_REQUEST", "UNKNOWN_FACT_REQUEST"}:
        pending_answer = None
    purchase_context = (
        str(context.get("last_assistant_topic") or "") == "CUSTOMER_PURCHASE"
        or str(getattr(session, "active_business_topic", "") or "") == "CUSTOMER_PURCHASE"
    )
    compact_purchase_answer = re.sub(r"[\s，。！？、,.!?；;：:]+", "", text)
    purchase_slot_answer = purchase_context and len(compact_purchase_answer) <= 32 and bool(
        re.search(r"\d+(?:\.\d+)?\s*(?:包|袋|吨|噸|平米|平方米|㎡|平)", compact_purchase_answer)
        or any(token in compact_purchase_answer for token in (
            "北京", "天津", "深圳", "银川", "兰州", "石家庄", "太原", "呼和浩特", "济南", "郑州", "西安", "沈阳", "长春", "哈尔滨",
            "河北", "山西", "内蒙古", "华北", "海螺", "主体结构", "砌筑", "抹灰", "地坪", "装修", "厂房", "自建房", "住宅",
            "主体混凝土", "商品混凝土", "商混",
            "选型", "用量", "核算", "采购", "买水泥", "产品选择",
        ))
    )
    if not pending_answer and purchase_slot_answer and dialog_act in {"INFORM", "CORRECTION", "ELLIPTICAL_FOLLOWUP"}:
        pending_answer = {"type": "PURCHASE_SLOT_FILL", "parent_intent": "CUSTOMER_PURCHASE_CONSULTATION",
                          "topic": "CUSTOMER_PURCHASE", "slots": {}}
    purchase_request_followup = purchase_context and any(
        token in compact_purchase_answer for token in ("选型", "产品选择", "用量核算", "采购流程", "采购对接")
    )
    if purchase_request_followup:
        pending_answer = None
    relationship_state = dict(getattr(session, "customer_relationship_state", None) or {})
    role_update = _extract_customer_role(text) if dialog_act in {"INFORM", "CORRECTION"} else None
    interest_update = _extract_customer_interest(text) if dialog_act in {"INFORM", "CORRECTION"} else None
    if (
        not pending_answer and interest_update
        and relationship_state.get("customer_role")
        and (
            str(context.get("last_parent_intent") or "") == "SALES_STRATEGY"
            or str(context.get("last_assistant_topic") or "") in {"SALES_STRATEGY", "CUSTOMER_SEGMENTATION"}
        )
    ):
        pending_answer = {
            "type": "CUSTOMER_CONCERN", "parent_intent": "SALES_STRATEGY",
            "topic": "CUSTOMER_SEGMENTATION", "slots": interest_update,
        }
    if (
        not pending_answer and role_update and dialog_act == "CORRECTION"
        and relationship_state.get("customer_role")
    ):
        pending_answer = {
            "type": "CUSTOMER_CLASSIFICATION",
            "parent_intent": str(
                context.get("last_parent_intent")
                or context.get("last_assistant_intent")
                or "SALES_STRATEGY"
            ),
            "topic": "CUSTOMER_SEGMENTATION", "slots": role_update,
        }
    customer_data_answer = _answers_pending_data_question(session, text, dialog_act, context)
    if not customer_data_answer:
        customer_data_answer = _answers_current_production_data_statement(session, text, dialog_act, context)
    if (
        not customer_data_answer
        and (scene.get("scenario_type") == "MINING_OPERATION" or "模拟客户数据" in text)
        and re.search(r"\d+\s*辆", text)
        and any(marker in text for marker in ("矿区", "矿山", "车队", "模拟客户数据"))
    ):
        # A stated vehicle count is a customer fact even before the dialogue
        # has asked a mining data question; store it instead of blocking it
        # behind the broad scenario-selection prompt.
        customer_data_answer = True
    if not customer_data_answer:
        compact_identity = re.sub(r"\s+", "", text)
        customer_data_answer = bool(
            any(prefix in compact_identity for prefix in ("我们是", "我是一家", "我们是一家", "本公司是"))
            and any(segment in compact_identity for segment in ("水泥企业", "水泥公司", "水泥生产企业", "经销商", "施工单位"))
        )
    if not customer_data_answer:
        # A scoped numeric correction updates the customer's existing fact
        # ledger even when it is phrased as a short correction rather than an
        # answer to the immediately preceding assistant question.
        compact_current = re.sub(r"\s+", "", text)
        customer_data_answer = bool(
            re.search(r"\d+(?:\.\d+)?\s*辆(?:车)?", compact_current)
            and any(marker in compact_current for marker in ("车队", "车辆", "矿车", "矿山运输"))
            and any(marker in compact_current for marker in ("更正", "修正", "改成", "改为", "刚才说错", "准确说"))
        )
    if not customer_data_answer and has_active_mining_project:
        compact_current = re.sub(r"\s+", "", text)
        customer_data_answer = bool(
            re.search(r"\d+(?:\.\d+)?\s*辆(?:车)?", compact_current)
            and any(marker in compact_current for marker in ("车队", "车辆", "矿车", "车数", "矿山运输"))
            and any(marker in compact_current for marker in ("总数", "数量", "一共", "共", "有", "更正", "修正", "改成", "改为", "刚才说错", "准确说"))
        )
    intent = "CUSTOMER_FACT_UPDATE" if customer_data_answer else classify_current_turn_intent(text)
    explicit_positioning_metric_query = (
        any(marker in text for marker in ("占比", "比例", "百分比", "覆盖率"))
        and any(marker in text for marker in ("定位终端", "已安装终端", "装终端"))
    )
    if explicit_positioning_metric_query:
        # A current calculation request supersedes a pending data slot. It is
        # answered from already recorded customer facts, without asking the
        # customer to repeat those facts or retrieving industrial evidence.
        customer_data_answer = False
        pending_answer = None
        pending_question = None
        intent = "CURRENT_CONTEXT_QUERY"
        dialog_act = "QUESTION"
    active_problem = str(getattr(requirement, "problem", None) or "")
    contextual_referent = bool(
        getattr(session, "active_solution_scope", None)
        or getattr(session, "active_business_topic", None)
        or active_problem not in {"", "当前问题"}
        or not _has_unresolved_deictic_reference(text, context)
    )
    unresolved_deictic = _has_unresolved_deictic_reference(text, {**context, "topic_stack": stack}) and not contextual_referent
    if intent == "OUT_OF_SCOPE" and _is_self_contained_general_goal(text):
        # A complete request outside the cement domain is not missing its topic.
        intent = "GENERAL_KNOWLEDGE_QUERY"
    if purchase_request_followup:
        intent = "CUSTOMER_PURCHASE_CONSULTATION"
        dialog_act = "QUESTION"
    if (
        dialog_act == "ELLIPTICAL_FOLLOWUP"
        and intent in {"OUT_OF_SCOPE", "UNCLASSIFIED"}
        and _is_short_context_confirmation(text, context)
        and context.get("last_assistant_intent")
    ):
        # Resolve a short confirmation/correction such as "是我国" against
        # the last visible assistant sentence instead of dropping it as an
        # unrelated request. The active customer project remains untouched.
        intent = str(context["last_assistant_intent"])
    document_request = classify_enterprise_document_request(text, context)
    if (
        not document_request
        and dialog_act != "ELLIPTICAL_FOLLOWUP"
        and intent in {"OUT_OF_SCOPE", "UNCLASSIFIED"}
    ):
        # The industrial assistant still receives ordinary self-contained
        # questions and personal opinions.  Do not turn a non-industrial
        # question into a business clarification merely because it lacks a
        # cement or mining keyword; preserve the current request as its own
        # general-knowledge turn.
        from app.prompts.company_profile import is_general_opinion_request, is_general_small_talk_statement
        if "像什么" in text and is_general_knowledge_question(text):
            intent = "GENERAL_KNOWLEDGE_QUERY"
        elif is_general_opinion_request(text) or is_general_small_talk_statement(text):
            intent = "GENERAL_OPINION"
        elif is_general_knowledge_question(text):
            intent = "GENERAL_KNOWLEDGE_QUERY"
    if unresolved_deictic and not document_request:
        # Apply this after open-domain heuristics so a vague demonstrative is
        # not mistaken for a complete first-person social statement.
        intent = "OUT_OF_SCOPE"
        dialog_act = "QUESTION"
    # A concrete mining implementation plan belongs to the active customer
    # project. Do not let a remembered enterprise-document entity turn a
    # general planning request into an enterprise knowledge query unless the
    # customer explicitly named that enterprise in this turn.
    explicit_mining_plan = (
        dialog_act == "REQUEST_PLAN"
        and any(marker in text for marker in ("矿山", "矿区", "矿车", "运输调度"))
        and not any(marker in text for marker in ("海螺", "云工"))
    )
    if (
        explicit_mining_plan
        and document_request
        and document_request.get("request_action") == "QUERY_ENTERPRISE_PRACTICE"
    ):
        document_request = None
    if document_request:
        intent = document_request["intent"]
        dialog_act = "QUESTION"
    elif dialog_act in {"INFORM", "CORRECTION"} and intent in {"OUT_OF_SCOPE", "UNCLASSIFIED"}:
        # A current customer statement about a recognizable production issue
        # updates the existing requirement; it is not an industry fact query.
        if any(token in text for token in (
            "产量", "产能", "煤耗", "能耗", "停机", "故障", "质量波动", "强度波动", "人工调度",
        )) and classify_domain_intent(text) not in {"UNKNOWN", "UNCLASSIFIED"}:
            intent = "PROBLEM_DIAGNOSIS"
    if not document_request and "水泥生产" in text and any(term in text for term in ("哪个环节", "最重要", "最关键")):
        intent = "INDUSTRY_QA"
        dialog_act = "QUESTION"
    if mixed_mining_fact_and_plan:
        document_request = None
        intent = "SOLUTION_CONSULTATION"
        dialog_act = "REQUEST_PLAN"
    explicit_domain_topic = classify_domain_intent(text)
    resolved_referent = None
    enterprise_referent = _enterprise_referent(text, context)
    # An explicit enterprise document/practice request is the current turn.
    # Conversation history may help resolve the entity, but must not turn that
    # request into a generic enterprise introduction after the router matched it.
    if enterprise_referent and not document_request and intent not in {"ENTERPRISE_PRACTICE_QUERY", "CUSTOMER_PURCHASE_CONSULTATION"} and dialog_act != "REQUEST_PLAN":
        intent = "ENTERPRISE_INTRODUCTION"
        resolved_referent = enterprise_referent
        dialog_act = "ELLIPTICAL_FOLLOWUP"
    compact = text.replace(" ", "")
    if dialog_act == "REQUEST_CONFIRMATION" and any(marker in compact for marker in ("车辆", "设备", "更换", "换新")):
        intent = "SOLUTION_CONSULTATION"
    if any(marker in compact.lower() for marker in ("dcs", "是否必须接入", "需要接入")) and any(marker in compact for marker in ("矿山", "矿车", "运输调度")):
        intent = "SOLUTION_CONSULTATION"
    if dialog_act == "REQUEST_PLAN" and (
        any(marker in compact for marker in ("矿山", "运输", "车辆"))
        or has_active_mining_project
        or getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH"
    ):
        intent = "SOLUTION_CONSULTATION"
    if dialog_act == "REQUEST_DATA_REQUIREMENT" and any(marker in compact for marker in ("运输", "车辆", "矿山")):
        intent = "SOLUTION_CONSULTATION"
    if (
        dialog_act == "ELLIPTICAL_FOLLOWUP"
        and intent in {"INDUSTRY_QA", "UNCLASSIFIED", "OUT_OF_SCOPE"}
        and explicit_domain_topic in {"UNKNOWN", "INDUSTRY_QA", "SOLUTION_PLANNING"}
    ):
        if any(str(item).startswith("MINING_") for item in stack) or getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH":
            intent = "SOLUTION_CONSULTATION"
    if (
        dialog_act == "ELLIPTICAL_FOLLOWUP"
        and intent in {"INDUSTRY_QA", "UNCLASSIFIED", "OUT_OF_SCOPE", "GENERAL_KNOWLEDGE_QUERY"}
        and (
            getattr(getattr(session, "requirement", None), "problem", None)
            or (
                (pending_question or {}).get("type") == "SCENARIO_SELECTION"
                and (pending_question or {}).get("parent_intent") in {"INDUSTRY_QA", "PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION"}
            )
        )
    ):
        # A short “what should I do?” continues a previously stated customer
        # problem, but only when no explicit current domain/entity took priority.
        intent = "SOLUTION_CONSULTATION"
        topic = str(
            getattr(session, "active_solution_scope", None)
            or context.get("last_assistant_topic")
            or "INDUSTRIAL_CONSULTATION"
        )
    if dialog_act == "CONTINUE_PREVIOUS_TOPIC":
        explicit_named_topic = explicit_domain_topic not in {
            "UNKNOWN", "INDUSTRY_QA", "SOLUTION_PLANNING",
            "IDENTITY_QUERY", "CAPABILITY_QUERY", "MODEL_INFO_QUERY",
            "ARCHITECTURE_QUERY", "SYSTEM_META_QUERY",
        }
        previous_mining_topic = next((str(item) for item in reversed(stack) if str(item).startswith("MINING_")), None)
        named_mining_topic = str(explicit_domain_topic).startswith("MINING_")
        if previous_mining_topic and (not explicit_named_topic or named_mining_topic):
            # Explicitly returning to the remembered mining project resumes its
            # advisory context. It must not be reclassified as a fresh diagnosis
            # merely because the request names the mining domain.
            intent = "SOLUTION_CONSULTATION"
            resolved_referent = explicit_domain_topic if named_mining_topic else previous_mining_topic
        elif not explicit_named_topic and getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH":
            intent = "SOLUTION_CONSULTATION"
            resolved_referent = "MINING_TRANSPORT_SOLUTION"

    scenario_type = str(scene.get("scenario_type") or "UNKNOWN_SCENARIO")
    scenario_subtype = scene.get("subscenario")
    prior_scenario_type = str(prior_scenario.get("scenario_type") or "")
    scenario_parent_intent = str(
        (pending_question or {}).get("parent_intent")
        or context.get("last_parent_intent")
        or context.get("last_assistant_intent")
        or "PROBLEM_DIAGNOSIS"
    )
    scenario_correction = False
    scenario_clarification = False
    scenario_conflict_confirmation = False
    scenario_conflict: dict[str, Any] | None = None

    if (
        scenario_type == "CEMENT_MANUFACTURING" and scenario_subtype
        and dialog_act == "INFORM" and intent in {"OUT_OF_SCOPE", "UNCLASSIFIED"}
    ):
        # A concrete symptom statement within a named cement process is a
        # diagnostic customer fact, even when it has no question marker.
        intent = "PROBLEM_DIAGNOSIS"

    if (
        dialog_act == "CORRECTION"
        and scenario_type in {"MINING_OPERATION", "CEMENT_MANUFACTURING", "TRANSPORT_DISPATCH"}
        and (prior_scenario_type or (pending_question and str(pending_question.get("type", "")).startswith("SCENARIO_")))
        and not document_request
    ):
        scenario_correction = True
        pending_answer = None
        intent = "SCENARIO_CORRECTION"
        parent_intent = scenario_parent_intent
        audit_trace.append({"stage": "scenario_correction", "accepted": True,
                            "scenario_type": scenario_type, "subscenario": scenario_subtype})
    elif (
        pending_question
        and pending_answer
        and pending_answer.get("type") == "SCENARIO_SELECTION"
        and scenario_type == "CEMENT_MANUFACTURING"
        and prior_scenario_type == "MINING_OPERATION"
        and not substantive_topic_switch
        and pending_question.get("type") != "SCENARIO_CONFIRMATION"
    ):
        # The user answered the previous stage list, but that list belongs to
        # the wrong industrial scene. Preserve the answer and ask for a focused
        # confirmation before changing the scenario.
        scenario_conflict_confirmation = True
        scenario_conflict = {
            "prior_scenario_type": prior_scenario_type,
            "candidate_scenario_type": scenario_type,
            "candidate_subscenario": scenario_subtype,
            "answer_matched_pending_question": bool(pending_answer),
        }
        intent = "SCENARIO_CONFLICT_CONFIRMATION"
        dialog_act = "CLARIFY"
        parent_intent = scenario_parent_intent
        audit_trace.append({"stage": "scenario_consistency", "conflict": True, **scenario_conflict})
    elif pending_answer and pending_answer.get("type") == "SCENARIO_CONFIRMATION":
        if pending_answer.get("selected_option") == "CONFIRMED":
            scenario_type = str(pending_question.get("scenario_type") or "CEMENT_MANUFACTURING")
            scenario_subtype = scene.get("subscenario") or (pending_question.get("candidate_subscenario"))
            intent = "FOLLOW_UP_ANSWER"
            parent_intent = scenario_parent_intent
        else:
            pending_answer = None
            intent = "SCENARIO_CLARIFICATION"
            dialog_act = "CLARIFY"
            parent_intent = scenario_parent_intent
            scenario_clarification = True
    elif pending_answer and pending_answer.get("type") == "SCENARIO_SELECTION":
        selected = str(pending_answer.get("selected_option") or "")
        option_scene = str(pending_question.get("scenario_type") or "UNKNOWN_SCENARIO")
        if option_scene == "MINING_OPERATION":
            scenario_type = "MINING_OPERATION"
            scenario_subtype = selected
        elif option_scene == "CEMENT_MANUFACTURING":
            scenario_type = "CEMENT_MANUFACTURING"
            scenario_subtype = selected
        parent_intent = str(pending_answer.get("parent_intent") or scenario_parent_intent)
        intent = "FOLLOW_UP_ANSWER"
    elif (
        scenario_type == "MINING_OPERATION"
        and not scenario_subtype
        and not prior_scenario_type
        and not pending_answer
        and dialog_act in {"INFORM", "QUESTION"}
        and not (
            any(prefix in re.sub(r"\s+", "", text) for prefix in ("我们是", "我是一家", "我们是一家", "本公司是"))
            and any(segment in text for segment in ("水泥企业", "水泥公司", "水泥生产企业", "经销商", "施工单位"))
        )
        and not any(marker in text for marker in ("车辆", "车经常乱跑", "乱跑", "运输", "调度", "定位", "人工调度", "车队"))
        and not customer_data_answer
    ):
        scenario_clarification = True
        intent = "SCENARIO_CLARIFICATION"
        dialog_act = "CLARIFY"
        parent_intent = "PROBLEM_DIAGNOSIS"
        audit_trace.append({"stage": "scenario_consistency", "conflict": False,
                            "clarification_required": True, "scenario_type": scenario_type})
    elif pending_answer and pending_answer.get("type") == "OPTION_SELECTION":
        selected = str(pending_answer.get("selected_option") or "")
        if selected in {"PROCUREMENT", "PRODUCT_SELECTION", "QUANTITY_CALCULATION"}:
            scenario_type = "PROCUREMENT"
            scenario_subtype = selected

    if scenario_clarification:
        intent = "SCENARIO_CLARIFICATION"
        parent_intent = parent_intent or "PROBLEM_DIAGNOSIS"
    if scenario_conflict_confirmation:
        intent = "SCENARIO_CONFLICT_CONFIRMATION"
        parent_intent = parent_intent or scenario_parent_intent
        dialog_act = "CLARIFY"
    if scenario_correction:
        # An explicit correction replaces the active scene; prior project
        # context cannot override the customer's corrected scene.
        resolved_referent = None
        intent = "SCENARIO_CORRECTION"
        dialog_act = "CORRECTION"

    ambiguous_short_input = bool(re.fullmatch(r"(?:[1-9]|第?[一二三四五六七八九](?:个|项|条)?|第[1-9](?:个|项|条)?)", re.sub(r"\s+", "", text)))
    if ambiguous_short_input and not pending_answer and not scenario_clarification and not scenario_conflict_confirmation:
        intent = "AMBIGUOUS_SHORT_INPUT"
        dialog_act = "CLARIFY"

    is_summary = dialog_act == "REQUEST_SUMMARY"
    if pending_answer and not substantive_topic_switch and not scenario_conflict_confirmation and not scenario_correction:
        intent = "SELECTION_RESPONSE" if pending_answer.get("type") == "OPTION_SELECTION" else "FOLLOW_UP_ANSWER"
        if pending_answer.get("type") == "SCENARIO_CONFIRMATION" and pending_answer.get("selected_option") == "CONFIRMED":
            intent = "FOLLOW_UP_ANSWER"
        parent_intent = str(pending_answer.get("parent_intent") or parent_intent or "SALES_STRATEGY")
        if dialog_act not in {"CORRECTION", "INFORM"}:
            dialog_act = "INFORM"
        resolved_referent = None
    elif not scenario_correction and not scenario_conflict_confirmation:
        parent_intent = None
    if is_summary:
        # A summary is a session-level request. Words such as "预算" and
        # "验收" inside its checklist must not redirect the active project.
        intent = "HISTORY_SUMMARY"
        resolved_referent = next((str(item) for item in reversed(stack) if str(item).startswith("MINING_")), None)
    if explicit_conch_product_overview:
        # A specific current enterprise request wins over an older pending
        # purchase slot while preserving CUSTOMER_PURCHASE as its parent.
        intent = "CONCH_PRODUCT_OVERVIEW"
        dialog_act = "QUESTION"
        parent_intent = parent_intent or ("CUSTOMER_PURCHASE_CONSULTATION" if purchase_context else None)
        resolved_referent = None
    topic = (
        str(getattr(session, "active_solution_scope", None) or resolved_referent or "HISTORY_SUMMARY")
        if is_summary else _topic_for(text, intent, dialog_act, {**context, "topic_stack": stack}, resolved_referent)
    )
    if scenario_clarification:
        topic = "MINING_OPERATION"
    elif scenario_conflict_confirmation:
        topic = "SCENARIO_CONFIRMATION"
    elif scenario_correction:
        topic = (
            "MINING_TRANSPORT_SOLUTION"
            if scenario_type == "MINING_OPERATION" and scenario_subtype == "TRANSPORT_DISPATCH"
            else "MINING_OPERATION" if scenario_type == "MINING_OPERATION"
            else "CEMENT_PRODUCTION"
        )
    elif scenario_type == "CEMENT_MANUFACTURING" and intent in {"FOLLOW_UP_ANSWER", "PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION"}:
        topic = "CEMENT_PRODUCTION"
    elif scenario_type == "MINING_OPERATION" and scenario_subtype:
        topic = "MINING_TRANSPORT_SOLUTION" if scenario_subtype == "TRANSPORT_DISPATCH" else "MINING_OPERATION"
    if pending_answer and not substantive_topic_switch and not is_summary:
        topic = str(pending_answer.get("topic") or "CUSTOMER_SEGMENTATION")
    if intent == "CUSTOMER_PURCHASE_CONSULTATION" or (pending_answer or {}).get("parent_intent") == "CUSTOMER_PURCHASE_CONSULTATION":
        topic = "CUSTOMER_PURCHASE"
    if scenario_clarification:
        topic = "MINING_OPERATION"
    elif scenario_conflict_confirmation:
        topic = "SCENARIO_CONFIRMATION"
    elif scenario_correction:
        topic = (
            "MINING_TRANSPORT_SOLUTION"
            if scenario_type == "MINING_OPERATION" and scenario_subtype == "TRANSPORT_DISPATCH"
            else "MINING_OPERATION" if scenario_type == "MINING_OPERATION"
            else "CEMENT_PRODUCTION"
        )
    elif scenario_type == "CEMENT_MANUFACTURING" and intent in {"FOLLOW_UP_ANSWER", "PROBLEM_DIAGNOSIS", "SOLUTION_CONSULTATION"}:
        topic = "CEMENT_PRODUCTION"
    elif scenario_type == "MINING_OPERATION" and scenario_subtype:
        topic = "MINING_TRANSPORT_SOLUTION" if scenario_subtype == "TRANSPORT_DISPATCH" else "MINING_OPERATION"
    if mixed_mining_fact_and_plan:
        topic = "MINING_TRANSPORT_SOLUTION"
    elif dialog_act == "REQUEST_PLAN" and has_active_mining_project and intent in {"SOLUTION_CONSULTATION", "COMMERCIAL_CONSULTATION"}:
        # New budget/timing constraints belong to the active mining plan; the
        # budget noun must not turn a plan request into a budget lookup.
        topic = "MINING_TRANSPORT_SOLUTION"
    if document_request:
        if document_request.get("request_action") == "QUERY_ENTERPRISE_PRACTICE":
            if any(marker in text for marker in ("产品特点", "产品特性", "产品性能", "水泥品种", "强度等级", "标号", "等级")):
                topic = "ENTERPRISE_PRODUCT"
            elif any(marker in text for marker in ("实践", "案例", "数字化", "智能制造", "云工", "生产技术", "生产工艺", "工艺优势", "技术优势")) or (
                "生产" in text and "技术" in text
            ):
                topic = "ENTERPRISE_PUBLIC_PRACTICE"
            else:
                topic = "ENTERPRISE_BUSINESS"
        else:
            topic = "ENTERPRISE_DOCUMENTS"
    elif intent == "GENERAL_GREETING":
        topic = "CASUAL_CHAT"
    elif intent in {"OUT_OF_SCOPE", "AMBIGUOUS_SHORT_INPUT"} and topic not in {"GENERAL_KNOWLEDGE", "GENERAL_OPINION"}:
        topic = "CLARIFICATION"
    if ("海螺" in text or "conch" in text.lower()) and "水泥" in text and any(
        marker in text for marker in ("产品特点", "产品特性", "强度等级", "产品性能", "产品目录", "产品型号", "水泥品种")
    ):
        topic = "ENTERPRISE_PRODUCT"
    if explicit_conch_product_overview:
        topic = "ENTERPRISE_PRODUCT_OVERVIEW"
    answer_type = "HISTORY_SUMMARY" if is_summary else _answer_type(text, intent, dialog_act, topic)
    confirmed_constraint_values = list((getattr(session, "confirmed_constraints", {}) or {}).values())
    requirement = getattr(session, "requirement", None)
    inferred_scope = "MINING_TRANSPORT_DISPATCH" if getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH" or requirement and (
        getattr(requirement, "problem", None) == "运输调度问题"
        or "矿山运输调度" in str(getattr(requirement, "goal", ""))
        or getattr(requirement, "equipment", None) == "运输设备"
    ) else None
    features = _response_request_features(text, confirmed_constraint_values)
    if features.get("asks_energy_breakdown"):
        # Energy accounting/explanation questions need process-level evidence;
        # do not turn them into a generic throughput-improvement consultation.
        features["asks_production_improvement"] = False
    if inferred_scope == "MINING_TRANSPORT_DISPATCH" and features.get("asks_vehicle_dispatch_diagnostic"):
        # A free-form vehicle deviation question is a bounded transport
        # advisory in an active mining project. Route it through the existing
        # advisory plan so the response carries a scoped judgement and
        # evidence-based follow-up instead of falling into a direct-answer
        # ResponseSpec without its required judgement section.
        intent = "SOLUTION_CONSULTATION"
        topic = "MINING_TRANSPORT_SOLUTION"
        answer_type = "MINING_TRANSPORT_ADVISORY"
    if features.get("asks_similar_case") and getattr(requirement, "problem", None):
        intent = "INDUSTRY_QA"
        topic = str(getattr(session, "active_business_topic", None) or inferred_scope or "CEMENT_PRODUCTION")
    # Resolve elliptical transport-planning language against an active mining
    # project only after explicit enterprise, identity and casual intents have
    # already been classified. This keeps history useful without letting it
    # override a clearly different current topic.
    if inferred_scope == "MINING_TRANSPORT_DISPATCH" and intent in {"INDUSTRY_QA", "UNCLASSIFIED", "OUT_OF_SCOPE"}:
        compact_request = re.sub(r"\s+", "", text)
        contextual_data_request = (
            any(token in compact_request for token in ("一期", "任务", "追溯", "字段", "记录", "关联"))
            and any(token in compact_request for token in ("哪些", "怎么", "如何", "先", "可追溯", "關聯", "关联"))
        )
        contextual_pilot_request = (
            any(token in compact_request for token in ("路线", "线路"))
            and any(token in compact_request for token in ("试点", "并行验证", "圈定"))
            and any(token in compact_request for token in ("条件", "范围", "如何", "怎么", "按什么"))
        )
        if features.get("asks_transport_data_linkage") or contextual_data_request:
            features["asks_transport_data_linkage"] = True
            intent = "SOLUTION_CONSULTATION"
            topic = "MINING_TRANSPORT_SOLUTION"
            answer_type = _answer_type(text, intent, dialog_act, topic)
        elif features.get("asks_transport_pilot_scope") or contextual_pilot_request:
            features["asks_transport_pilot_scope"] = True
            intent = "SOLUTION_CONSULTATION"
            topic = "MINING_TRANSPORT_SOLUTION"
            answer_type = _answer_type(text, intent, dialog_act, topic)
    if inferred_scope == "MINING_TRANSPORT_DISPATCH" and features.get("asks_risk") and intent not in {
        "ENTERPRISE_INTRODUCTION", "ENTERPRISE_PRACTICE_QUERY", "LOCAL_DOCUMENT_SEARCH",
        "DOCUMENT_SUMMARY", "DOCUMENT_SOURCE_QUERY", "GENERAL_GREETING", "IDENTITY_QUERY",
        "CAPABILITY_QUERY", "MODEL_INFO_QUERY", "ARCHITECTURE_QUERY", "SYSTEM_META_QUERY",
    }:
        intent = "SOLUTION_CONSULTATION"
        topic = "MINING_TRANSPORT_SOLUTION"
        answer_type = _answer_type(text, intent, dialog_act, topic)
    is_budget_status_followup = any(token in compact for token in ("预算", "投入", "经费")) and any(
        token in compact for token in ("多少", "究竟", "上限", "总额", "还剩", "目前", "是多少", "边界")
    )
    project_local_followup = is_budget_status_followup or any(
        features.get(name) for name in (
            "asks_schedule_adjustment", "asks_scope_adjustment", "asks_budget_scope",
            "asks_non_stop_implementation", "asks_risk", "asks_acceptance", "asks_business_followup",
        )
    ) or (features.get("asks_implementation_strategy") and features.get("context_has_continuity_constraint"))
    if intent == "OUT_OF_SCOPE" and inferred_scope and project_local_followup:
        # Resolve terse project-local risk, acceptance and coordination asks
        # against the active project only after they pass the semantic feature
        # checks; do not make those phrases globally industry-specific.
        intent = "SOLUTION_CONSULTATION"
        topic = "MINING_TRANSPORT_SOLUTION"
        answer_type = _answer_type(text, intent, dialog_act, topic)
    domain_topic = "UNKNOWN" if is_summary else classify_domain_intent(text)
    from app.prompts.company_profile import is_general_opinion_request, is_general_small_talk_statement
    explicit_non_mining_topic = (
        substantive_topic_switch
        or is_general_opinion_request(text)
        or is_general_small_talk_statement(text)
        or topic == "CEMENT_PRODUCTION" and any(marker in compact for marker in ("水泥", "熟料", "生产线", "生产过程", "生产工艺"))
        or topic.startswith("ENTERPRISE_") and intent not in {"LOCAL_DOCUMENT_SEARCH", "DOCUMENT_SUMMARY", "DOCUMENT_SOURCE_QUERY"}
        or intent in {"GENERAL_GREETING", "GENERAL_KNOWLEDGE_QUERY", "GENERAL_OPINION", "OUT_OF_SCOPE", "CUSTOMER_PURCHASE_CONSULTATION"}
        or domain_topic not in {"UNCLASSIFIED", "UNKNOWN", "INDUSTRY_QA", "SOLUTION_PLANNING"}
        and not str(domain_topic).startswith("MINING_")
        and domain_topic not in {
            "IDENTITY_QUERY", "CAPABILITY_QUERY", "MODEL_INFO_QUERY",
            "ARCHITECTURE_QUERY", "SYSTEM_META_QUERY",
        }
    )
    active_solution_scope = (
        "MINING_TRANSPORT_DISPATCH" if scenario_subtype == "TRANSPORT_DISPATCH" or topic == "MINING_TRANSPORT_SOLUTION" else None
    ) if (explicit_non_mining_topic and not project_local_followup) or topic == "MINING_TRANSPORT_SOLUTION" or scenario_subtype == "TRANSPORT_DISPATCH" else (
        getattr(session, "active_solution_scope", None) or inferred_scope
    )
    if scenario_clarification or scenario_conflict_confirmation:
        active_solution_scope = None
    if scenario_correction and scenario_type != "MINING_OPERATION":
        active_solution_scope = None
    if ambiguous_short_input:
        active_solution_scope = None
    request_anchors = _current_request_anchors(text)
    if features.get("asks_schedule_adjustment"):
        # The literal request may say “时间限制” while a sound answer uses
        # the already confirmed “排期/换班窗口” terms. Anchor validation to
        # those semantic obligations instead of brittle raw n-grams.
        request_anchors = list(dict.fromkeys(["排期", "换班窗口", *request_anchors]))
    features["asks_continue_previous_topic"] = dialog_act == "CONTINUE_PREVIOUS_TOPIC"
    features["asks_general_knowledge"] = (
        topic == "GENERAL_KNOWLEDGE"
        and intent not in {"COMMERCIAL_CONSULTATION", "CUSTOMER_PURCHASE_CONSULTATION"}
        and dialog_act not in {"ELLIPTICAL_FOLLOWUP", "CONTINUE_PREVIOUS_TOPIC"}
        and is_general_knowledge_question(text)
    )
    if active_solution_scope == "MINING_TRANSPORT_DISPATCH" and topic not in {ENTERPRISE_TOPIC, "ENTERPRISE_BUSINESS", "ENTERPRISE_PUBLIC_PRACTICE", "ENTERPRISE_PRODUCT"} and any(
        features.get(name) for name in (
            "asks_schedule_adjustment", "asks_scope_adjustment", "asks_budget_scope",
            "asks_non_stop_implementation", "asks_risk", "asks_acceptance", "asks_business_followup",
        )
    ):
        topic = "MINING_TRANSPORT_SOLUTION"
    if features.get("asks_schedule_adjustment"):
        features["asks_implementation_strategy"] = True
    if features.get("asks_schedule_adjustment") and features.get("context_has_continuity_constraint"):
        features["asks_non_stop_implementation"] = True
    # This field crosses the safe-generation boundary. Keep it semantic and
    # content-minimized rather than echoing the customer's raw turn (which may
    # contain identifiers or other personal/business-sensitive text).
    feature_summary = ",".join(sorted(name.upper() for name, enabled in features.items() if enabled))
    normalized_user_request = f"intent={intent}; dialog_act={dialog_act}; answer_type={answer_type}"
    if feature_summary:
        normalized_user_request += "; request_features=" + feature_summary
    prior_topic = context.get("temporary_topic") or context.get("last_assistant_topic")
    explicit_business_switch = bool(document_request) or topic.startswith("ENTERPRISE_")
    is_explicit_mining = topic.startswith("MINING_") and any(marker in compact for marker in ("矿", "车辆", "运输", "调度", "定位"))
    explicit_current_topic = is_explicit_mining or explicit_non_mining_topic
    if topic and topic != "UNKNOWN":
        if topic in stack:
            stack = stack[: stack.index(topic) + 1]
        elif not stack or stack[-1] != topic:
            stack.append(topic)
    return_topic = None
    if explicit_business_switch:
        return_topic = next((str(item) for item in reversed(stack[:-1]) if str(item).startswith("MINING_")), None)
        if return_topic:
            context["return_topic"] = return_topic
            context["temporary_topic"] = ENTERPRISE_TOPIC
        if document_request:
            context["document_search_entity"] = document_request["target_entity"]
            context["document_search_scope"] = document_request["source_scope"]
    elif intent in {"SYSTEM_META_QUERY", "MODEL_INFO_QUERY", "CAPABILITY_QUERY", "ARCHITECTURE_QUERY", "IDENTITY_QUERY"}:
        # Meta questions temporarily take the conversational floor, but should
        # not erase the business topic the customer may resume afterward.
        return_topic = next((str(item) for item in reversed(stack[:-1]) if str(item).startswith("MINING_")), None)
        if return_topic:
            context["return_topic"] = return_topic
    elif topic.startswith("MINING_") and str(context.get("temporary_topic") or "").startswith("ENTERPRISE_"):
        return_topic = topic
        context.pop("return_topic", None)
    if len(stack) > 8:
        stack = stack[-8:]
    historical_scope = getattr(session, "active_solution_scope", None)
    historical_problem = str(getattr(requirement, "problem", None) or "")
    project_exists = bool(historical_scope or historical_problem not in {"", "当前问题"})
    project_summary = (
        "矿山运输调度项目" if historical_scope == "MINING_TRANSPORT_DISPATCH" or historical_problem == "运输调度问题"
        else historical_problem if project_exists else None
    )
    project_used = bool(
        project_exists and historical_scope
        and intent in {"SOLUTION_CONSULTATION", "SOLUTION_COMPARISON", "PROBLEM_DIAGNOSIS", "CUSTOMER_FACT_UPDATE"}
        and topic.startswith("MINING_")
    )
    historical_project_state = {
        "historical_project_exists": project_exists,
        "historical_project_preserved": project_exists,
        "historical_project_used_for_current_turn": project_used,
        "summary": project_summary,
    }
    if mixed_mining_fact_and_plan:
        features["customer_fact_driven_plan"] = True
    return {
        "intent": intent,
        "parent_intent": parent_intent,
        "parent_topic": "CUSTOMER_PURCHASE" if parent_intent == "CUSTOMER_PURCHASE_CONSULTATION" else None,
        "follow_up_resolution": pending_answer,
        "pending_question": pending_question or None,
        "historical_project_state": historical_project_state,
        "scenario_type": scenario_type,
        "scenario_subtype": scenario_subtype,
        "scenario_conflict": scenario_conflict,
        "scenario_clarification_required": scenario_clarification,
        "audit_trace": audit_trace,
        "extracted_relationship_slots": (pending_answer or {}).get("slots") or {},
        "dialog_act": dialog_act,
        "current_request_text": text,
        "normalized_user_request": normalized_user_request[:240],
        "current_turn_topic": topic,
        "local_dialogue_context": context,
        "active_business_topic": getattr(session, "active_business_topic", None),
        "topic_stack": stack,
        "return_topic": return_topic or context.get("return_topic"),
        "resolved_referent": resolved_referent,
        "requested_answer_type": answer_type,
        "request_features": features,
        "explicit_response_requirements": _explicit_response_requirements(text, features),
        "current_request_anchors": request_anchors,
        "active_solution_scope": None if pending_answer and not substantive_topic_switch else active_solution_scope,
        "retained_active_project": active_solution_scope or (
            "MINING_TRANSPORT_DISPATCH" if has_active_mining_project else None
        ),
        "topic_switched": bool(prior_topic and topic and prior_topic != topic),
        "substantive_topic_switch": substantive_topic_switch,
        "previous_topic": str(prior_topic or "") or None,
        "history_used_as_constraint_only": bool(getattr(session, "requirement", None)),
        "current_turn_has_priority": True,
        "customer_data_answer": customer_data_answer,
        "explicit_current_topic": explicit_current_topic or explicit_business_switch,
        **(document_request or {}),
    }


def _answers_pending_data_question(session: Any, message: str, dialog_act: str, context: dict[str, Any]) -> bool:
    """Resolve a short customer answer against the immediately pending data question."""
    if dialog_act not in {"INFORM", "CORRECTION"}:
        return False
    previous_question = str(context.get("last_assistant_question") or "")
    question_is_about_data = (
        getattr(session, "pending_field", None) == "data"
        or any(term in previous_question for term in ("现场数据", "能拿到哪些数据", "温度", "电流", "振动", "人工台账"))
    )
    if not question_is_about_data:
        return False
    compact = re.sub(r"\s+", "", str(message or "")).lower()
    has_data_reference = any(term in compact for term in (
        "温度", "电流", "振动", "台账", "历史数据", "在线数据", "传感器", "dcs", "excel",
        "没有数据", "没有记录", "都没有", "两个都有", "都能拿到",
    ))
    if not has_data_reference:
        return False
    # An explicit question remains a question; only answer-like fragments are
    # attached to the pending field.
    if any(mark in compact for mark in ("吗？", "吗?", "怎么采", "如何采", "是什么意思", "怎么用")):
        return False
    return True


def _answers_current_production_data_statement(session: Any, message: str, dialog_act: str, context: dict[str, Any]) -> bool:
    """Accept sensor availability as a fact while an explicit production issue is active."""
    if dialog_act not in {"INFORM", "CORRECTION"}:
        return False
    compact = re.sub(r"\s+", "", str(message or "")).lower()
    has_sensor = any(term in compact for term in ("温度", "电流", "振动", "人工台账", "纸质台账", "传感器"))
    has_availability = any(term in compact for term in ("有", "没有", "无", "没", "数据", "记录"))
    if not has_sensor or not has_availability:
        return False
    if any(marker in compact for marker in ("怎么采", "如何采", "是什么意思", "怎么用", "吗？", "吗?")):
        return False
    if getattr(session, "active_solution_scope", None) == "MINING_TRANSPORT_DISPATCH":
        return False
    requirement = getattr(session, "requirement", None)
    production_problem = " ".join(str(getattr(requirement, field, "") or "") for field in ("problem", "goal", "process_stage"))
    active_topic = " ".join(str(value or "") for value in (
        getattr(session, "active_business_topic", None),
        context.get("last_assistant_topic"), context.get("temporary_topic"),
    ))
    topic_stack = list(getattr(session, "topic_stack", []) or [])
    has_production_context = any(term in production_problem + " " + active_topic for term in (
        "产能", "生产", "能耗", "煤耗", "水泥", "CEMENT_PRODUCTION", "SOLUTION_PLANNING",
    )) or "CEMENT_PRODUCTION" in topic_stack
    return has_production_context


def classify_enterprise_document_request(message: str, context: dict[str, Any] | None = None) -> dict[str, str] | None:
    """Recognize document operations compositionally inside the existing router."""
    text = re.sub(r"\s+", "", str(message or "")).lower()
    ctx = context or {}
    has_conch = any(token in text for token in ("海螺", "conch", "云工")) or bool(ctx.get("document_search_entity") == "CONCH")
    has_doc = any(token in text for token in ("资料", "材料", "文件", "文档", "知识", "知识库", "pdf", "ppt", "宣传", "来源", "媒体", "报道", "新闻", "官方", "独立媒体", "哪份", "第几份", "演示稿", "云工", "熟料强度", "烧成", "带式输送", "智能问答", "数字化实践"))
    contextual_upload_or_citation = bool(ctx.get("document_search_entity") == "CONCH") and any(
        marker in text for marker in ("上传", "加入资料", "不能引用", "无法引用", "为什么引用", "审核资料")
    )
    if contextual_upload_or_citation:
        # Resolve an omitted “file/material” against the immediately preceding
        # Conch document retrieval. This is a source-status follow-up, not an
        # open-ended general question or a reason to speculate about upload
        # failure.
        has_doc = True
    document_noun = any(token in text for token in ("资料", "材料", "文件", "文档", "知识", "知识库", "pdf", "ppt", "演示稿"))
    has_practice = any(token in text for token in (
        "云工", "集团", "股份", "主体", "数字化", "智能制造", "ai应用", "企业实践",
        "工业互联网", "平台功能", "生产优势", "生产技术", "水泥生产", "生产工艺", "智能化生产实践", "生产实践",
        "煤耗", "能耗", "回转窑", "窑系统", "烧成",
    ))
    ordinal_doc = any(token in text for token in ("第二份", "第一份", "第三份", "第2份", "第1份", "第3份"))
    explicit_doc_referent = any(token in text for token in ("资料", "材料", "文件", "文档")) and any(
        token in text for token in ("刚才", "这份", "那份", "上一份", "第二份", "第一份", "第三份")
    )
    contextual_practice_referent = bool(ctx.get("document_search_entity") == "CONCH") and any(
        marker in text for marker in ("刚才", "刚刚", "那个", "上面")
    ) and any(token in text for token in ("烧成", "云工", "熟料", "输送机", "输送带", "智能问答"))
    if contextual_practice_referent and any(token in text for token in ("解释", "说明", "怎么做", "如何做", "方案")):
        return {
            "intent": "ENTERPRISE_PRACTICE_QUERY",
            "request_action": "QUERY_ENTERPRISE_PRACTICE",
            "target_entity": "CONCH",
            "document_type": "ENTERPRISE_DOCUMENT",
            "source_scope": "LOCAL",
        }
    production_topic = any(token in text for token in (
        "水泥", "熟料", "烧成", "回转窑", "窑系统", "粉磨", "生料", "生产", "强度",
    ))
    asks_production_mechanism = any(token in text for token in (
        "怎么", "如何", "怎样", "为什么", "为何", "优化", "预测", "效率", "高效", "能效", "技术", "工艺", "控制", "原理",
    ))
    explicit_document_operation = any(token in text for token in (
        "检索", "搜索", "查找", "找到", "列一下", "文件", "资料", "材料", "文档", "pdf", "ppt", "本地", "资料库",
    ))
    enterprise_production_knowledge_question = (
        has_conch and production_topic and asks_production_mechanism
        and not explicit_document_operation
    )
    enterprise_capability_question = has_conch and (
        any(token in text for token in ("优势", "技术", "工艺"))
        and any(token in text for token in ("生产", "水泥", "熟料"))
    ) or (has_conch and "水泥" in text and any(token in text for token in ("特点", "好在哪里", "强项")))
    if enterprise_capability_question or enterprise_production_knowledge_question:
        return {
            "intent": "ENTERPRISE_PRACTICE_QUERY",
            "request_action": "QUERY_ENTERPRISE_PRACTICE",
            "target_entity": "CONCH",
            "document_type": "ENTERPRISE_DOCUMENT",
            "source_scope": "AUTHORIZED_ENTERPRISE_SOURCES",
        }
    # Asking what an enterprise has done is a knowledge question even when it
    # mentions public practice, digitalization, or industrial internet. Reserve
    # document-inventory routing for an actual search operation or an explicit
    # request for files/materials.
    explicit_local_document_operation = any(token in text for token in (
        "检索", "搜索", "查找", "找文件", "查资料",
        "本地", "本机", "文件夹", "资料库",
    ))
    enterprise_practice_question = (
        has_conch and has_practice
        and any(token in text for token in (
            "怎么", "如何", "怎样", "做得", "有哪些",
            "有什么", "什么", "项目", "案例",
            "实践", "智能制造", "公开披露",
        ))
        and not explicit_local_document_operation
    )
    if enterprise_practice_question:
        return {
            "intent": "ENTERPRISE_PRACTICE_QUERY",
            "request_action": "QUERY_ENTERPRISE_PRACTICE",
            "target_entity": "CONCH",
            "document_type": "ENTERPRISE_DOCUMENT",
            "source_scope": "AUTHORIZED_ENTERPRISE_SOURCES",
        }
    referential_doc = ordinal_doc or explicit_doc_referent
    referential_source_query = any(token in text for token in ("这条信息", "该信息", "这项信息", "刚才", "上条")) and any(
        token in text for token in ("哪份", "来自", "来源", "出处", "依据")
    )
    explicit_document_action = any(token in text for token in ("检索", "搜索", "查找", "找到", "找", "有没有", "是否有", "列一下", "清单", "核实", "谁提供", "出处", "哪里提到", "说到", "哪份", "哪个", "哪一个", "ppt", "pdf", "引用"))
    if (is_general_knowledge_question(text) and not document_noun and not contextual_upload_or_citation and not referential_doc
            and not referential_source_query and not any(token in text for token in ("海螺", "conch", "云工"))):
        # A standalone public question asking for citations is not an operation
        # on enterprise documents, even after a Conch lookup in this session.
        return None
    if not (has_conch and (has_doc or has_practice) or referential_doc and ctx.get("document_search_entity") or has_doc and explicit_document_action):
        return None
    if referential_source_query or any(token in text for token in ("官方", "来源", "依据", "谁发布", "谁提供", "出处", "机构", "核实", "是不是官方", "媒体报道", "独立媒体", "新华社", "央视", "引用", "审核", "入库", "正式知识问答", "能否使用")):
        intent, action = "DOCUMENT_SOURCE_QUERY", "IDENTIFY_DOCUMENT_SOURCE"
    elif (referential_doc or document_noun) and not any(token in text for token in ("哪份", "哪一份", "哪个文件", "哪一个材料", "哪份资料")) and any(token in text for token in ("介绍", "讲了什么", "内容", "总结", "概括", "解释", "总结一下", "格式", "主要讲", "讨论什么", "讨论哪些", "关注什么问题", "主要问题")) and not any(token in text for token in ("宣传资料", "文件列表", "有哪些材料")):
        intent, action = "DOCUMENT_SUMMARY", "SUMMARIZE_DOCUMENT"
    elif has_conch and any(token in text for token in ("案例", "实践", "应用")) and any(token in text for token in ("数字化", "智能制造", "生产", "矿山", "烧成", "质量")) and not any(token in text for token in ("本地", "本机", "文件夹", "资料库", "资料", "材料", "文档", "文件", "ppt", "pdf", "演示稿", "检索", "搜索", "查找", "找出")):
        intent, action = "ENTERPRISE_PRACTICE_QUERY", "QUERY_ENTERPRISE_PRACTICE"
    elif has_conch and has_practice and any(token in text for token in ("怎么", "如何", "功能", "能力", "平台", "作用", "优化", "预测", "场景", "服务", "方向", "转型")) and not any(token in text for token in ("本地", "本机", "文件夹", "资料库", "资料", "材料", "文档", "文件", "ppt", "pdf", "演示稿", "检索", "搜索", "查找", "找出")):
        intent, action = "ENTERPRISE_PRACTICE_QUERY", "QUERY_ENTERPRISE_PRACTICE"
    elif any(token in text for token in ("检索", "搜索", "查找", "找到", "找", "有没有", "是否有", "列一下", "清单", "有哪些", "哪份", "哪个", "哪一个", "哪个文件", "在哪里", "哪里提到", "说到", "pdf", "ppt", "演示稿", "宣传资料", "本地", "本机", "资料库")) and not any(token in text for token in ("怎么优化", "如何优化", "有什么作用", "涉及哪些应用", "介绍一下烧成", "解释")):
        intent, action = "LOCAL_DOCUMENT_SEARCH", "SEARCH_DOCUMENTS"
    elif any(token in text for token in ("如何", "怎么", "哪些应用", "涉及", "优化", "预测", "作用", "方案", "场景", "服务", "用途", "功能", "能力", "平台", "主要面向", "是不是一个单位", "是不是同一主体", "有什么区别")):
        intent, action = "ENTERPRISE_PRACTICE_QUERY", "QUERY_ENTERPRISE_PRACTICE"
    else:
        return None
    scope = "LOCAL" if any(token in text for token in ("本地", "本机", "当前系统", "文件夹")) or ctx.get("document_search_scope") == "LOCAL" else "AUTHORIZED_ENTERPRISE_SOURCES"
    return {
        "intent": intent,
        "request_action": action,
        "target_entity": "CONCH" if has_conch or ctx.get("document_search_entity") == "CONCH" else "UNKNOWN",
        "document_type": "PROMOTIONAL_MATERIAL" if any(token in text for token in ("宣传", "推介")) else "ENTERPRISE_DOCUMENT",
        "source_scope": scope,
    }


def _explicit_response_requirements(text: str, features: dict[str, bool]) -> list[str]:
    """Extract named content obligations from lists/instructions in the current turn."""
    compact = str(text or "").replace(" ", "")
    output = []
    if features.get("asks_media_coverage") and any(token in compact for token in ("海螺", "企业", "公司")):
        output.append("MEDIA_COVERAGE")
    if not features.get("asks_summary"):
        return output
    for feature, obligation in (
        ("requires_budget", "BUDGET"), ("requires_non_stop", "NON_STOP"),
        ("requires_time_target", "TIME_TARGET"), ("requires_pending_data", "PENDING_DATA"),
    ):
        if features.get(feature):
            output.append(obligation)
    if any(marker in compact for marker in ("一期", "建议一期", "建设范围")):
        output.append("PHASE_ONE")
    if any(marker in compact for marker in ("后续方向", "后续建设", "未来方向")):
        output.append("FUTURE_DIRECTION")
    if any(marker in compact for marker in ("下一步", "决策点")):
        output.append("NEXT_DECISION")
    for markers, obligation in (
        (("施工窗口", "换班窗口", "白天不能停电"), "WORK_WINDOW"),
        (("定位覆盖", "稳定定位", "定位情况"), "POSITIONING_COVERAGE"),
        (("风险", "主要风险"), "RISK"),
        (("验收", "验收维度", "验收条件"), "ACCEPTANCE"),
        (("商务沟通", "现场调研", "商务下一步"), "COMMERCIAL_NEXT_STEP"),
    ):
        if any(marker in compact for marker in markers):
            output.append(obligation)
    return list(dict.fromkeys(output))


def _displayed_question(reply: str, next_question: str | None) -> str:
    """Return a question that is actually present in the final visible reply."""
    visible = str(reply or "").strip()
    proposed = str(next_question or "").strip()
    compact_visible = re.sub(r"\s+", "", visible)
    compact_proposed = re.sub(r"\s+", "", proposed)
    if proposed and compact_proposed and compact_proposed in compact_visible:
        return proposed[:240]
    numbered_options = list(re.finditer(r"(?:^|\s)[1-9][.、)]\s+\S+", visible))
    if len(numbered_options) >= 2:
        return visible[-240:]
    matches = list(re.finditer(r"[^。！？?\n]*[？?]", visible))
    if matches:
        return matches[-1].group(0).strip()[:240]
    # `next_question` is rendered as its own UI field; when the assistant body
    # contains no question, that visible field is the customer-facing prompt.
    return proposed[:240] if proposed else ""


def _archive_pending_question(session: Any, status: str, turn: int) -> None:
    pending = dict(getattr(session, "pending_question", None) or {})
    if not pending:
        return
    if str(pending.get("status", "OPEN")).upper() == "OPEN":
        normalized_status = {
            "answered": "ANSWERED", "cancelled": "CANCELLED", "expired": "EXPIRED",
            "superseded": "SUPERSEDED",
        }.get(str(status).lower(), "SUPERSEDED")
        pending["status"] = normalized_status
        if normalized_status == "SUPERSEDED" and str(status).lower() not in {"superseded", "cancelled", "expired", "answered"}:
            pending["status_reason"] = status
        pending["closed_at_turn"] = turn
        pending["closed_at"] = datetime.now(timezone.utc).isoformat()
        history = list(getattr(session, "pending_question_history", None) or [])
        history.append(pending)
        session.pending_question_history = history[-32:]
    session.pending_question = {}
    context = dict(getattr(session, "local_dialogue_context", None) or {})
    context.pop("pending_question", None)
    session.local_dialogue_context = context


def _seal_pending_question(session: Any, resolution: dict[str, Any], pending: dict[str, Any], displayed: str, turn: int) -> dict[str, Any]:
    row = dict(pending)
    row.setdefault("question_id", uuid.uuid4().hex)
    row["session_id"] = str(getattr(session, "session_id", ""))
    row["parent_intent"] = str(row.get("parent_intent") or resolution.get("parent_intent") or resolution.get("intent") or "UNKNOWN")
    row["parent_topic"] = str(row.get("parent_topic") or row.get("topic") or resolution.get("current_turn_topic") or "UNKNOWN")
    row["scenario_type"] = str(row.get("scenario_type") or resolution.get("scenario_type") or "UNKNOWN_SCENARIO")
    row["expected_slot"] = str(row.get("expected_slot") or ((row.get("expected_slots") or ["unknown"])[0]))
    row["expected_slots"] = list(row.get("expected_slots") or [row["expected_slot"]])
    row["displayed_question"] = displayed[:240]
    # Keep the old key for clients that still render pending.question.
    row["question"] = displayed[:240]
    row["asked_turn"] = turn
    row["created_turn_id"] = str(row.get("created_turn_id") or f"{getattr(session, 'session_id', '')}:{turn}")
    row["assistant_turn_id"] = row["created_turn_id"]
    row["subject"] = row["expected_slot"]
    row.setdefault("accepted_values", list(row.get("accepted_values") or []))
    row["asked_at"] = datetime.now(timezone.utc).isoformat()
    row["status"] = "OPEN"
    return row


def update_local_dialogue_context(
    session: Any, resolution: dict[str, Any], assistant_text: str,
    next_question: str | None = None,
) -> dict[str, Any]:
    context = dict(getattr(session, "local_dialogue_context", {}) or {})
    context.update(dict(resolution.get("local_dialogue_context") or {}))
    topic = str(resolution.get("current_turn_topic") or "UNKNOWN")
    if topic != "UNKNOWN":
        context["last_assistant_topic"] = topic
        context["temporary_topic"] = topic
    if resolution.get("return_topic"):
        context["return_topic"] = resolution["return_topic"]
    turn = int(getattr(session, "turn_sequence", 0) or 0)
    assistant_question = _displayed_question(assistant_text, next_question)
    context["last_assistant_question"] = assistant_question[-240:] if assistant_question else None
    previous_pending = dict(getattr(session, "pending_question", None) or context.get("pending_question") or {})
    follow_up = dict(resolution.get("follow_up_resolution") or {})
    if previous_pending:
        if follow_up and (not follow_up.get("question_id") or follow_up.get("question_id") == previous_pending.get("question_id")):
            _archive_pending_question(session, "answered", turn)
        elif resolution.get("dialog_act") == "CANCEL_PENDING_QUESTION":
            _archive_pending_question(session, "cancelled", turn)
        elif resolution.get("substantive_topic_switch") or resolution.get("dialog_act") in {"TOPIC_SWITCH", "CORRECTION"}:
            _archive_pending_question(session, "superseded", turn)
        elif (
            previous_pending.get("type") in {"OPTION_SELECTION", "SCENARIO_SELECTION"}
            and resolution.get("dialog_act") in {"INFORM", "ELLIPTICAL_FOLLOWUP"}
            and str(resolution.get("scenario_type") or "") == str(previous_pending.get("scenario_type") or "")
        ):
            # A concrete in-scene symptom can answer a category question even
            # when it is richer than one of the displayed labels.
            _archive_pending_question(session, "answered", turn)
        elif previous_pending.get("status", "OPEN") == "OPEN":
            age = turn - int(previous_pending.get("asked_turn") or turn)
            if age > PENDING_QUESTION_TTL_TURNS:
                _archive_pending_question(session, "expired", turn)

    pending = None
    if assistant_question:
        typed_pending = _pending_question_descriptor(assistant_question, resolution, turn)
        if typed_pending and typed_pending.get("type") in {"SCENARIO_SELECTION", "SCENARIO_CONFIRMATION"}:
            pending = typed_pending
        else:
            pending = _option_selection_descriptor(assistant_question, resolution, turn) or typed_pending
    forced_pending = resolution.get("new_pending_question")
    if isinstance(forced_pending, dict) and assistant_question:
        pending = {**dict(forced_pending), **(pending or {})}
    if pending and assistant_question:
        sealed = _seal_pending_question(session, resolution, pending, assistant_question, turn)
        context["pending_question"] = sealed
        session.pending_question = sealed
    elif not getattr(session, "pending_question", None):
        context.pop("pending_question", None)
        session.pending_question = {}
    compact_reply = str(assistant_text or "")
    offered = []
    if "企业业务" in compact_reply:
        offered.append("ENTERPRISE_BUSINESS")
    if "公开实践" in compact_reply:
        offered.append("ENTERPRISE_PUBLIC_PRACTICE")
    if "具体产品" in compact_reply or "产品资料" in compact_reply:
        offered.append("ENTERPRISE_PRODUCT")
    # Offered enterprise follow-ups are only inferred from enterprise-topic
    # answers. Capability replies may mention "具体产品事实" as a boundary;
    # that wording must not silently switch a mining conversation to products.
    if offered and topic.startswith("ENTERPRISE_"):
        context["last_assistant_offered_options"] = offered
        context["last_assistant_topic"] = ENTERPRISE_TOPIC
        context["temporary_topic"] = ENTERPRISE_TOPIC
    elif not topic.startswith("ENTERPRISE_"):
        context.pop("last_assistant_offered_options", None)
    if resolution.get("resolved_referent"):
        context["last_user_selected_option"] = resolution["resolved_referent"]
    if topic.startswith("MINING_") and resolution.get("return_topic") == topic:
        context.pop("return_topic", None)
    context["last_user_dialog_act"] = resolution.get("dialog_act")
    context["last_resolved_referent"] = resolution.get("resolved_referent")
    context["last_assistant_answer"] = str(assistant_text or "")[-1200:]
    context["last_assistant_intent"] = resolution.get("intent") or resolution.get("semantic_intent")
    context["last_parent_intent"] = resolution.get("parent_intent") or context["last_assistant_intent"]
    scenario_type = str(resolution.get("scenario_type") or "UNKNOWN_SCENARIO")
    if scenario_type != "UNKNOWN_SCENARIO" and resolution.get("intent") != "SCENARIO_CONFLICT_CONFIRMATION":
        scenario_state = {
            "scenario_type": scenario_type,
            "subscenario": resolution.get("scenario_subtype"),
            "source_turn": turn,
            "confidence": "CUSTOMER_CORRECTED" if resolution.get("intent") == "SCENARIO_CORRECTION" else "CURRENT_TURN_CLASSIFIED",
        }
        context["scenario_state"] = scenario_state
        session.scenario_state = scenario_state
    relationship = dict(getattr(session, "customer_relationship_state", {}) or {})
    for field_name, row in (resolution.get("extracted_relationship_slots") or {}).items():
        if not isinstance(row, dict):
            continue
        enriched = {
            **row, "source_turn": int(getattr(session, "turn_sequence", 0) or 0),
            "source_text": str(row.get("original_quote") or "")[:180],
        }
        previous = relationship.get(field_name)
        if field_name == "customer_role" and isinstance(previous, dict):
            prior_value = previous.get("value")
            if prior_value and prior_value != enriched.get("value"):
                changes = list(relationship.get("customer_role_history") or [])
                changes.append({**previous, "superseded_at_turn": enriched["source_turn"]})
                relationship["customer_role_history"] = changes[-8:]
        if field_name == "interest_topics":
            old_rows = list(relationship.get(field_name) or [])
            new_value = list(enriched.get("value") or [])
            merged = []
            if old_rows:
                merged.extend(old_rows[-3:])
            if new_value:
                existing = set(item for old in merged for item in old.get("value", []))
                if not set(new_value).issubset(existing):
                    merged.append(enriched)
            relationship[field_name] = merged[-6:]
        else:
            relationship[field_name] = enriched
    context["relationship_state"] = relationship
    session.customer_relationship_state = relationship
    session.local_dialogue_context = context
    session.topic_stack = list(resolution.get("topic_stack") or getattr(session, "topic_stack", []) or [])
    return context
