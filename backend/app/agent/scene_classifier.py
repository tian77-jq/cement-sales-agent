"""Current-turn industrial/commercial scenario labels.

The classifier only describes evidence in the current utterance. Prior
conversation state is used by the caller to detect conflicts, never to invent
the current scene.
"""
from __future__ import annotations

import re


_CEMENT_STAGES = (
    ("RAW_MEAL_PREPARATION", ("生料制备", "原料制备", "生料环节", "生料那块", "生料那部分", "生料")),
    ("CLINKER_BURNING", ("熟料烧成", "熟料冷却", "熟料系统", "烧成", "回转窑", "窑系统", "窑炉", "窑头", "窑尾")),
    ("CEMENT_GRINDING", ("水泥粉磨", "水泥磨", "粉磨", "磨机")),
    ("PACKAGING", ("包装工段", "包装", "装袋", "码垛", "码垛机器人")),
)
_MINING_MARKERS = (
    "矿上", "矿山", "矿区", "采矿", "采掘", "露天矿", "井下", "矿石",
    "采场", "采区", "挖机", "钻机", "爆破", "选矿厂", "矿用设备",
)
_TRANSPORT_MARKERS = (
    "运输调度", "矿山运输", "矿上运输", "运输车辆", "运输车", "矿车", "车辆调度", "车队调度",
    "外运车辆", "物流车队", "运输车队", "装车发运", "散装发运", "发运效率",
)
_MINING_OPERATIONS = (
    ("MINING_EQUIPMENT", ("采掘设备", "采矿设备", "矿山设备", "采掘装备")),
    ("MINING_PRODUCTION_ORGANIZATION", ("产量组织", "生产组织", "采矿组织", "采掘组织")),
)
_CEMENT_CONTEXT = (
    "水泥厂", "水泥生产", "水泥生产线", "水泥制造", "熟料生产", "水泥工厂",
    "水泥节能", "水泥能耗", "水泥怎么才能", "水泥磨", "水泥粉磨", "水泥熟料",
)
_PROCUREMENT_MARKERS = (
    "采购", "买水泥", "购买水泥", "水泥用量", "建房买", "采购流程",
    "水泥交付", "采购合同", "标号比较", "强度等级选择",
)
_SALES_MARKERS = (
    "怎么卖", "怎么销售", "销售策略", "推荐给客户", "推荐海螺", "大型工程客户", "经销商",
    "供货能力", "向客户推荐", "客户推荐", "产品推荐",
)


def classify_scenario(message: str) -> dict[str, object]:
    """Classify only the current message into a bounded scenario taxonomy."""
    text = str(message or "").strip()
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return {"scenario_type": "UNKNOWN_SCENARIO", "subscenario": None, "confidence": "NONE", "signals": []}

    if any(marker in compact for marker in _SALES_MARKERS):
        return {"scenario_type": "PRODUCT_SALES", "subscenario": "SALES_STRATEGY", "confidence": "HIGH", "signals": ["CUSTOMER_SALES_LANGUAGE"]}
    if (
        any(marker in compact for marker in _PROCUREMENT_MARKERS)
        or "水泥" in compact and any(marker in compact for marker in ("到货", "交付", "批次", "供货"))
        or "标号" in compact and any(marker in compact for marker in ("比较", "选择", "选哪种"))
        or re.search(r"\d+(?:\.\d+)?\s*(?:包|袋|吨|平方米|平米|㎡)", compact)
    ):
        return {"scenario_type": "PROCUREMENT", "subscenario": "CUSTOMER_PURCHASE", "confidence": "HIGH", "signals": ["PURCHASE_LANGUAGE"]}

    cement_stage = next((stage for stage, markers in _CEMENT_STAGES if any(marker in compact for marker in markers)), None)
    mining_context = any(marker in compact for marker in _MINING_MARKERS)
    explicit_cement = any(marker in compact for marker in _CEMENT_CONTEXT)
    transport = any(marker in compact for marker in _TRANSPORT_MARKERS)
    if cement_stage and (explicit_cement or not mining_context):
        return {"scenario_type": "CEMENT_MANUFACTURING", "subscenario": cement_stage, "confidence": "HIGH", "signals": ["CEMENT_PROCESS_STAGE"]}
    if mining_context:
        if transport:
            return {"scenario_type": "MINING_OPERATION", "subscenario": "TRANSPORT_DISPATCH", "confidence": "HIGH", "signals": ["MINING_CONTEXT", "TRANSPORT_ACTIVITY"]}
        operation = next((name for name, markers in _MINING_OPERATIONS if any(marker in compact for marker in markers)), None)
        return {
            "scenario_type": "MINING_OPERATION", "subscenario": operation,
            "confidence": "HIGH" if operation else "MEDIUM",
            "signals": ["MINING_CONTEXT", *( ["MINING_OPERATION_DETAIL"] if operation else [])],
        }
    if transport:
        return {"scenario_type": "TRANSPORT_DISPATCH", "subscenario": "TRANSPORT_DISPATCH", "confidence": "HIGH", "signals": ["TRANSPORT_ACTIVITY"]}
    if explicit_cement:
        return {"scenario_type": "CEMENT_MANUFACTURING", "subscenario": None, "confidence": "HIGH", "signals": ["CEMENT_CONTEXT"]}

    from app.prompts.company_profile import is_general_opinion_request, is_general_small_talk_statement
    if is_general_opinion_request(text) or is_general_small_talk_statement(text):
        return {"scenario_type": "GENERAL_CONSULTING", "subscenario": "OPEN_OR_CASUAL", "confidence": "HIGH", "signals": ["OPEN_DOMAIN_LANGUAGE"]}
    return {"scenario_type": "UNKNOWN_SCENARIO", "subscenario": None, "confidence": "LOW", "signals": []}


def scenario_options(scenario_type: str) -> list[dict[str, object]]:
    """Return response choices with canonical values and semantic aliases."""
    catalogs = {
        "MINING_OPERATION": [
            {"number": 1, "label": "运输调度", "value": "TRANSPORT_DISPATCH", "aliases": ["矿山运输", "矿上运输", "车队调度", "车辆调度", "运输那块"]},
            {"number": 2, "label": "采掘设备", "value": "MINING_EQUIPMENT", "aliases": ["采矿设备", "矿山设备", "设备开采"]},
            {"number": 3, "label": "产量组织", "value": "MINING_PRODUCTION_ORGANIZATION", "aliases": ["生产组织", "采矿组织", "采掘组织"]},
            {"number": 4, "label": "其他方面", "value": "OTHER_MINING_OPERATION", "aliases": ["其他", "别的方面"]},
        ],
        "CEMENT_MANUFACTURING": [
            {"number": 1, "label": "生料制备", "value": "RAW_MEAL_PREPARATION", "aliases": ["原料制备", "生料环节", "生料那块", "生料那部分"]},
            {"number": 2, "label": "烧成", "value": "CLINKER_BURNING", "aliases": ["熟料烧成", "窑系统", "回转窑"]},
            {"number": 3, "label": "水泥粉磨", "value": "CEMENT_GRINDING", "aliases": ["粉磨", "水泥磨", "磨机"]},
            {"number": 4, "label": "包装", "value": "PACKAGING", "aliases": ["包装工段", "装袋", "码垛"]},
        ],
    }
    return [dict(row) for row in catalogs.get(scenario_type, [])]


def match_scenario_option(message: str, options: list[dict[str, object]]) -> dict[str, object] | None:
    """Resolve an ordinal or a semantic label against options actually shown."""
    compact = re.sub(r"[\s，。！？、,.!?；;：:]", "", str(message or "")).lower()
    if not compact:
        return None
    digit_words = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    match = re.fullmatch(r"(?:第)?([1-9一二三四五六七八九])(?:个|项|条)?", compact)
    if match:
        token = match.group(1)
        number = int(token) if token.isdigit() else digit_words.get(token)
        row = next((item for item in options if int(item.get("number") or 0) == number), None)
        if row:
            return row
    for row in options:
        label = re.sub(r"\s+", "", str(row.get("label") or "")).lower()
        aliases = [re.sub(r"\s+", "", str(item)).lower() for item in row.get("aliases", [])]
        if compact == label or label and label in compact or any(alias and alias in compact for alias in aliases):
            return row
    return None
