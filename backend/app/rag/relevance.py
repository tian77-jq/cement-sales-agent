"""Conservative application-only passage filtering; never rewrites KB metadata."""
from __future__ import annotations

from dataclasses import replace
import re


def rank_information_passages(items, query: str, *, top_k: int = 5):
    """Rank actual passages, without treating a source title as entity evidence.

    This lexical retrieval heuristic does not establish factual support. Returned
    excerpts remain contiguous source text and the planner owns interpretation.
    """
    terms = set(re.findall(r"[a-z0-9_.-]{2,}", query.casefold()))
    for run in re.findall(r"[\u4e00-\u9fff]+", query):
        terms.update(run[i:i+n] for n in range(2, min(6, len(run)) + 1)
                     for i in range(len(run) - n + 1))
    scored = []
    seen = set()
    for index, item in enumerate(items):
        content = str(item.content or "")
        # Deduplicate exact observations only. Keep conflicting identities/URLs
        # visible to the publication boundary rather than silently choosing one.
        identity = (item.document, item.chunk_id, content,
                    str((item.metadata or {}).get('source_url')),
                    str((item.metadata or {}).get('source_id')))
        if identity in seen:
            continue
        seen.add(identity)
        matches = sorted((term for term in terms if term in content.casefold()),
                         key=lambda term: (-len(term), content.casefold().find(term), term))
        scored.append((len(matches[0]) if matches else 0, len(matches), index, item, matches))
    strongest = max((row[0] for row in scored), default=0)
    # Require a longer body match only when the API actually returned one.
    # Short queries retain their original candidates for model assessment.
    threshold = min(3, strongest)
    selected = [row for row in scored if row[0] >= threshold]
    excluded = len(scored) - len(selected)
    selected.sort(key=lambda row: (-(int('海螺' in query and '海螺' in str(row[3].content))), -row[0], -row[1], row[2]))
    output = []
    for _, _, _, item, matches in selected[:top_k]:
        content = str(item.content or "")
        position = content.casefold().find(matches[0]) if matches else 0
        if '海螺' in query and '海螺' in content:
            # The longest generic legal suffix may belong to the NEXT company.
            # Anchor extraction on the requested entity before sentence bounds.
            position = content.find('海螺')
        start = max(content.rfind("。", 0, position), content.rfind("\n", 0, position)) + 1
        # Retain an exact, bounded excerpt around the actual query match, rather
        # than the beginning of a multi-company chunk.
        excerpt=content[start:start+700]
        metadata=dict(item.metadata or {})
        if '海螺' in query:
            metadata['evidence_scope'] = ('ENTITY_MENTION_NOT_CLAIM_SUPPORT' if '海螺' in excerpt else
                'OTHER_ENTITY_CASE' if re.search(r'(?:股份|有限)(?:责任)?公司',excerpt) else 'INDUSTRY_BACKGROUND')
        output.append(replace(item, content=excerpt, metadata=metadata))
    return output, excluded, sum(row[0] > 0 for row in selected)

FOREIGN = ("汽车", "有色金属", "氧化铝", "陶瓷", "建陶", "瓷砖", "抛釉砖", "辊道窑", "玻璃", "玻璃窑", "纺纱", "鞋面", "厨电", "压缩机", "发动机")

# Prerequisite conflicts: evidence that assumes a site capability the customer
# explicitly said they do not have must not be used, otherwise the readiness
# contradiction check would abstain on evidence the site can never satisfy.
PREREQUISITE_RULES = (
    (("没有DCS", "没有 DCS", "无DCS", "无 DCS", "未部署DCS", "未上DCS"), ("已有DCS", "已有 DCS", "DCS系统", "接入DCS", "基于DCS")),
    (("不能联网", "不允许外网", "不允许联网", "仅内网", "只能内网", "断网", "私有化", "厂内"), ("云端", "持续联网", "公有云", "外网")),
)


def _stated_constraints(requirement) -> str:
    return " ".join(
        str(value)
        for value in (
            getattr(requirement, "current_system", None),
            getattr(requirement, "available_data", None),
            " ".join(getattr(requirement, "constraints", None) or []),
            " ".join((getattr(requirement, "site_facts", None) or {}).values()),
        )
        if value
    )


def violates_site_constraints(text: str, requirement) -> bool:
    facts = _stated_constraints(requirement)
    for negations, prerequisites in PREREQUISITE_RULES:
        if any(marker in facts for marker in negations) and any(marker in text for marker in prerequisites):
            return True
    return False


def classify_evidence_relation(item, requirement, focus: str | None = None) -> str:
    """Classify passage-level relation to the current problem, not document tags."""
    text = str(getattr(item, "content", "") or "")
    problem = getattr(requirement, "problem", None)
    stage = getattr(requirement, "process_stage", None)
    metadata = getattr(item, "metadata", {}) or {}
    approved_enterprise = (
        metadata.get("enterprise_id") == "conch"
        and metadata.get("review_status") == "approved"
    )
    if stage in {"矿山", "采矿"} or problem == "运输调度问题":
        direct = ("矿山", "矿车", "运矿", "采矿", "配矿", "运输调度", "车铲协同", "无人驾驶矿车")
        supporting = ("车辆定位", "运输任务", "车辆台账", "车辆数据", "调度数据", "运输数据")
    elif problem in {"能耗偏高", "能耗升高", "煤耗偏高"}:
        direct = ("煤耗", "热耗", "回转窑能效", "回转窑能耗监测", "窑尾温度", "熟料能耗", "节能诊断")
        supporting = ("能源管理", "能耗监测", "能源计量", "能效管理", "数据采集")
    elif focus == "设备远程运维" or problem in {"设备频繁停机或故障", "设备停机"}:
        direct = ("频繁停机", "设备停机", "停机故障", "非计划停机", "故障预警", "预测性维护", "预测维护", "状态检修", "设备故障")
        supporting = ("设备监测", "设备状态", "状态监测", "振动", "轴承", "维修记录", "检修")
    elif problem in {"产能或生产效率问题", "生产效率问题", "产量偏低"}:
        direct = ("台时产量", "运转率", "产量瓶颈", "生产效率", "产能")
        supporting = ("生产数据", "数据分析", "生产管理")
    elif problem in {"产品质量或指标波动", "质量波动"}:
        direct = ("质量波动", "水泥质量", "熟料质量", "强度检测", "质量控制")
        supporting = ("质量管理", "质量检测", "成分", "检验")
    elif problem in {"生产自动化不足", "自动化不足"}:
        direct = ("智能制造", "智能工厂", "生产线自动化", "MES", "DCS", "生产数据采集")
        supporting = ("数据治理", "生产管理", "设备联网", "数字化建设")
    else:
        direct = ()
        supporting = ("水泥", "熟料", "回转窑", "生料", "烧成")
    cement_context = any(term in text for term in ("水泥", "熟料", "回转窑", "生料", "烧成"))
    if not cement_context:
        return "BACKGROUND"
    if any(term in text for term in direct):
        if approved_enterprise and metadata.get("enterprise_scenario_match") is True:
            return "ENTERPRISE_DIRECT"
        return "DIRECT"
    if any(term in text for term in supporting):
        return "SUPPORTING"
    return "BACKGROUND"


def tag_evidence_relation(item, requirement, focus: str | None = None):
    metadata = dict(getattr(item, "metadata", {}) or {})
    relation = classify_evidence_relation(item, requirement, focus)
    metadata["evidence_relation"] = relation
    metadata["relevance_to_current_request"] = relation
    metadata["source_trust_status"] = str(metadata.get("review_status") or "unknown")
    try:
        return replace(item, metadata=metadata)
    except TypeError:
        item.metadata = metadata
        return item


def select_evidence(items, requirement, focus: str | None = None, *, query: str | None = None):
    approved = []
    seen = set()
    problem = requirement.problem
    mining_topic = requirement.process_stage in {"矿山", "采矿"} or problem == "运输调度问题"
    request_anchors: tuple[str, ...] = ()
    query_anchors: tuple[str, ...] = ()
    if query:
        normalized_query = str(query).lower()
        query_anchors = tuple(dict.fromkeys(
            marker for marker in (
                "矿山", "矿区", "矿车", "车辆", "运输调度", "运输任务", "定位", "装卸",
                "回转窑", "熟料", "生料", "烧成", "原燃料", "燃料", "煤耗", "电耗",
                "能耗", "质量", "成分", "风机", "电机", "振动", "轴承", "故障",
                "dcs", "mes", "excel", "台账", "时间戳", "采集频率", "参数",
            ) if marker in normalized_query
        ))
    if mining_topic:
        intent = ("矿山", "矿车", "运矿", "运输调度", "采矿", "配矿", "车铲协同", "无人驾驶")
    elif focus == "设备远程运维" or problem in {"设备频繁停机或故障", "设备停机"}:
        intent = ("故障", "运维", "运行维护", "预测性维护", "预测维护", "检修", "维修记录", "设备状态", "设备巡检", "停机", "振动", "轴承", "预警", "状态监测")
    elif problem in {"能耗偏高", "能耗升高", "煤耗偏高"}:
        intent = ("能耗", "煤耗", "电耗", "热耗", "能效", "节能诊断", "能源计量", "能源管理")
    elif problem in {"产品质量或指标波动", "质量波动"}:
        intent = ("质量", "检测", "强度", "成分", "质量控制")
    elif problem in {"产能或生产效率问题", "生产效率问题", "产量偏低"}:
        intent = ("台时产量", "运转率", "产量", "产能", "生产效率", "数据分析")
    elif problem in {"生产自动化不足", "自动化不足"}:
        intent = ("智能制造", "智能工厂", "自动化", "生产线", "数据采集", "MES", "DCS", "数字化矿山")
    else:
        # Keep the broad vocabulary only for unclassified general questions.
        # Explicitly classified industrial problems above use a topical filter.
        intent = ("智能", "数据", "数字")
        if query:
            q = str(query).lower()
            request_anchors = tuple(dict.fromkeys(
                marker for marker in (
                    "水泥熟料", "熟料", "水泥生产", "生产工序", "回转窑", "生料", "烧成",
                    "矿山运输", "矿山", "矿车", "运输调度", "车辆定位", "定位数据",
                    "水泥磨", "粉磨", "煤耗", "能耗", "质量控制", "智能制造", "智能工厂",
                    "数字化矿山", "数字化转型", "工业互联网", "dcs", "mes", "台账",
                ) if marker in q
            ))
            if request_anchors:
                intent = request_anchors
    for item in items:
        text = item.content
        key = (item.document, text.strip())
        if key in seen or item.domain != "cement_industry":
            continue
        status = item.metadata.get("review_status")
        published_conch_demo_card = (
            item.metadata.get("enterprise_index_published") is True
            and item.metadata.get("index_name") == "enterprise_index"
            and item.metadata.get("enterprise_id") == "conch"
            and status == "rule_reviewed_demo_publish"
            and item.metadata.get("verification_status") == "parsed_pending_human_review"
        )
        if status != "approved" and not published_conch_demo_card:
            continue
        if any(marker in text for marker in ('标准拟制定清单', '典型案例名单', '评选结果')):
            continue
        if violates_site_constraints(text, requirement):
            continue
        # Document-level cement tags alone do not prove passage-level relevance.
        if any(word in text for word in FOREIGN):
            continue
        # Query anchors help narrow the broad fallback intent above. They do
        # not veto supporting passages for an already classified problem;
        # the relation and decision gates still control whether a passage can
        # ground a recommendation.
        if any(marker in text for marker in ("技术/产品名称", "主要技术经济指标", "推广应用前景")):
            continue
        if not any(word in text for word in ("水泥", "回转窑", "熟料", "生料", "烧成")):
            continue
        if not any(word in text for word in intent):
            continue
        tagged = tag_evidence_relation(item, requirement, focus)
        if tagged.metadata.get("evidence_relation") == "BACKGROUND":
            if request_anchors and any(anchor in text.lower() for anchor in request_anchors):
                tagged.metadata["evidence_relation"] = "SUPPORTING"
                tagged.metadata["relevance_to_current_request"] = "SUPPORTING"
            else:
                continue
        seen.add(key)
        approved.append(tagged)
    return approved[:5]


def grounded_directions(req, evidence, focus=None):
    text = "\n".join(x.content for x in evidence)
    candidates = []
    if req.problem == "能耗偏高":
        candidates += [("能耗", "能耗监测与基线核对"), ("能源", "能源管理能力评估"), ("过程控制", "生产过程控制能力评估")]
    if req.problem == "设备频繁停机或故障" or focus == "设备远程运维":
        candidates += [("监测", "设备运行监测能力评估"), ("运维", "设备运维能力评估"), ("运行维护", "设备运维能力评估"), ("故障", "故障记录与预警能力评估")]
    if req.process_stage == "矿山":
        candidates += [("数字化矿山", "数字化矿山能力评估"), ("矿山", "矿山数字化场景核对")]
    if req.problem == "产品质量或指标波动":
        candidates += [("质量", "质量管理能力评估")]
    return list(dict.fromkeys(label for marker, label in candidates if marker in text))[:3]
