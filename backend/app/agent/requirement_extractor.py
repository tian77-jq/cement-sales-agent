"""Conservative, deterministic requirement extraction for the MVP."""
from __future__ import annotations

import re

from app.agent.customer_memory import _budget_cap_from_text, _is_pending_budget_statement
from app.knowledge.ontology import load_ontology
from app.models import CustomerRequirement
from app.knowledge.intent_mapping import match_spoken_intent

# Default goals for problems recognized only via the ontology (e.g. "煤耗偏高").
_ONTOLOGY_GOALS = {
    "能耗偏高": "节能降耗",
    "设备频繁停机或故障": "降低非计划停机",
    "产品质量或指标波动": "提高质量稳定性",
    "产能或生产效率问题": "提高产能",
    "生产自动化不足": "提升生产自动化与智能制造能力",
    "运输调度问题": "提升矿山运输调度能力",
    "包装码垛依赖人工": "提升包装码垛自动化水平",
    "窑系统调节依赖人工": "提升窑系统运行调节自动化水平",
}

# Compositional manual-operation signals. These are semantic slots rather than
# full-utterance aliases: an entity, an operation, and an explicit manual-mode
# signal must all be present before a specific current problem is selected.
_MANUAL_OPERATION_PROBLEMS = (
    {
        "entities": ("矿山运输", "运输车辆", "矿车", "车辆", "运输"),
        "operations": ("调度", "派单", "派车", "调车"),
        "problem": "运输调度问题",
        "goal": "提升矿山运输调度能力",
        "equipment": "运输设备",
        "stage": "矿山",
    },
    {
        "entities": ("包装线", "包装"),
        "operations": ("码垛", "装袋", "装包"),
        "problem": "包装码垛依赖人工",
        "goal": "提升包装码垛自动化水平",
        "equipment": "包装设备",
        "stage": "包装",
    },
    {
        "entities": ("回转窑", "窑系统", "窑"),
        "operations": ("调节", "调控", "控制"),
        "problem": "窑系统调节依赖人工",
        "goal": "提升窑系统运行调节自动化水平",
        "equipment": "回转窑",
        "stage": "烧成",
    },
    {
        "entities": ("设备", "巡检", "点检"),
        "operations": ("巡检", "点检", "检查"),
        "problem": "设备巡检依赖人工",
        "goal": "提升设备巡检数字化与自动化水平",
        "equipment": "生产设备",
        "stage": "设备管理",
    },
)
_MANUAL_MODE_SIGNALS = ("人工", "手工", "人工操作", "人工控制")

# Spoken/ASR-friendly intent aliases. These establish the customer's goal before
# optional process/equipment slots are complete; the later rules still refine them.
_INTENT_ALIASES = (
    (("煤耗高", "煤耗偏高", "耗煤高", "耗煤偏高", "降低煤耗", "降煤耗", "节煤", "能耗高", "能耗偏高", "节能降耗"), "能耗偏高", "节能降耗"),
    (("预测性维护", "预测维护", "状态监测", "设备健康", "故障预警", "减少停机", "频繁停机", "设备故障"), "设备频繁停机或故障", "降低非计划停机"),
    (("质量不稳定", "质量波动", "指标波动", "强度波动", "提高质量", "质量控制"), "产品质量或指标波动", "提高质量稳定性"),
    (("数字化矿山", "采矿调度", "配矿调度", "生产自动化", "智能制造"), "生产自动化不足", "提升生产自动化与智能制造能力"),
    (("提高产能", "产能提升", "生产效率", "提效", "增产"), "产能或生产效率问题", "提高产能"),
    (("矿上的车经常乱跑", "矿上车经常乱跑", "矿上的车乱跑", "车老乱跑", "车辆乱跑", "车经常跑错", "车辆管理粗放", "车辆调度和台账管理都比较粗放", "车辆调度和台账管理比较粗放", "调度和台账管理都比较粗放", "调度很乱"), "运输调度问题", "提升矿山运输调度能力"),
    (("海螺数字化", "海螺智能制造", "海螺数字化生产", "海螺数字化平台", "海螺水泥智能制造"), "企业数字化能力咨询", "了解企业数字化方向"),
)


def is_explicit_enterprise_query(message: str) -> bool:
    text = str(message or "").strip().lower()
    if any(marker in text for marker in ("不是海螺", "不问海螺", "非海螺", "不是conch", "not conch", "不是海螺的")):
        return False
    named_enterprise = "海螺" in text or "conch" in text
    asks_about_enterprise = any(term in text for term in (
        "介绍", "实践", "智能制造", "数字化转型", "数字化管理", "数字化矿山", "怎么做", "如何做",
        "主营", "业务", "产品", "水泥品种", "产品型号", "产品目录", "集团和", "有哪些", "能力", "是什么",
        "公开", "年报", "披露", "绿色低碳", "来源", "证据", "客户吗", "是不是客户", "别编数据", "了解",
        "生产技术", "生产工艺", "水泥生产", "熟料烧成", "熟料强度", "强度预测", "生产效率", "高效", "能效", "优化",
    )) or (
        "客户" in text
        and any(token in text for token in ("砼智销", "我们", "你们", "本系统", "合作"))
        and any(token in text for token in ("是", "是否", "是不是", "属于", "合作"))
    )
    return named_enterprise and asks_about_enterprise


class RequirementExtractor:
    """Extract only signals supported by explicit user wording."""

    def extract(self, message: str, current: CustomerRequirement | None = None) -> CustomerRequirement:
        req = current or CustomerRequirement()
        # Snapshot BEFORE any mutation: `req` aliases `current`, so reading
        # current.problem later would see the already-updated problem.
        original_problem = getattr(current, "problem", None) if current is not None else None
        text = message.strip()
        if not text:
            req.missing_fields = self.missing_fields(req)
            return req

        # Detect the business intent first. This is deliberately additive: explicit
        # equipment/stage/problem rules below remain authoritative when present.
        enterprise_query = is_explicit_enterprise_query(text)
        spoken_intent = None if enterprise_query else match_spoken_intent(text)
        if spoken_intent:
            req.process_stage = req.process_stage or spoken_intent.get("process_stage")
            req.equipment = req.equipment or spoken_intent.get("equipment")
            req.problem = req.problem or spoken_intent.get("problem")
            req.goal = req.goal or spoken_intent.get("goal")
        for aliases, problem, goal in _INTENT_ALIASES:
            if enterprise_query and problem == "生产自动化不足":
                continue
            if any(alias in text for alias in aliases):
                req.problem = req.problem or problem
                req.goal = req.goal or goal
                break

        # Explicitly mark clearly non-cement requests so the policy can
        # fail closed before clarification or retrieval.  This is a small
        # deny-list for unambiguous domains, not keyword-based cement routing.
        if any(token in text for token in (
            "医院", "医疗", "患者", "病床", "CT设备", "核磁", "放射",
            "学校", "课堂", "学生", "银行", "信贷", "理赔", "保险", "反欺诈",
            "汽车", "焊装", "电池产线", "超市", "生鲜", "酒店", "客房",
            "机场", "行李", "航空公司", "航班", "药厂", "电商", "客服机器人",
            "零售", "人货场", "地铁", "客流", "快递", "分拨中心",
        )):
            req.industry = "out_of_domain"

        if "不是回转窑" in text and any(token in text for token in ("磨机", "水泥磨", "生料磨")):
            req.equipment = "磨机"
            req.process_stage = req.process_stage or "水泥粉磨"
        elif any(token in text for token in ("回转窑", "窑")):
            req.equipment = "回转窑"
            req.process_stage = req.process_stage or "烧成"
        elif any(token in text for token in ("磨机", "水泥磨", "生料磨")):
            req.equipment = "磨机"
            if "生料磨" in text:
                req.process_stage = "生料制备"
            elif any(token in text for token in ("磨机", "水泥磨")):
                req.process_stage = "水泥粉磨"
        elif "风机" in text:
            req.equipment = "风机"
        elif any(token in text for token in ("运输靠人工", "矿上的车", "车辆调度", "车辆乱跑", "车乱跑", "车老乱跑", "车经常跑错")):
            req.equipment = "运输设备"
        elif any(token in text for token in ("输送", "皮带")):
            req.equipment = "输送设备"
        elif any(token in text for token in ("质量控制", "在线检测", "取样")):
            req.equipment = "质量控制设备"
        elif any(token in text for token in ("矿山设备", "矿山系统")):
            req.equipment = "矿山设备"

        stage_rules = (("矿山", "矿山"), ("破碎", "原料破碎"), ("生料", "生料制备"),
                       ("均化", "生料均化"), ("烧成", "烧成"), ("煅烧", "烧成"),
                       ("熟料冷却", "熟料冷却"), ("粉磨", "水泥粉磨"),
                       ("包装", "包装"), ("仓储", "仓储"), ("物流", "物流"))
        for marker, stage in stage_rules:
            if marker in text:
                req.process_stage = stage
                break

        if any(token in text for token in ("矿上的车经常乱跑", "矿上车经常乱跑", "矿上的车乱跑", "车老乱跑", "车辆乱跑", "车经常跑错", "车乱跑", "车辆调度和台账管理都比较粗放", "车辆调度和台账管理比较粗放", "调度和台账管理都比较粗放")):
            req.problem = "运输调度问题"
            req.goal = req.goal or "提升矿山运输调度能力"
            req.process_stage = req.process_stage or "矿山"
            req.equipment = req.equipment or "运输设备"
        elif any(token in text for token in (
            "运输车辆调度靠人工", "车辆调度靠人工", "矿山运输调度靠人工", "矿山运输靠人工调度", "运输调度靠人工", "运输靠人工",
            "车辆管理粗放", "调度很乱",
        )):
            # These expressions name a concrete transport-dispatch operation
            # and its manual workflow. Keep the customer problem at that level;
            # the broader automation category may remain an ontology parent,
            # but must not replace the stated project objective.
            req.problem = "运输调度问题"
            req.goal = req.goal or "提升矿山运输调度能力"
            req.process_stage = req.process_stage or "矿山"
            req.equipment = req.equipment or "运输设备"
        elif any(token in text for token in ("停机", "故障", "维修", "振动异常", "振动偏高", "报警")):
            req.problem = "设备频繁停机或故障"
            req.goal = req.goal or "降低非计划停机"
        elif any(token in text for token in ("能耗", "耗电", "电耗", "节能", "高耗")):
            req.problem = "能耗偏高"
            req.goal = req.goal or "节能降耗"
        elif any(token in text for token in (
            "质量波动", "质量不稳定", "质量稳定性", "指标波动", "强度波动",
            "熟料质量", "水泥质量", "水泥强度", "产品质量",
        )):
            req.problem = "产品质量或指标波动"
            req.goal = req.goal or "提高质量稳定性"
        elif any(token in text for token in ("自动化不足", "数字化矿山")) or ("智能制造" in text and not enterprise_query):
            # A route/data/confirmation question about digital mining is not a
            # new field symptom; preserve an already specific problem.
            if not req.problem or req.problem == "生产自动化不足":
                req.problem = "生产自动化不足"
                req.goal = req.goal or "提升生产自动化与智能制造能力"
        elif any(token in text for token in ("产能", "日产", "产量")):
            req.problem = "产能或生产效率问题"
            req.goal = req.goal or "提高产能"

        # Prefer a specific current operation over the broad automation parent.
        # The matcher requires all three semantic slots and does not depend on
        # one exact Chinese sentence or word order.
        manual_problem = _match_manual_operation_problem(text)
        if manual_problem:
            req.problem = manual_problem["problem"]
            req.goal = manual_problem["goal"]
            req.equipment = req.equipment or manual_problem["equipment"]
            req.process_stage = req.process_stage or manual_problem["stage"]

        # Ontology fallback: fill only the slots the deterministic rules above left
        # empty (e.g. "煤耗偏高", "熟料强度波动", "矿山设备"). It never overrides an
        # explicit extraction, so existing labels and decisions stay unchanged.
        ontology = load_ontology()
        if not req.process_stage:
            req.process_stage = ontology.match_stage(text)
        if not req.equipment:
            req.equipment = ontology.match_equipment(text)
        if (
            any(marker in text for marker in ("磨机", "水泥磨", "生料磨"))
            and any(marker in text for marker in ("其实", "实际要", "更正", "准确说", "改成", "改为"))
            and any(marker in text for marker in ("不是", "而不是", "不需要", "原来"))
        ):
            # An explicit current-turn correction replaces a stale equipment
            # label even if the old equipment is also mentioned as the
            # superseded value in the same sentence.
            req.equipment = "磨机"
        if not req.problem:
            req.problem = ontology.match_problem(text)
            if req.problem and not req.goal:
                req.goal = _ONTOLOGY_GOALS.get(req.problem)

        if not req.goal and any(token in text for token in ("评估优化方案", "评估方案", "优化方案", "提高运行稳定性", "提升稳定性")):
            req.goal = "评估生产优化方案"

        # Preserve the customer's wording, including negatives and qualifications.
        if any(token in text for token in ("监测数据", "在线数据", "传感器", "历史数据", "温度", "电流", "振动数据", "没有数据", "无数据", "只有纸质", "Excel")):
            req.available_data = text
        if any(token in text.upper() for token in ("MES", "ERP", "DCS", "SCADA")) or any(token in text for token in ("现有生产系统", "当前使用系统", "已有控制系统")):
            req.current_system = text
        if re.search(r"日产\s*\d+", text):
            req.site_facts["enterprise_scale"] = text
        if any(marker in text for marker in ("预算", "投资", "金额")) and not _is_pending_budget_statement(text):
            # Use the same semantic total extractor as the typed customer
            # ledger. Never treat the first amount in a multi-amount sentence
            # as the total budget: it may be a line item.
            budget_cap_cny = _budget_cap_from_text(text)
            if budget_cap_cny is not None:
                value = f"{budget_cap_cny / 10000:g}万元" if budget_cap_cny % 10000 == 0 else f"{budget_cap_cny}元"
                req.constraints = [item for item in req.constraints if not str(item).startswith("预算：")]
                req.constraints.append(f"预算：{value}")

        # Stale-goal cleanup: if the customer switches problem, an auto-filled default goal
        # from the previous problem must not linger, otherwise it contaminates the retrieval
        # query and can trip the Knowledge API domain guard.
        if req.problem and req.problem != original_problem:
            default_now = _ONTOLOGY_GOALS.get(req.problem)
            if default_now and req.goal in _ONTOLOGY_GOALS.values() and req.goal != default_now:
                req.goal = default_now
            # Retain the earlier complaint (bounded, newest first) instead of losing
            # it the moment the customer adds a second symptom.
            if original_problem and original_problem != req.problem:
                req.problem_history = [original_problem] + [
                    item for item in req.problem_history if item not in (original_problem, req.problem)]
                req.problem_history = req.problem_history[:4]

        req.missing_fields = self.missing_fields(req)
        req.conversation_summary = self._summary(req)
        return req

    @staticmethod
    def missing_fields(req: CustomerRequirement) -> list[str]:
        # Core fields are needed before a knowledge search. Optional context is
        # requested after retrieval when it would materially affect advice.
        labels = (("process_stage", "生产环节"), ("equipment", "设备类型"),
                  ("problem", "当前问题"), ("goal", "客户目标"))
        return [label for field, label in labels if not getattr(req, field)]

    @staticmethod
    def _summary(req: CustomerRequirement) -> str:
        parts = [value for value in (req.process_stage, req.equipment, req.problem, req.goal) if value]
        return "；".join(parts)


def _match_manual_operation_problem(text: str) -> dict[str, str] | None:
    candidates = []
    # Keep the manual signal attached to its local predicate. Combining terms
    # across clauses can incorrectly turn a separate manual task (for example,
    # blending) into the problem for an earlier transport clause.
    clauses = (part for part in re.split(r"[，,。；;！？!?]", text) if part.strip())
    for clause in clauses:
        if not any(signal in clause for signal in _MANUAL_MODE_SIGNALS):
            continue
        for pattern in _MANUAL_OPERATION_PROBLEMS:
            entities = [term for term in pattern["entities"] if term in clause]
            operations = [term for term in pattern["operations"] if term in clause]
            if entities and operations:
                # More specific entity/operation mentions win deterministic ties.
                score = max(map(len, entities)) + max(map(len, operations))
                candidates.append((score, pattern))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None
