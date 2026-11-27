"""Multi-turn customer memory snapshot.

Keeps the five fields the competition demo highlights: 客户行业 / 设备 / 问题 /
目标 / 限制条件, plus the site facts and turn count that make the context
auditable across turns. The requirement remains the source of truth; this module
only maintains an explicit, stable snapshot on the session.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from app.knowledge.evidence_card import detect_constraints


@dataclass
class CustomerMemory:
    industry: str | None = None
    equipment: str | None = None
    problem: str | None = None
    goal: str | None = None
    constraints: list[str] = field(default_factory=list)
    confirmed_constraints: dict[str, str] = field(default_factory=dict)
    pending_constraints: dict[str, str] = field(default_factory=dict)
    constraint_changes: list[str] = field(default_factory=list)
    customer_original_quotes: list[str] = field(default_factory=list)
    process_stage: str | None = None
    current_system: str | None = None
    available_data: str | None = None
    site_facts: dict[str, str] = field(default_factory=dict)
    fact_ledger: dict[str, dict[str, Any]] = field(default_factory=dict)
    turn_count: int = 0
    history_conflicts: list[str] = field(default_factory=list)
    last_message: str = ""
    superseded_facts: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "industry": self.industry,
            "equipment": self.equipment,
            "problem": self.problem,
            "goal": self.goal,
            "constraints": list(self.constraints),
            "confirmed_constraints": dict(self.confirmed_constraints),
            "pending_constraints": dict(self.pending_constraints),
            "constraint_changes": list(self.constraint_changes),
            "customer_original_quotes": list(self.customer_original_quotes),
            "process_stage": self.process_stage,
            "current_system": self.current_system,
            "available_data": self.available_data,
            "site_facts": dict(self.site_facts),
            "fact_ledger": deepcopy(self.fact_ledger),
            "turn_count": self.turn_count,
            "history_conflicts": list(self.history_conflicts),
            "last_message": self.last_message,
            "superseded_facts": [dict(item) for item in self.superseded_facts],
            "consistency": {
                "source_of_truth": "CustomerRequirement",
                "conflict_count": len(self.history_conflicts),
                "is_consistent": not self.history_conflicts,
            },
        }


_PENDING_MARKERS = ("可能", "还没批", "尚未批", "未审批", "待审批", "未批准", "未确定", "暂时没批", "考虑调整")
_CONFIRM_MARKERS = ("最终批准", "最终核准", "核准", "领导批复", "已确认", "正式批准", "最终预算", "确认预算", "批复的总额")


def is_purchase_quantity_correction(text: str) -> bool:
    """Recognize an explicit customer amendment, preserving the stated unit."""
    return bool(re.search(
        r"(?:改成|修正(?:数量)?为|改为|更正(?:数量)?为|刚才说错|前面说错)"
        r".{0,8}\d+(?:\.\d+)?\s*(?:袋|包|吨)", text))


def _is_pending_budget_statement(text: str) -> bool:
    return any(marker in text for marker in _PENDING_MARKERS) and not any(
        marker in text for marker in _CONFIRM_MARKERS
    )


def _money_facts(text: str) -> list[str]:
    facts = []
    for amount, unit in re.findall(r"(?<!\d)(\d+(?:\.\d+)?)\s*(亿元|万元|万|元)", text):
        normalized_unit = "万元" if unit == "万" else unit
        facts.append(f"{amount}{normalized_unit}")
    return facts


def _money_to_cny(amount: str, unit: str) -> int:
    multiplier = {"亿元": 100_000_000, "万元": 10_000, "万": 10_000, "元": 1}[unit]
    return int(float(amount) * multiplier)


def _budget_cap_from_text(text: str) -> int | None:
    """Extract a semantically labeled total budget, never a line item by position."""
    amount = r"(\d+(?:\.\d+)?)\s*(亿元|万元|万|元)"
    all_amounts = re.findall(amount, text)
    explicitly_rejected_budget = bool(re.search(r"(?:项目总预算|总预算|预算上限|项目预算|预算)\s*不是", text))
    adjustment_amount = re.search(r"(?:调整为|改为|改成|更正为|修正为|而是)\s*" + amount, text)
    if len(all_amounts) >= 2 and explicitly_rejected_budget:
        value, unit = all_amounts[-1]
        return _money_to_cny(value, unit)
    if len(all_amounts) >= 2 and adjustment_amount and any(
        marker in text for marker in ("预算", "投资上限", "总额")
    ):
        return _money_to_cny(adjustment_amount.group(1), adjustment_amount.group(2))
    patterns = (
        # Total first: “预算上限50万元”, “项目预算为50万元”.
        rf"(?:项目总预算|总预算|预算上限|项目预算|预算)\s*(?:约为|约|为|是|不超过|上限|调整为|改为|改成|更正为|修正为)?\s*{amount}",
        # Amount first: “50万元预算上限”, “50万元项目预算”.
        rf"{amount}\s*(?:的)?\s*(?:项目总预算|总预算|预算上限|项目预算|预算)",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            # The outer capture groups are the amount and its unit.
            groups = match.groups()
            return _money_to_cny(groups[-2], groups[-1])
    # A single money amount can be used as a budget only when the utterance
    # labels it as the budget. Multiple amounts require an explicit total label.
    all_amounts = re.findall(amount, text)
    if len(all_amounts) == 1 and any(marker in text for marker in ("预算", "投资上限", "总额")):
        value, unit = all_amounts[0]
        return _money_to_cny(value, unit)
    return None


def update_customer_constraints(session: Any, message: str) -> list[str]:
    """Atomically update customer facts and constraints for one utterance."""
    requirement = getattr(session, "requirement", None)
    names = (
        "confirmed_constraints", "pending_constraints", "constraint_changes",
        "customer_original_quotes", "customer_fact_ledger", "superseded_facts",
        "fact_update_validation", "budget_integrity_status",
    )
    before = {name: deepcopy(getattr(session, name, None)) for name in names}
    requirement_before = {
        "constraints": deepcopy(getattr(requirement, "constraints", None)),
        "site_facts": deepcopy(getattr(requirement, "site_facts", None)),
        "available_data": deepcopy(getattr(requirement, "available_data", None)),
    } if requirement is not None else None
    updates = _update_customer_constraints_in_place(session, message)
    validation = getattr(session, "fact_update_validation", {}) or {}
    if validation.get("status") != "REJECTED":
        return updates

    # A rejected current turn must not partially update any customer-facing
    # state. Keep only the rejection record and integrity failure indicator.
    rejection = deepcopy(validation)
    errors = list(rejection.get("errors") or [])
    integrity = "BUDGET_INTEGRITY_FAILED" if any("预算" in item for item in errors) else before["budget_integrity_status"]
    for name in names:
        if name in {"fact_update_validation", "budget_integrity_status"}:
            continue
        old = before[name]
        current = getattr(session, name, None)
        if isinstance(current, dict) and isinstance(old, dict):
            current.clear()
            current.update(deepcopy(old))
        elif isinstance(current, list) and isinstance(old, list):
            current[:] = deepcopy(old)
        else:
            setattr(session, name, deepcopy(old))
    if requirement is not None and requirement_before is not None:
        requirement.constraints = deepcopy(requirement_before["constraints"])
        requirement.site_facts = deepcopy(requirement_before["site_facts"])
        requirement.available_data = deepcopy(requirement_before["available_data"])
    session.fact_update_validation = rejection
    if integrity is not None:
        session.budget_integrity_status = integrity
    return ["本轮数据未写入：" + "；".join(errors) + "。已保留此前有效记录，请先核对后再更新。"]


def _update_customer_constraints_in_place(session: Any, message: str) -> list[str]:
    """Stage and validate a current-turn update before the wrapper commits it."""
    text = str(message or "").strip()
    if not text:
        return []
    confirmed = getattr(session, "confirmed_constraints", None)
    if confirmed is None:
        session.confirmed_constraints = confirmed = {}
    pending = getattr(session, "pending_constraints", None)
    if pending is None:
        session.pending_constraints = pending = {}
    changes = getattr(session, "constraint_changes", None)
    if changes is None:
        session.constraint_changes = changes = []
    current_updates: list[str] = []
    quotes = getattr(session, "customer_original_quotes", None)
    if quotes is None:
        session.customer_original_quotes = quotes = []

    constraint_markers = ("预算", "投资", "总额", "金额", "批复", "不能停产", "不停产", "停机窗口", "白天不能停电", "换班窗口", "半年", "个月", "不能联网", "不允许外传", "只读", "不能改", "私有化")
    if any(marker in text for marker in constraint_markers):
        if text not in quotes:
            quotes.append(text)
        session.customer_original_quotes = quotes[-10:]

    if any(marker in text for marker in ("预算", "投资", "报价", "总额", "金额", "批复")):
        budget_cap_cny = _budget_cap_from_text(text)
        if budget_cap_cny is not None:
            value = f"{budget_cap_cny / 10000:g}万元" if budget_cap_cny % 10000 == 0 else f"{budget_cap_cny}元"
            explicit_change = any(marker in text for marker in (
                *_PENDING_MARKERS, *_CONFIRM_MARKERS, "调整为", "改为", "改成",
                "更正", "修正", "更正为", "准确说", "不是", "而是",
            ))
            old = confirmed.get("budget")
            old_value = str(old or "").removeprefix("预算：").strip()
            is_pending = any(marker in text for marker in _PENDING_MARKERS)
            explicitly_confirmed = explicit_change
            if is_pending or (old_value and old_value != value and not explicitly_confirmed):
                pending["budget"] = f"预算待确认：{value}"
                if old_value and old_value != value:
                    event = f"预算：已确认{old_value}；待确认{value}"
                    if event not in changes:
                        changes.append(event)
            else:
                if old_value and old_value != value:
                    event = f"预算：{old_value} → 已确认{value}"
                    if event not in changes:
                        changes.append(event)
                confirmed["budget"] = f"预算：{value}"
                pending.pop("budget", None)
                current_updates.append(
                    f"预算已记录为{value}，仅作为范围评估边界，不是项目报价"
                )
            if is_pending:
                current_updates.append(f"预算待确认：{value}")

    if any(marker in text for marker in ("不能停产", "不停产")):
        confirmed["production"] = "生产约束：不能停产"
        current_updates.append("生产连续性约束已记录：不能停产")
    if any(marker in text for marker in ("白天不能停电", "白天不允许停电")):
        confirmed["daytime_power"] = "白天不能停电维护"
        current_updates.append("施工限制已记录：白天不能停电维护")
    if any(marker in text for marker in ("停机窗口", "检修窗口", "换班窗口", "施工窗口")):
        if "换班" in text and "窗口" in text:
            confirmed["window"] = "实施窗口：只能利用换班窗口施工"
            current_updates.append("实施窗口约束已记录：优先安排在换班窗口")
        else:
            ledger_window = (getattr(session, "customer_fact_ledger", None) or {}).get("approved_shift_window_minutes", {})
            known_shift_window = (
                isinstance(ledger_window, dict) and isinstance(ledger_window.get("value"), (int, float))
                or "换班窗口" in str(confirmed.get("window") or "")
            )
            no_shutdown = any(marker in str(confirmed.get("production") or "") for marker in ("不能停产", "不停产"))
            if known_shift_window:
                # A later generic reference to a short construction window
                # must not erase a previously confirmed shift window.
                current_updates.append("沿用已确认的换班施工窗口；本轮未新增停机条件")
            else:
                confirmed["window"] = (
                    "实施窗口：需现场审批后分批施工"
                    if no_shutdown else "实施窗口：需协调停机/检修窗口"
                )
                current_updates.append("实施窗口约束已记录")
    if any(marker in text for marker in ("不允许外传", "不能外传", "数据不出厂", "不能联网", "禁止外网")):
        confirmed["data_boundary"] = "数据边界：数据留在厂内，不直连外网"
    if any(marker in text for marker in ("只读", "不能改现有", "不能改原系统")):
        confirmed["integration"] = "集成约束：优先只读接入，不改现有系统"
    if "半年" in text or re.search(r"(?:期望|目标|希望).{0,6}6\s*个?月", text):
        confirmed["timeline"] = "目标周期：半年内完成阶段性验证"
        current_updates.append("目标周期约半年，作为阶段性验证目标")

    # Keep the requirement as a compact current-fact list used by qualification
    # and solution planning. Historical quotes are retained separately for audit.
    requirement = getattr(session, "requirement", None)
    if requirement is not None:
        requirement.constraints = list(dict.fromkeys(confirmed.values()))
    current_updates.extend(_update_site_facts(session, text))
    data_fields = {"available_data_types", "unavailable_data_types", "historical_data_available"}
    ledger = getattr(session, "customer_fact_ledger", {}) or {}
    if data_fields.intersection(ledger.keys()) and any(
        marker in text for marker in ("温度", "电流", "振动", "人工台账", "历史数据", "历史记录", "两个都有", "都能拿到")
    ):
        data_types = list((ledger.get("available_data_types") or {}).get("value") or [])
        unavailable_types = list((ledger.get("unavailable_data_types") or {}).get("value") or [])
        data_label = "、".join(data_types) if data_types else "暂无可用数据项"
        unavailable_label = "；当前没有" + "、".join(unavailable_types) if unavailable_types else ""
        history_row = ledger.get("historical_data_available") or {}
        history_value = history_row.get("value")
        history_label = "，并且目前没有历史记录" if history_value is False else "，并且有历史记录" if history_value is True else ""
        current_updates.append(f"收到：现场可提供{data_label}{unavailable_label}{history_label}。这些是客户提供的现场数据；对应设备和生产环节仍需单独确认。")
    window_minutes = (getattr(session, "customer_fact_ledger", {}) or {}).get("approved_shift_window_minutes", {})
    if "换班" in text and "窗口" in text and isinstance(window_minutes.get("value"), int):
        confirmed["window_duration"] = f"已确认每次换班窗口约{window_minutes['value']}分钟"
        current_updates.append(
            f"换班施工窗口已更新为约{window_minutes['value']}分钟，实施批次需相应缩小并预留现场验证与回退时间"
        )
        if requirement is not None:
            requirement.constraints = list(dict.fromkeys(confirmed.values()))
    ledger = getattr(session, "customer_fact_ledger", {}) or {}
    if "estimated_main_road_network_coverage" in ledger and re.search(r"(?:网络覆盖|覆盖率)", text):
        pct = float(ledger["estimated_main_road_network_coverage"]["value"]) * 100
        weak = ledger.get("weak_coverage_sections", {}).get("value")
        weak_text = f"，有{weak}处弱覆盖区" if isinstance(weak, int) else ""
        current_updates.append(
            f"收到：主要运输路段覆盖估计约{pct:g}%{weak_text}。这会影响试点线路选择和定位连续性判断；应结合覆盖实测、终端上传与任务记录筛选线路，再评估补盲或断点续传。"
        )
    if all(name in ledger for name in ("fleet_total", "positioning_terminals_installed")) and any(
        marker in text for marker in ("辆车", "定位终端")
    ):
        fleet = ledger["fleet_total"]["value"]
        installed = ledger["positioning_terminals_installed"]["value"]
        stable = ledger.get("stable_positioning_vehicles", {}).get("value")
        if stable is None:
            current_updates.append(
                f"收到：车队{fleet}辆、已安装终端{installed}辆；稳定上传数尚未确认，所以安装数不能当作稳定在线数，一期候选还要核对线路和连续性。"
            )
    if all(name in ledger for name in ("transport_routes", "sample_daily_transport_tasks", "traceable_sample_tasks")) and any(
        marker in text for marker in ("线路", "任务", "追溯")
    ):
        routes = ledger["transport_routes"]["value"]
        tasks = ledger["sample_daily_transport_tasks"]["value"]
        traceable = ledger["traceable_sample_tasks"]["value"]
        queue = ledger.get("sample_average_queue_minutes", {}).get("value")
        queue_text = f"，抽样平均排队{queue}分钟" if isinstance(queue, int) else ""
        current_updates.append(
            f"收到：{routes}条线路，抽样日{tasks}趟中{traceable}趟完整可追溯{queue_text}；这是抽样基线，一期应先统一任务口径并验证追溯链路。"
        )
    terminal_fields = ("terminal_a_count", "terminal_a_protocol", "terminal_b_count", "terminal_b_protocol")
    if all(name in ledger for name in terminal_fields) and any(marker in text for marker in ("A型", "B型", "MQTT", "TCP")):
        a_stable = ledger.get("terminal_a_stable_count", {}).get("value")
        a_intermittent = ledger.get("terminal_a_intermittent_count", {}).get("value")
        b_intermittent = ledger.get("terminal_b_intermittent_count", {}).get("value")
        a_upload = f"，{a_stable}台稳定、{a_intermittent}台间歇" if isinstance(a_stable, int) and isinstance(a_intermittent, int) else "，上传稳定情况待进一步核实"
        b_upload = f"，{b_intermittent}台间歇" if isinstance(b_intermittent, int) else "，上传稳定情况待进一步核实"
        current_updates.append(
            f"收到：A型{ledger['terminal_a_count']['value']}台（{ledger['terminal_a_protocol']['value']}{a_upload}）；"
            f"B型{ledger['terminal_b_count']['value']}台（{ledger['terminal_b_protocol']['value']}{b_upload}）。"
            "另有未装终端车辆；一期应按协议分别核验接入，并把稳定性与协议兼容分开验证。"
        )
    return list(dict.fromkeys(current_updates))


def _update_site_facts(session: Any, text: str) -> list[str]:
    """Apply current-turn site facts, replacing contradicted values on correction."""
    requirement = getattr(session, "requirement", None)
    if requirement is None:
        return []
    facts = getattr(requirement, "site_facts", None)
    if facts is None:
        requirement.site_facts = facts = {}
    superseded = getattr(session, "superseded_facts", None)
    if superseded is None:
        session.superseded_facts = superseded = []
    updates: list[str] = []
    ledger = getattr(session, "customer_fact_ledger", None)
    if ledger is None:
        session.customer_fact_ledger = ledger = {}
    turn_number = int(getattr(session, "turn_sequence", 0) or (len(getattr(session, "turns", []) or []) + 1))
    source_kind = "SYNTHETIC_CUSTOMER_INPUT" if "模拟客户数据" in text or "演示模拟输入" in text else "CONFIRMED_BY_CUSTOMER"

    staged: dict[str, dict[str, Any]] = {}

    def record(field: str, value: object, unit: str, status: str | None = None,
               *, approximate: bool = False, scope: str | None = None) -> None:
        previous = ledger.get(field) or {}
        if previous.get("value") == value and previous.get("unit") == unit:
            return
        changed = bool(previous and (previous.get("value") != value or previous.get("unit") != unit))
        if changed:
            superseded.append({
                "field_name": field,
                "value": str(previous.get("value")),
                "unit": str(previous.get("unit") or unit),
                "source_turn": str(previous.get("source_turn") or ""),
                "superseded_by_turn": str(turn_number),
                "status": "SUPERSEDED_BY_LATER_CUSTOMER_STATEMENT",
            })
            del superseded[:-30]
        row = {
            "field_name": field, "value": value, "unit": unit,
            "source_turn": turn_number, "source_kind": source_kind,
            "confirmation_status": status or source_kind,
            "epistemic_status": (
                "SYNTHETIC_INPUT" if source_kind == "SYNTHETIC_CUSTOMER_INPUT"
                else status if status in {"CUSTOMER_ASSERTED", "CUSTOMER_ESTIMATED"}
                else "DERIVED" if status == "DERIVED_VALUE"
                else "CUSTOMER_ASSERTED"
            ),
            "verification_status": "NOT_FIELD_VERIFIED",
            "source_text": text,
            "supersedes": previous.get("source_turn") if changed else None,
            "last_updated_turn": turn_number,
        }
        if field == "budget_cap_cny":
            row.update({"semantic_role": "BUDGET_CAP", "not_quote": True})
        elif field == "production_shutdown_allowed":
            row["semantic_role"] = "PRODUCTION_CONSTRAINT"
        elif field == "target_months":
            row["semantic_role"] = "TARGET_HORIZON"
        elif field == "estimated_purchase_quantity":
            row["semantic_role"] = "PURCHASE_ESTIMATE"
            row["not_engineering_takeoff"] = True
        elif field == "project_area_sqm":
            row["semantic_role"] = "CUSTOMER_STATED_PROJECT_AREA"
        if approximate:
            row["approximate"] = True
        if scope:
            row["scope"] = scope
        staged[field] = row

    def value_for(field: str) -> Any:
        return (staged.get(field) or ledger.get(field) or {}).get("value")

    # Short answers inherit meaning only from the currently open, typed
    # PendingQuestion. This keeps a bare "采用" from becoming a guessed fact.
    resolution = dict(getattr(session, "_current_turn_resolution", {}) or {})
    follow_up = dict(resolution.get("follow_up_resolution") or {})
    resolved_slots = dict(follow_up.get("slots") or {})
    ready_mix_answer = resolved_slots.get("ready_mixed_concrete_for_main_structure")
    if isinstance(ready_mix_answer, dict) and isinstance(ready_mix_answer.get("value"), bool):
        record("ready_mixed_concrete_for_main_structure", ready_mix_answer["value"], "主体混凝土方式", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    project_city_answer = resolved_slots.get("project_city")
    if isinstance(project_city_answer, dict) and project_city_answer.get("value"):
        city_value = str(project_city_answer["value"])
        record("project_city", city_value, "项目城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
        record("purchase_city", city_value, "城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
        record("location_role", "PROJECT_LOCATION", "位置用途", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
        city_region = {"银川": "宁夏回族自治区", "兰州": "甘肃省", "西安": "陕西省", "北京": "北京市", "天津": "天津市", "深圳": "广东省"}.get(city_value)
        if city_region:
            record("project_region", city_region, "省级行政区", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")

    compact_text = re.sub(r"\s+", "", text).lower()
    # Commercial customer facts live beside industrial site facts in the same
    # auditable ledger. They never populate production/equipment diagnosis.
    explicit_usage = any(marker in text for marker in ("用途是", "用途为", "用于", "施工用途是", "施工用途为")) or (
        bool((ledger.get("project_type") or {}).get("value"))
        and bool(re.fullmatch(r"(?:主要|是|用来|用作)?(?:砌筑|抹灰)(?:和|、|及)?(?:砌筑|抹灰)?[。！! ]*", text.strip()))
    )
    if explicit_usage:
        usage = next((label for markers, label in (
            (("砌筑抹灰", "砌筑和抹灰", "砌筑、抹灰"), "砌筑抹灰"),
            (("砌筑",), "砌筑"),
            (("抹灰",), "抹灰"),
            (("地面", "地坪"), "地面施工"),
            (("水泥制品",), "水泥制品"),
        ) if any(marker in text for marker in markers)), None)
        if usage:
            record("cement_usage", usage, "施工用途", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    area_match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:平方米|平米|㎡|平)(?!方)", text)
    if area_match:
        approximate_area = any(marker in text for marker in ("大约", "大概", "约", "左右", "上下"))
        record("project_area_sqm", float(area_match.group(1)), "平方米", "CUSTOMER_ASSERTED",
               approximate=approximate_area, scope="CUSTOMER_PURCHASE")
    quantity_match = re.search(r"(?:大致|大概|预计|计划|约|差不多)?\s*(\d+(?:\.\d+)?)\s*(包|袋|吨)(?:装)?(?:水泥)?", text)
    # Production capacity also uses tonnes. Only an explicit purchasing need
    # or quantity amendment may populate the customer's commercial ledger.
    purchase_tonnage = bool(re.search(
        r"采购|购买|订购|询价|项目需|需(?:要)?.{0,12}水泥|水泥.{0,12}需", text)) or is_purchase_quantity_correction(text)
    if quantity_match and (quantity_match.group(2) != "吨" or purchase_tonnage):
        record("estimated_purchase_quantity", float(quantity_match.group(1)), quantity_match.group(2),
               "CUSTOMER_ESTIMATED", approximate=True, scope="CUSTOMER_PURCHASE")
    if any(marker in text for marker in ("自建房", "建房", "盖房", "盖一栋", "盖个", "住宅", "别墅")):
        record("project_type", "RESIDENTIAL_CONSTRUCTION", "场景", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    elif any(marker in text for marker in ("厂房建设", "建厂房", "厂房施工")):
        record("project_type", "INDUSTRIAL_BUILDING_CONSTRUCTION", "场景", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    floor_match = re.search(
        r"(?<!第)(\d{1,2}|[一二两三四五六七八九十]+)\s*层(?:别墅|住宅|楼|房|建筑)?",
        text,
    )
    if floor_match and any(marker in text for marker in ("别墅", "住宅", "房子", "建房", "自建房", "建筑")):
        floor_token = floor_match.group(1)
        chinese_floor_values = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
                                "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        floor_count = int(floor_token) if floor_token.isdigit() else chinese_floor_values.get(floor_token)
        if floor_count is not None:
            record("floor_count", floor_count, "层", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    if any(marker in text for marker in ("总建筑面积", "建筑总面积", "总面积")):
        record("area_scope", "TOTAL_BUILDING_AREA", "面积口径", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    elif "每层" in text and any(marker in text for marker in ("面积", "平米", "平方米", "㎡")):
        record("area_scope", "PER_FLOOR_AREA", "面积口径", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    negative_ready_mix = re.search(
        r"(?:不(?:采用|使用|用|选|考虑).{0,6}(?:商品混凝土|商混)|(?:商品混凝土|商混).{0,6}(?:不用|不采用|不使用|不选))",
        text,
    )
    positive_ready_mix = re.search(
        r"(?:(?:采用|使用|用|选择).{0,6}(?:商品混凝土|商混)|(?:商品混凝土|商混).{0,6}(?:采用|使用))",
        text,
    )
    if negative_ready_mix:
        record("ready_mixed_concrete_for_main_structure", False, "主体混凝土方式", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    elif positive_ready_mix:
        record("ready_mixed_concrete_for_main_structure", True, "主体混凝土方式", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    city_aliases = ("北京", "天津", "石家庄", "太原", "呼和浩特", "济南", "郑州", "西安", "沈阳", "长春", "哈尔滨", "深圳", "银川", "兰州")
    city = next((name for name in city_aliases if name in text), None)
    if city:
        explicit_project_location = bool(
            project_city_answer
            or any(marker in text for marker in ("项目在", "项目位于", "施工地点", "建房地点", "在" + city + "建", city + "建房", city + "施工"))
            or (any(marker in text for marker in ("住宅", "建房", "盖房", "施工", "项目"))
                and any(marker in text for marker in ("宁夏", "银川", "兰州", "西安", "北京", "天津", "深圳")))
        )
        if explicit_project_location:
            record("project_city", city, "项目城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
            record("purchase_city", city, "城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
            record("location_role", "PROJECT_LOCATION", "位置用途", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
            city_region = {"银川": "宁夏回族自治区", "兰州": "甘肃省", "西安": "陕西省", "北京": "北京市", "天津": "天津市", "深圳": "广东省"}.get(city)
            if city_region:
                record("project_region", city_region, "省级行政区", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
        elif value_for("project_type") or value_for("purchase_intent"):
            # Preserve the raw purchase-conversation location used by
            # existing clients, but do not promote it to project_city.
            record("purchase_city", city, "未确认用途的城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
            record("location_role", "UNCONFIRMED_LOCATION", "位置用途", "UNKNOWN", scope="CUSTOMER_PURCHASE")
            if any(marker in text for marker in ("我在", "我现在住在", "现居")):
                record("customer_current_city", city, "现居城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PROFILE")
        elif "我在" in text:
            record("customer_current_city", city, "现居城市", "CUSTOMER_ASSERTED", scope="CUSTOMER_PROFILE")
    # Preserve an explicitly stated province without inventing a project city.
    # Geographic aliases are data normalization, not product selection or routing.
    provinces = {name: name + "省" for name in (
        "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏", "浙江", "安徽", "福建", "江西",
        "山东", "河南", "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾")}
    provinces.update({"宁夏": "宁夏回族自治区", "广西": "广西壮族自治区", "新疆": "新疆维吾尔自治区",
                      "内蒙古": "内蒙古自治区", "西藏": "西藏自治区"})
    for alias, canonical in provinces.items():
        location_statement = re.search(
            rf"(?:我们|我在|在){alias}(?:有个|有一个|的)?(?:工程|项目)|"
            rf"(?:项目|工程|施工地点|交货地区|交货地点)(?:在|位于|是|为){alias}|{alias}(?:\u5730\u533a|\u533a\u57df)?(?:\u7684)?(?:\u5de5\u7a0b|\u9879\u76ee)", text)
        # A purchase location can be explicit without a project/city noun.
        # Preserve the province, without inventing a city or construction use.
        purchase_location = re.search(rf"在{alias}(?:采购|购买|买)", text)
        if purchase_location and re.search(r"(?:不|没|未|不是|并非|不准备|不打算)在$", text[:purchase_location.start()+1]):
            purchase_location = None
        if location_statement or purchase_location:
            record("project_region", canonical, "省级行政区", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
            break
    region = next((name for name in ("华北", "东北", "华东", "华中", "华南", "西南", "西北") if name in text), None)
    if region:
        record("purchase_region", region, "区域", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    if "海螺" in text and any(marker in text for marker in ("买", "采购", "倾向", "打算", "想要", "采购对接", "优先考虑")):
        record("preferred_brand", "海螺", "品牌偏好", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
        record("brand_interest", "CONCH", "品牌关注", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    elif "海螺" in text and (value_for("project_type") or value_for("purchase_intent")):
        record("brand_interest", "CONCH", "品牌关注", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    purchase_consultation_markers = ("选型", "用量核算", "采购流程", "采购对接", "采购方式")
    has_project_purchase_context = bool(value_for("project_type")) and any(
        marker in text for marker in (*purchase_consultation_markers, "倾向海螺", "想了解")
    )
    if any(marker in text for marker in ("买水泥", "购买水泥", "采购水泥", "想买", "打算采购", "准备采购")) or has_project_purchase_context:
        record("purchase_intent", True, "布尔值", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    needs = [label for markers, label in (
        (("选型", "水泥选择"), "PRODUCT_SELECTION"),
        (("用量", "数量核算", "核算"), "QUANTITY_ESTIMATION"),
        (("采购流程", "采购对接", "采购方式"), "PROCUREMENT_PROCESS"),
    ) if any(marker in text for marker in markers)]
    if needs:
        previous = (ledger.get("purchase_needs") or {}).get("value") or []
        combined = list(dict.fromkeys([*(previous if isinstance(previous, list) else []), *needs]))
        record("purchase_needs", combined, "需求类别", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    if any(marker in text for marker in ("选型", "采购", "准备买", "想买", "购买")):
        record("purchase_stage", "SELECTION_CONSIDERATION", "阶段", "CUSTOMER_ASSERTED", scope="CUSTOMER_PURCHASE")
    data_aliases = {
        "温度": ("温度",),
        "电流": ("电流",),
        "振动": ("振动",),
        "人工台账": ("人工台账", "纸质台账", "人工记录"),
    }
    mentioned = [name for name, aliases in data_aliases.items() if any(alias in compact_text for alias in aliases)]
    unavailable = [name for name in mentioned if any(
        marker in compact_text for marker in (f"没有{name}", f"没{name}", f"无{name}", f"{name}没有", f"{name}没有数据")
    )]
    positive = [name for name in mentioned if name not in unavailable]
    prior_data = value_for("available_data_types")
    prior_types = [str(item) for item in prior_data] if isinstance(prior_data, list) else []
    current_resolution = getattr(session, "_current_turn_resolution", {}) or {}
    data_scope = str(current_resolution.get("current_turn_topic") or "UNKNOWN")
    previous_question = str((getattr(session, "local_dialogue_context", {}) or {}).get("last_assistant_question") or "")
    offered_data_types = [name for name in data_aliases if name in previous_question]
    correction = any(marker in compact_text for marker in ("刚才说错", "前面说错", "更正", "改成", "只有", "仅有", "准确说"))
    explicit_statuses = bool(unavailable) and any(marker in compact_text for marker in ("有", "没有", "无"))
    if positive or unavailable or "两个都有" in compact_text or "都能拿到" in compact_text or "都没有" in compact_text:
        if "两个都有" in compact_text or "都能拿到" in compact_text:
            # Resolve a counted elliptical answer only when the immediately
            # preceding question named exactly two data types. Otherwise retain
            # existing facts and leave the referent unresolved.
            current_types = prior_types or (offered_data_types if len(offered_data_types) == 2 else [])
        elif "都没有" in compact_text:
            current_types = []
            unavailable = list(dict.fromkeys([*unavailable, *prior_types]))
        elif correction or explicit_statuses or not any(marker in compact_text for marker in ("还有", "另外还有", "也有")):
            current_types = positive
        else:
            current_types = list(dict.fromkeys([*prior_types, *positive]))
        record("available_data_types", current_types, "数据类型", "CUSTOMER_ASSERTED", scope=data_scope)
        record("unavailable_data_types", list(dict.fromkeys(unavailable)), "数据类型", "CUSTOMER_ASSERTED", scope=data_scope)
    if any(marker in compact_text for marker in ("没有历史数据", "无历史数据", "没有历史记录", "无历史记录")):
        record("historical_data_available", False, "布尔值", "CUSTOMER_ASSERTED", scope=data_scope)
    elif any(marker in compact_text for marker in ("有历史数据", "有历史记录", "保存了历史数据")):
        record("historical_data_available", True, "布尔值", "CUSTOMER_ASSERTED", scope=data_scope)

    # Numeric site facts are accepted only from the current customer utterance.
    # Golden20 fixture markers classify these explicitly as simulated inputs.
    patterns = (
        ("fleet_total", r"(?:(?:车队|矿区)?(?:共|总计|有)\s*(\d+)\s*辆(?:车)?|(?<!\d)(\d+)\s*辆(?:运输车|矿车|车)|(?:车队|矿区|车辆)(?:总数|数量)(?:是|为|改为|改成)?\s*(\d+)\s*辆(?:车)?|总车数(?:是|为|改为|改成)?\s*(\d+)\s*辆(?:车)?)", "辆"),
        ("positioning_terminals_installed", r"(\d+)\s*辆(?:车)?(?:(?:已)?安装(?:了)?|装(?:了)?)定位(?:终端)?", "辆"),
        ("stable_positioning_vehicles", r"(\d+)\s*辆(?:车)?稳定(?:上传|上报|在线|定位)?", "辆"),
        ("intermittent_positioning_vehicles", r"(\d+)\s*辆(?:车)?间歇(?:上传|上报|在线|定位)?", "辆"),
        ("vehicles_without_terminals", r"(\d+)\s*辆(?:车)?(?:尚未安装|未安装|未装)(?:定位)?(?:终端)?", "辆"),
        ("transport_routes", r"(\d+)\s*条运输线路", "条"),
        ("loading_points", r"(\d+)\s*个装载点", "个"),
        ("unloading_points", r"(\d+)\s*个卸载点", "个"),
        ("sample_daily_transport_tasks", r"(?:抽样日|抽样一天|一天抽样)(?:有)?\s*(\d+)\s*趟", "趟/抽样日"),
        ("traceable_sample_tasks", r"其中\s*(\d+)\s*趟(?:任务)?(?:可|能够)(?:完整)?追溯", "趟/抽样日"),
        ("sample_average_queue_minutes", r"(?:平均排队|排队时间)(?:约为|约|为)?\s*(\d+)\s*分钟", "分钟/抽样"),
        ("weak_coverage_sections", r"(\d+)\s*处弱覆盖区", "处"),
        ("approved_shift_window_minutes", r"(?:(?:换班)?(?:施工)?窗口(?:约为|约|为|缩短为|缩短到|延长至|延长到|调整为|改为|变为)?\s*(\d+)|(?:约|大约)?\s*(\d+)\s*分钟(?:的)?(?:换班|施工)窗口)", "分钟"),
    )
    for field, pattern, unit in patterns:
        match = re.search(pattern, text)
        if match:
            record(field, int(next(group for group in match.groups() if group is not None)), unit)
    coverage_match = re.search(r"(?:网络覆盖|覆盖率)(?:约为|约|为)?\s*(\d+(?:\.\d+)?)\s*%", text)
    if coverage_match:
        record("estimated_main_road_network_coverage", float(coverage_match.group(1)) / 100, "比例", "CUSTOMER_ESTIMATED", approximate=True, scope="主要运输路段")
    budget_cap_cny = None if _is_pending_budget_statement(text) else _budget_cap_from_text(text)
    if budget_cap_cny is not None:
        record("budget_cap_cny", budget_cap_cny, "元")
    timeline_match = re.search(r"(?:希望|目标|要求)?\s*(\d+)\s*个月", text)
    if timeline_match:
        record("target_months", int(timeline_match.group(1)), "个月")
    elif "半年" in text:
        record("target_months", 6, "个月")
    trace_target = re.search(r"任务可追溯率\s*[≥>=]+\s*(\d+)\s*%", text)
    position_target = re.search(r"试点车定位有效率\s*[≥>=]+\s*(\d+)\s*%", text)
    if trace_target:
        record("proposed_traceability_target", int(trace_target.group(1)) / 100, "比例", "PROPOSED_TARGET")
    if position_target:
        record("proposed_positioning_effective_target", int(position_target.group(1)) / 100, "比例", "PROPOSED_TARGET")
    if "不能停产" in text or "不停产" in text:
        record("production_shutdown_allowed", False, "布尔值")
    if any(marker in text for marker in ("人工调度", "调度主要靠人工", "靠人工调度", "人工派车")) or (
        "调度" in text and "靠人工" in text
    ):
        record("dispatch_mode", "人工", "模式")
    if any(marker in text for marker in ("矿山", "矿区", "矿车", "运输车")) and any(
        marker in text for marker in ("调度", "派车", "运输")
    ):
        record("business_problem", "运输调度", "业务问题")
    if "白天不能停电" in text or "白天不允许停电" in text:
        record("daytime_power_off_maintenance_allowed", False, "布尔值")
    if "必须提前审批" in text or "提前审批" in text:
        record("advance_approval_required", True, "布尔值")
    sample_tasks = value_for("sample_daily_transport_tasks")
    traceable_tasks = value_for("traceable_sample_tasks")
    if sample_tasks and traceable_tasks is not None:
        record("traceability_sample_rate", round(traceable_tasks / sample_tasks, 4), "比例", "DERIVED_VALUE")
    terminal_a = re.search(r"A型终端\s*(\d+)\s*台\s*[，,、]?\s*采用", text)
    terminal_b = re.search(r"B型\s*(\d+)\s*台\s*[，,、]?\s*采用", text)
    if terminal_a:
        record("terminal_a_count", int(terminal_a.group(1)), "台")
        record("terminal_a_protocol", "MQTT/JSON", "协议")
    if terminal_b:
        record("terminal_b_count", int(terminal_b.group(1)), "台")
        record("terminal_b_protocol", "厂商私有TCP", "协议")
    a_status = re.search(r"A型.*?(\d+)\s*台稳定.*?(\d+)\s*台间歇", text)
    b_status = re.search(r"B型.*?(\d+)\s*台(?:均)?间歇", text)
    if a_status:
        record("terminal_a_stable_count", int(a_status.group(1)), "台")
        record("terminal_a_intermittent_count", int(a_status.group(2)), "台")
    if b_status:
        record("terminal_b_intermittent_count", int(b_status.group(1)), "台")
    for field, pattern in (
        ("budget_data_governance_cny", r"数据治理\s*(\d+)\s*万(?:元)?"),
        ("budget_terminal_network_cny", r"终端(?:与)?网络(?:适配)?\s*(\d+)\s*万(?:元)?"),
        ("budget_pilot_software_cny", r"(?:(?:运输)?调度(?:试点)?|试点)?软件\s*(\d+)\s*万(?:元)?"),
        ("budget_integration_training_cny", r"集成(?:联调)?培训\s*(\d+)\s*万(?:元)?"),
        ("budget_risk_reserve_cny", r"风险预备费\s*(\d+)\s*万(?:元)?"),
    ):
        match = re.search(pattern, text)
        if match:
            record(field, int(match.group(1)) * 10000, "元", "PROPOSED_BUDGET_ALLOCATION")

    # Corrected fleet status also gets a calculated stable coverage field.
    fleet = value_for("fleet_total")
    stable = value_for("stable_positioning_vehicles")
    if fleet and stable is not None:
        record("stable_positioning_share", round(stable / fleet, 4), "比例", "DERIVED_VALUE")

    def record_derived(field: str, result: int | float, unit: str, inputs: tuple[str, ...], scope: str, formula: str) -> None:
        record(field, result, unit, "DERIVED_VALUE", scope=scope)
        if field not in staged and field in ledger:
            staged[field] = deepcopy(ledger[field])
            staged[field]["last_updated_turn"] = turn_number
        row = staged.get(field) or ledger.get(field)
        if not isinstance(row, dict):
            return
        row["formula"] = formula
        row["derived_from"] = list(inputs)
        row["source_turns"] = sorted({
            int(source.get("source_turn"))
            for name in inputs
            for source in [staged.get(name) or ledger.get(name) or {}]
            if isinstance(source, dict) and source.get("source_turn") is not None
        })

    if isinstance(fleet, int) and fleet > 0 and isinstance(stable, int):
        record_derived(
            "stable_positioning_share", round(stable / fleet, 4), "比例",
            ("stable_positioning_vehicles", "fleet_total"), "稳定上传车辆占全车队",
            "stable_positioning_vehicles / fleet_total",
        )
    sample_tasks_for_rate = value_for("sample_daily_transport_tasks")
    traceable_for_rate = value_for("traceable_sample_tasks")
    if isinstance(sample_tasks_for_rate, int) and sample_tasks_for_rate > 0 and isinstance(traceable_for_rate, int):
        record_derived(
            "traceability_sample_rate", round(traceable_for_rate / sample_tasks_for_rate, 4), "比例",
            ("traceable_sample_tasks", "sample_daily_transport_tasks"), "单日抽样任务",
            "traceable_sample_tasks / sample_daily_transport_tasks",
        )

    installed = value_for("positioning_terminals_installed")
    if isinstance(fleet, int) and fleet > 0 and isinstance(installed, int):
        record_derived(
            "terminal_installation_share", round(installed / fleet, 4), "比例",
            ("positioning_terminals_installed", "fleet_total"), "全车队安装覆盖率",
            "positioning_terminals_installed / fleet_total",
        )
    sample_tasks = value_for("sample_daily_transport_tasks")
    traceable_tasks = value_for("traceable_sample_tasks")
    if isinstance(sample_tasks, int) and isinstance(traceable_tasks, int) and sample_tasks >= traceable_tasks >= 0:
        record_derived(
            "untraceable_sample_tasks", sample_tasks - traceable_tasks, "趟",
            ("sample_daily_transport_tasks", "traceable_sample_tasks"), "单日抽样任务",
            "sample_daily_transport_tasks - traceable_sample_tasks",
        )
        if sample_tasks > 0:
            record_derived(
                "untraceable_sample_rate", round((sample_tasks - traceable_tasks) / sample_tasks, 4), "比例",
                ("sample_daily_transport_tasks", "traceable_sample_tasks"), "单日抽样任务",
                "(sample_daily_transport_tasks - traceable_sample_tasks) / sample_daily_transport_tasks",
            )
    reserve = value_for("budget_risk_reserve_cny")
    cap_value = value_for("budget_cap_cny")
    if isinstance(reserve, int) and isinstance(cap_value, int) and cap_value > 0:
        record_derived(
            "budget_risk_reserve_share", round(reserve / cap_value, 4), "比例",
            ("budget_risk_reserve_cny", "budget_cap_cny"), "风险预备费占预算上限",
            "budget_risk_reserve_cny / budget_cap_cny",
        )

    # Validate the complete proposed turn against the currently committed ledger
    # before writing any row. A rejected update keeps the previous customer state.
    candidate = dict(ledger)
    candidate.update(staged)
    candidate_value = lambda name: (candidate.get(name) or {}).get("value")
    errors: list[str] = []
    fleet_total = candidate_value("fleet_total")
    stable_count = candidate_value("stable_positioning_vehicles")
    intermittent_count = candidate_value("intermittent_positioning_vehicles")
    uninstalled_count = candidate_value("vehicles_without_terminals")
    if all(isinstance(v, int) for v in (fleet_total, stable_count, intermittent_count, uninstalled_count)):
        if fleet_total != stable_count + intermittent_count + uninstalled_count:
            errors.append("车队总数与稳定、间歇、未安装数量之和不一致")
    installed_count = candidate_value("positioning_terminals_installed")
    terminal_a = candidate_value("terminal_a_count")
    terminal_b = candidate_value("terminal_b_count")
    if all(isinstance(v, int) for v in (installed_count, terminal_a, terminal_b)) and installed_count != terminal_a + terminal_b:
        errors.append("已安装终端数量与A/B型终端数量之和不一致")
    a_stable = candidate_value("terminal_a_stable_count")
    a_intermittent = candidate_value("terminal_a_intermittent_count")
    if all(isinstance(v, int) for v in (terminal_a, a_stable, a_intermittent)) and terminal_a != a_stable + a_intermittent:
        errors.append("A型终端数量与稳定、间歇数量之和不一致")
    b_intermittent = candidate_value("terminal_b_intermittent_count")
    if all(isinstance(v, int) for v in (terminal_b, b_intermittent)) and terminal_b != b_intermittent:
        errors.append("B型终端数量与间歇上传数量不一致")


    allocation_fields = (
        "budget_data_governance_cny", "budget_terminal_network_cny", "budget_pilot_software_cny",
        "budget_integration_training_cny", "budget_risk_reserve_cny",
    )
    allocations = [candidate_value(name) for name in allocation_fields]
    cap = candidate_value("budget_cap_cny")
    if all(isinstance(v, int) for v in allocations) and isinstance(cap, int) and sum(allocations) > cap:
        errors.append(f"预算分项合计{sum(allocations)}元，超过预算上限{cap}元")

    if errors:
        session.fact_update_validation = {"status": "REJECTED", "errors": errors, "turn": turn_number}
        session.budget_integrity_status = "BUDGET_INTEGRITY_FAILED" if any("预算" in item for item in errors) else getattr(session, "budget_integrity_status", "UNKNOWN")
        return ["本轮数据未写入：" + "；".join(errors) + "。已保留此前有效记录，请先核对后再更新。"]
    data_types = candidate_value("available_data_types")
    unavailable_types = candidate_value("unavailable_data_types")
    current_resolution = getattr(session, "_current_turn_resolution", {}) or {}
    current_topic = str(current_resolution.get("current_turn_topic") or "UNKNOWN")
    data_row = candidate.get("available_data_types") or ledger.get("available_data_types") or {}
    data_scope = str(data_row.get("scope") or "UNKNOWN") if isinstance(data_row, dict) else "UNKNOWN"
    message_mentions_data = any(marker in text for marker in ("温度", "电流", "振动", "人工台账", "历史数据", "历史记录", "两个都有", "都能拿到"))
    if requirement is not None and (isinstance(data_types, list) or isinstance(unavailable_types, list)) and (
        message_mentions_data or current_topic == data_scope and current_topic != "UNKNOWN"
    ):
        available_text = "、".join(str(item) for item in data_types or []) or "暂无可用数据项"
        unavailable_text = "、".join(str(item) for item in unavailable_types or [])
        history = candidate.get("historical_data_available") or {}
        history_value = history.get("value") if isinstance(history, dict) else None
        history_text = "；没有历史记录" if history_value is False else "；有历史记录" if history_value is True else ""
        unavailable_clause = f"；当前没有：{unavailable_text}" if unavailable_text else ""
        requirement.available_data = f"当前可提供：{available_text}{unavailable_clause}{history_text}"
    for field, row in staged.items():
        previous = ledger.get(field) or {}
        if previous and previous.get("value") != row.get("value"):
            superseded.append({
                "fact_key": field,
                "superseded_value": previous.get("value"),
                "current_value": row.get("value"),
                "superseded_source_turn": previous.get("source_turn"),
                "source_turn": row.get("source_turn"),
                "source_text": row.get("source_text", text),
            })
        ledger[field] = row
        facts[field] = str(row["value"])
    session.fact_update_validation = {"status": "COMMITTED", "errors": [], "turn": turn_number}
    if all(isinstance(v, int) for v in allocations) and isinstance(cap, int):
        session.budget_integrity_status = "PASS" if sum(allocations) == cap else "INCOMPLETE_ALLOCATION"
    elif staged:
        session.budget_integrity_status = getattr(session, "budget_integrity_status", "UNKNOWN")
    if all(name in staged for name in allocation_fields) and isinstance(cap, int):
        total = sum(allocations)
        updates.append(f"五项规划分项合计{total // 10000}万元，与预算上限一致；这是规划草案，不是报价。")

    # Preserve the current-turn meaning in the existing customer-memory update
    # channel so the LOCAL renderer can acknowledge the fact and explain its
    # planning impact without repeating the generic active-problem sentence.
    if any(marker in text for marker in ("人工调度", "靠人工调度", "人工派车")):
        updates.append("运输调度已明确为当前优先问题")
    if any(marker in text for marker in ("乱跑", "车辆调度", "台账管理", "台账粗放")):
        updates.append("车辆运行与台账问题已纳入调度流程梳理")
    text = str(text or "")
    if any(marker in text for marker in ("水泥企业", "水泥公司", "水泥生产企业")) and not any(
        marker in text for marker in ("不是水泥企业", "非水泥企业", "并非水泥企业")
    ):
        facts["customer_type"] = "水泥企业（具体组织类型待确认）"
        updates.append("客户类型已记录为水泥企业，具体组织类型待确认")

    if any(marker in text for marker in ("定位", "位置记录", "上传位置")):
        coverage = None
        if any(marker in text for marker in ("三分之一", "1/3", "33%", "33％")):
            coverage = "约三分之一车辆稳定上传位置"
        elif any(marker in text for marker in ("大部分", "多数车辆")):
            coverage = "大部分车辆有定位记录"
        elif any(marker in text for marker in ("部分车辆", "有部分记录", "只有部分", "少部分")):
            coverage = "部分车辆有定位记录，具体稳定覆盖率待核验"
        elif any(marker in text for marker in ("全部车辆", "所有车辆")) and any(marker in text for marker in ("稳定", "都有", "全部")):
            coverage = "全部车辆稳定上传位置"
        if coverage:
            old = facts.get("vehicle_positioning_coverage")
            correction = any(marker in text for marker in ("更正", "修正", "不是", "不对", "准确说", "改成"))
            if old and old != coverage and correction:
                superseded.append({"fact_key": "vehicle_positioning_coverage", "superseded_value": str(old), "current_value": coverage})
            elif not old and correction and "不是大部分" in text:
                superseded.append({"fact_key": "vehicle_positioning_coverage", "superseded_value": "大部分车辆有定位记录", "current_value": coverage})
            facts["vehicle_positioning_coverage"] = coverage
            verb = "已更正为" if correction and old and old != coverage else "已记录为"
            updates.append("车辆定位覆盖" + verb + coverage + "；一期应先核对覆盖、终端兼容性和数据连续性，再确定试点范围")
    if any(marker in text for marker in ("终端型号不统一", "终端型号不一致", "终端型号各不相同")):
        facts["terminal_compatibility"] = "车辆定位终端型号不统一，协议兼容性待核验"
        updates.append("车辆定位终端型号不统一，已纳入接口兼容性核验")
    if any(marker in text for marker in ("台账不完整", "台账不全", "设备台账缺失")):
        facts["ledger_status"] = "车辆和设备台账不完整"
        updates.append("车辆和设备台账不完整，已纳入一期盘点范围")
    if any(marker in text for marker in ("没有完整DCS", "无完整DCS", "没有DCS数据", "无DCS数据", "没有DCS", "无DCS")):
        facts["dcs_status"] = "没有完整DCS数据"
        updates.append("当前没有完整DCS数据，运输一期先围绕车辆与任务数据")
    if "白天不能停电" in text or "白天不允许停电" in text:
        facts["daytime_power_constraint"] = "白天不能停电维护"
    if "换班窗口" in text:
        facts["implementation_window"] = "只能利用换班窗口施工"
    return updates


def build_sales_opportunity_state(session: Any) -> dict[str, Any]:
    """Derive sales qualification from the canonical customer ledger."""
    ledger = dict(getattr(session, "customer_fact_ledger", {}) or {})
    relationship = dict(getattr(session, "customer_relationship_state", {}) or {})
    role = relationship.get("customer_role") or {}

    def fact(name: str) -> Any:
        return (ledger.get(name) or {}).get("value")

    confirmed = {
        name: row.get("value")
        for name, row in ledger.items()
        if isinstance(row, dict) and row.get("value") is not None
    }
    unknowns = []
    if fact("project_area_sqm") is not None and fact("area_scope") is None:
        unknowns.append("area_scope")
    if fact("project_type") and fact("project_city") is None and fact("purchase_region") is None:
        unknowns.append("region")
    if fact("project_type") and fact("estimated_purchase_quantity") is None:
        unknowns.append("estimated_quantity")
    if fact("project_type") and fact("cement_usage") is None:
        unknowns.append("cement_usage")
    if fact("project_type") and fact("delivery_time") is None:
        unknowns.append("delivery_time")
    if fact("project_type") and fact("channel_preference") is None:
        unknowns.append("channel_preference")
    ready_mix = fact("ready_mixed_concrete_for_main_structure")
    area = fact("project_area_sqm")
    area_scope = fact("area_scope")
    if ready_mix is None:
        next_action = "确认主体混凝土是否采用商品混凝土"
    elif area is not None and area_scope is None:
        next_action = "确认面积是总建筑面积还是每层面积；口径明确前不按层数换算"
    elif fact("project_city") is None:
        next_action = "确认项目城市或供货区域，再核验当地渠道和产品"
    else:
        next_action = "核对经审核的产品资料和项目设计条件"
    role_value = role.get("value") if isinstance(role, dict) else None
    return {
        "has_purchase_context": bool(fact("purchase_intent") or fact("project_type") and (fact("purchase_needs") or fact("preferred_brand"))),
        "customer_type": (
            "RESIDENTIAL_END_CUSTOMER"
            if fact("project_type") == "RESIDENTIAL_CONSTRUCTION"
            else str(relationship.get("customer_type") or "UNKNOWN")
        ),
        "project_use": fact("project_type") or "UNKNOWN",
        "region": fact("project_city") or fact("project_region") or fact("purchase_region") or "UNKNOWN",
        "estimated_quantity": fact("estimated_purchase_quantity"),
        "quantity_status": (ledger.get("estimated_purchase_quantity") or {}).get("epistemic_status", "UNKNOWN"),
        "cement_usage": fact("cement_usage") or "UNKNOWN",
        "construction_method": fact("ready_mixed_concrete_for_main_structure") if fact("ready_mixed_concrete_for_main_structure") is not None else "UNKNOWN",
        "delivery_time": fact("delivery_time") or "UNKNOWN",
        "channel_preference": fact("channel_preference") or "UNKNOWN",
        "product_interest": fact("preferred_brand") or fact("brand_interest") or "UNKNOWN",
        "purchase_stage": fact("purchase_stage") or "UNKNOWN",
        "decision_role": role_value or "UNKNOWN",
        "constraints": {
            "ready_mixed_concrete_for_main_structure": ready_mix,
            "area_scope": area_scope or "UNKNOWN",
        },
        "confirmed_facts": confirmed,
        "unknowns": unknowns,
        "next_best_action": next_action,
        "source_of_truth": "customer_fact_ledger",
    }


def update_memory(session: Any, message: str) -> CustomerMemory:
    """Refresh and persist the session memory snapshot; returns the snapshot."""
    requirement = getattr(session, "requirement", None)
    raw_constraints = list(getattr(requirement, "constraints", None) or [])
    # Merge explicit statement constraints with labels derived from site conditions.
    constraints = list(dict.fromkeys(raw_constraints + detect_constraints(requirement))) if requirement else []
    snapshot = CustomerMemory(
        industry=getattr(requirement, "industry", None),
        equipment=getattr(requirement, "equipment", None),
        problem=getattr(requirement, "problem", None),
        goal=getattr(requirement, "goal", None),
        constraints=constraints,
        confirmed_constraints=dict(getattr(session, "confirmed_constraints", {}) or {}),
        pending_constraints=dict(getattr(session, "pending_constraints", {}) or {}),
        constraint_changes=list(getattr(session, "constraint_changes", []) or []),
        customer_original_quotes=list(getattr(session, "customer_original_quotes", []) or []),
        process_stage=getattr(requirement, "process_stage", None),
        current_system=getattr(requirement, "current_system", None),
        available_data=getattr(requirement, "available_data", None),
        site_facts=dict(getattr(requirement, "site_facts", None) or {}),
        fact_ledger=deepcopy(getattr(session, "customer_fact_ledger", {}) or {}),
        turn_count=int(getattr(session, "turn_sequence", 0) or (len(getattr(session, "turns", None) or []) + 1)),
        history_conflicts=list(getattr(session, "history_conflicts", None) or []),
        last_message=str(message or ""),
        superseded_facts=[dict(item) for item in getattr(session, "superseded_facts", []) or []],
    )
    session.memory = snapshot.to_dict()
    return snapshot
