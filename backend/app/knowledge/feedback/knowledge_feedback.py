"""Sales knowledge feedback loop -> knowledge-asset candidates (Phase 6, task 1).

Records every finished sales conversation as a knowledge candidate:
accepted_case / failed_case / modified_case. It NEVER mutates a model and NEVER
changes the Decision Policy; it only produces candidate assets for human review.

Fields: conversation_id / customer_question / customer_profile / agent_solution /
customer_response / human_modified_solution / accept_status / failure_reason /
knowledge_update_type.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STORE_DIR = Path(__file__).resolve().parents[3] / "runtime" / "knowledge_feedback"
RECORDS_FILE = STORE_DIR / "feedback_records.jsonl"

ACCEPTED = "accepted_case"
FAILED = "failed_case"
MODIFIED = "modified_case"

UPDATE_TYPES = (
    "constraint_update",     # 客户补充了限制条件（如不能停产、无DCS）
    "solution_update",       # 客户改写了方案范围或命名
    "case_candidate",        # 形成新的行业案例候选
    "faq_candidate",         # 反复出现的问题，建议加入 FAQ
    "data_requirement_update",  # 客户说明所需数据缺失
)


@dataclass
class KnowledgeFeedbackRecord:
    conversation_id: str
    customer_question: str
    customer_profile: dict[str, Any] = field(default_factory=dict)
    agent_solution: list[str] = field(default_factory=list)
    customer_response: str = ""
    human_modified_solution: list[str] = field(default_factory=list)
    accept_status: str = ACCEPTED
    failure_reason: str = ""
    knowledge_update_type: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "customer_question": self.customer_question,
            "customer_profile": self.customer_profile,
            "agent_solution": list(self.agent_solution),
            "customer_response": self.customer_response,
            "human_modified_solution": list(self.human_modified_solution),
            "accept_status": self.accept_status,
            "failure_reason": self.failure_reason,
            "knowledge_update_type": self.knowledge_update_type,
            "created_at": self.created_at,
        }


def classify(*, customer_response: str = "", human_modified_solution: Any = (), failure_reason: str = "") -> tuple[str, str, str]:
    """Return (accept_status, knowledge_update_type, note)."""
    modified = [str(x) for x in (human_modified_solution or []) if x]
    if failure_reason:
        return FAILED, "case_candidate", "记录失败原因，形成改进候选"
    if modified:
        return MODIFIED, "solution_update", "以人工修改后的方案为准，形成方案候选"
    text = str(customer_response or "")
    if any(marker in text for marker in ("不能停产", "没有DCS", "无DCS", "没有数据", "预算")):
        return ACCEPTED, "constraint_update", "客户补充了实施约束"
    if any(marker in text for marker in ("数据", "接口", "台账")):
        return ACCEPTED, "data_requirement_update", "客户补充了数据条件"
    if any(marker in text for marker in ("怎么", "为什么", "区别", "保证")):
        return ACCEPTED, "faq_candidate", "问题可能反复出现，建议加入 FAQ"
    return ACCEPTED, "case_candidate", "形成行业案例候选"


class KnowledgeFeedbackRecorder:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or RECORDS_FILE

    def record(
        self,
        *,
        conversation_id: str,
        customer_question: str,
        customer_profile: dict[str, Any] | None = None,
        agent_solution: Any = (),
        customer_response: str = "",
        human_modified_solution: Any = (),
        accept_status: str | None = None,
        failure_reason: str = "",
        knowledge_update_type: str | None = None,
    ) -> KnowledgeFeedbackRecord:
        status, update_type, _note = classify(
            customer_response=customer_response,
            human_modified_solution=human_modified_solution,
            failure_reason=failure_reason,
        )
        record = KnowledgeFeedbackRecord(
            conversation_id=conversation_id,
            customer_question=customer_question,
            customer_profile=dict(customer_profile or {}),
            agent_solution=[str(x) for x in (agent_solution or [])],
            customer_response=customer_response,
            human_modified_solution=[str(x) for x in (human_modified_solution or [])],
            accept_status=accept_status or status,
            failure_reason=failure_reason,
            knowledge_update_type=knowledge_update_type or update_type,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        return rows

    def candidates(self, update_type: str | None = None) -> list[dict[str, Any]]:
        rows = self.load()
        if update_type:
            rows = [row for row in rows if row.get("knowledge_update_type") == update_type]
        return [
            {
                "source_conversation": row.get("conversation_id"),
                "update_type": row.get("knowledge_update_type"),
                "accept_status": row.get("accept_status"),
                "question": row.get("customer_question"),
                "proposed_change": (
                    row.get("human_modified_solution")
                    or row.get("customer_response")
                    or row.get("failure_reason")
                ),
                "applies_to": "方案卡 / 案例卡 / FAQ（需人工确认后写入，不自动生效）",
            }
            for row in rows
        ]

    def summary(self) -> dict[str, Any]:
        rows = self.load()
        return {
            "total": len(rows),
            "accepted": sum(1 for row in rows if row.get("accept_status") == ACCEPTED),
            "modified": sum(1 for row in rows if row.get("accept_status") == MODIFIED),
            "failed": sum(1 for row in rows if row.get("accept_status") == FAILED),
            "by_update_type": {
                update_type: sum(1 for row in rows if row.get("knowledge_update_type") == update_type)
                for update_type in UPDATE_TYPES
            },
            "auto_mutation": False,
            "note": "只形成知识资产候选；不修改模型，不改变 Decision Policy。",
        }
