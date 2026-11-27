"""Customer feedback learning loop (Phase 5C OS, module 6).

Records question / agent_answer / customer_response / accepted /
modified_solution / human_feedback as JSONL. This is knowledge-asset iteration,
not model training: nothing is fed back into a model automatically.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STORE_DIR = Path(__file__).resolve().parents[2] / "runtime" / "feedback"
FEEDBACK_FILE = STORE_DIR / "feedback.jsonl"


@dataclass
class FeedbackRecord:
    question: str
    agent_answer: str
    customer_response: str = ""
    accepted: bool | None = None
    modified_solution: str | None = None
    human_feedback: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "agent_answer": self.agent_answer,
            "customer_response": self.customer_response,
            "accepted": self.accepted,
            "modified_solution": self.modified_solution,
            "human_feedback": self.human_feedback,
            "created_at": self.created_at,
        }


class FeedbackStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or FEEDBACK_FILE

    def record(self, record: FeedbackRecord) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return self.path

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows

    def summarize(self) -> dict[str, Any]:
        rows = self.load()
        accepted = sum(1 for row in rows if row.get("accepted") is True)
        rejected = sum(1 for row in rows if row.get("accepted") is False)
        modified = [row.get("modified_solution") for row in rows if row.get("modified_solution")]
        negative = [row.get("human_feedback") for row in rows if row.get("human_feedback")]
        return {
            "total": len(rows),
            "accepted": accepted,
            "rejected": rejected,
            "modified_solutions": modified[:10],
            "human_feedback": negative[:10],
            "suggested_asset_updates": [
                "检查被拒绝回答对应的方案卡/案例卡字段是否缺失",
                "把客户改写的方案命名回写为方案卡别名（人工确认后）",
                "把反复出现的异议加入 FAQ 资产",
            ] if rows else [],
        }


FEEDBACK_STORE = FeedbackStore()
