"""Bounded, auditable local business execution for cement sales tasks.

Customer facts remain in the existing Session/Customer Fact Ledger. This module
persists only sales tasks, RFQ artifacts, tool execution records and demo
opportunities.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from app.agent.db_isolation import assert_store_isolated, validate_isolated_db_target


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskStatus(str, Enum):
    NEW = "NEW"
    DISCOVERING = "DISCOVERING"
    NEEDS_INFORMATION = "NEEDS_INFORMATION"
    DRAFT_READY = "DRAFT_READY"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    CONFIRMED = "CONFIRMED"
    OPPORTUNITY_SAVED = "OPPORTUNITY_SAVED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class ToolPermission(str, Enum):
    READ_ONLY = "READ_ONLY"
    LOCAL_DRAFT_WRITE = "LOCAL_DRAFT_WRITE"
    CUSTOMER_CONFIRMATION_REQUIRED = "CUSTOMER_CONFIRMATION_REQUIRED"
    EXTERNAL_SIDE_EFFECT = "EXTERNAL_SIDE_EFFECT"


@dataclass(frozen=True)
class ActionProposal:
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason_code: str = ""
    planner: str = "DETERMINISTIC_FALLBACK"


@dataclass(frozen=True)
class ActionResult:
    status: str
    output: dict[str, Any]
    artifact_id: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    permission: ToolPermission
    required_arguments: tuple[str, ...]
    handler: Callable[..., ActionResult]


class SalesAgentStore:
    """SQLite business-artifact store with session scoping and idempotent writes."""

    def __init__(self, path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parents[2] / "runtime" / "sales_agent_demo.sqlite3"
        isolated_path = validate_isolated_db_target()
        self.path = Path(path or os.getenv("SALES_AGENT_DB_PATH") or default_path)
        if isolated_path is not None and self.path.resolve() != isolated_path:
            raise RuntimeError("Store.path does not match SALES_AGENT_DB_PATH")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        if isolated_path is not None:
            assert_store_isolated(self)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        return db

    def _init_db(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    task_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, goal_type TEXT NOT NULL,
                    goal_description TEXT NOT NULL, status TEXT NOT NULL, current_step TEXT,
                    step_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, last_error TEXT, artifact_ids_json TEXT NOT NULL DEFAULT '[]',
                    idempotency_key TEXT NOT NULL UNIQUE, planner TEXT NOT NULL DEFAULT 'DETERMINISTIC_FALLBACK'
                );
                CREATE TABLE IF NOT EXISTS tool_execution_records (
                    run_id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES agent_tasks(task_id),
                    step_id TEXT NOT NULL, tool_name TEXT NOT NULL, input_summary TEXT NOT NULL,
                    output_summary TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL, error_code TEXT, artifact_id TEXT,
                    UNIQUE(task_id, step_id)
                );
                CREATE TABLE IF NOT EXISTS rfq_drafts (
                    rfq_id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE REFERENCES agent_tasks(task_id),
                    session_id TEXT NOT NULL, version INTEGER NOT NULL, draft_status TEXT NOT NULL,
                    data_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sales_opportunities (
                    opportunity_id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE REFERENCES agent_tasks(task_id),
                    rfq_id TEXT NOT NULL UNIQUE REFERENCES rfq_drafts(rfq_id), session_id TEXT NOT NULL,
                    data_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)

    def create_or_resume_task(self, session_id: str, goal_description: str, idempotency_key: str) -> dict[str, Any]:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM agent_tasks WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if row:
                if row["session_id"] != session_id:
                    raise PermissionError("TASK_SESSION_MISMATCH")
                db.execute("COMMIT")
                return dict(row)
            now, task_id = _now(), "task_" + uuid.uuid4().hex[:16]
            db.execute("""INSERT INTO agent_tasks
                (task_id,session_id,goal_type,goal_description,status,created_at,updated_at,idempotency_key)
                VALUES(?,?,?,?,?,?,?,?)""",
                (task_id, session_id, "PREPARE_CEMENT_RFQ", goal_description[:160], TaskStatus.NEW.value,
                 now, now, idempotency_key))
            row = db.execute("SELECT * FROM agent_tasks WHERE task_id=?", (task_id,)).fetchone()
            db.execute("COMMIT")
            return dict(row)
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def task(self, task_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM agent_tasks WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone()
        return self._task_row(row)

    @staticmethod
    def _task_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if not row:
            return None
        item = dict(row)
        item["artifact_ids"] = json.loads(item.pop("artifact_ids_json", "[]"))
        return item

    def update_task(self, task_id: str, session_id: str, *, status: TaskStatus | None = None,
                    current_step: str | None = None, planner: str | None = None,
                    last_error: str | None = None, artifact_id: str | None = None,
                    increment_step: bool = False) -> dict[str, Any]:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM agent_tasks WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone()
            if not row:
                raise KeyError("TASK_NOT_FOUND")
            if status and status.value != row["status"]:
                transitions = {
                    "NEW": {"DISCOVERING", "CANCELLED", "FAILED"},
                    "DISCOVERING": {"NEEDS_INFORMATION", "DRAFT_READY", "CANCELLED", "FAILED"},
                    "NEEDS_INFORMATION": {"DISCOVERING", "DRAFT_READY", "CANCELLED", "FAILED"},
                    "DRAFT_READY": {"NEEDS_INFORMATION", "AWAITING_CONFIRMATION", "CONFIRMED", "CANCELLED", "FAILED"},
                    "AWAITING_CONFIRMATION": {"CONFIRMED", "CANCELLED", "FAILED"},
                    "CONFIRMED": {"OPPORTUNITY_SAVED"},
                    "OPPORTUNITY_SAVED": set(), "CANCELLED": set(), "FAILED": {"DISCOVERING", "FAILED"},
                }
                if status.value not in transitions.get(row["status"], set()):
                    raise ValueError("INVALID_TASK_STATE_TRANSITION")
            artifacts = json.loads(row["artifact_ids_json"] or "[]")
            if artifact_id and artifact_id not in artifacts:
                artifacts.append(artifact_id)
            db.execute("""UPDATE agent_tasks SET status=?,current_step=?,planner=?,last_error=?,
                artifact_ids_json=?,step_count=step_count+?,updated_at=? WHERE task_id=?""",
                (status.value if status else row["status"], current_step if current_step is not None else row["current_step"],
                 planner or row["planner"], last_error, json.dumps(artifacts), int(increment_step), _now(), task_id))
            updated = db.execute("SELECT * FROM agent_tasks WHERE task_id=?", (task_id,)).fetchone()
            db.execute("COMMIT")
            return self._task_row(updated) or {}
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def claim_rfq_execution(self, task_id: str, session_id: str) -> bool:
        """Atomically claim one RFQ execution for a task across threads/processes."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM agent_tasks WHERE task_id=? AND session_id=?",
                             (task_id, session_id)).fetchone()
            if not row:
                raise KeyError("TASK_NOT_FOUND")
            if row["status"] not in {TaskStatus.NEW.value, TaskStatus.FAILED.value}:
                db.execute("ROLLBACK")
                return False
            db.execute("UPDATE agent_tasks SET status=?, updated_at=? WHERE task_id=?",
                       (TaskStatus.DISCOVERING.value, _now(), task_id))
            db.execute("COMMIT")
            return True
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def record_tool(self, task_id: str, tool_name: str, input_summary: dict[str, Any],
                    result: ActionResult, step_number: int, started_at: str) -> dict[str, Any]:
        run_id, finished = "run_" + uuid.uuid4().hex[:16], _now()
        step_id = f"step-{step_number}-{tool_name}"
        output_summary: dict[str, Any] = {}
        for key, value in result.output.items():
            if key == "draft_record" and isinstance(value, dict):
                output_summary[key] = {name: value.get(name) for name in ("rfq_id", "version", "draft_status")}
            elif key == "evidence" and isinstance(value, dict):
                sources = value.get("sources") or []
                output_summary[key] = {
                    "retrieval_executed": bool(value.get("retrieval_executed")),
                    "retrieval_query": str(value.get("retrieval_query") or "")[:300],
                    "evidence_retrieved_count": int(value.get("evidence_retrieved_count") or len(sources)),
                    "source_ids": [str(row.get("document_id") or row.get("source_id") or "")[:120]
                                   for row in sources[:8] if isinstance(row, dict)],
                }
            elif isinstance(value, (str, int, float, bool)) or value is None:
                output_summary[key] = value if not isinstance(value, str) else value[:240]
            elif isinstance(value, list):
                output_summary[key] = value[:6]
            elif isinstance(value, dict):
                output_summary[key] = {str(name)[:48]: item for name, item in list(value.items())[:12]
                                       if isinstance(item, (str, int, float, bool)) or item is None}
        with self._connect() as db:
            db.execute("""INSERT INTO tool_execution_records VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                       (run_id, task_id, step_id, tool_name, json.dumps(input_summary, ensure_ascii=False),
                        json.dumps(output_summary, ensure_ascii=False, default=str), result.status,
                        started_at, finished, result.error_code, result.artifact_id))
        return {"run_id": run_id, "task_id": task_id, "step_id": step_id, "tool_name": tool_name,
                "input_summary": input_summary, "output_summary": output_summary, "status": result.status,
                "started_at": started_at, "finished_at": finished, "error_code": result.error_code,
                "artifact_id": result.artifact_id}

    def events(self, task_id: str, session_id: str) -> list[dict[str, Any]] | None:
        if not self.task(task_id, session_id):
            return None
        with self._connect() as db:
            rows = db.execute("SELECT * FROM tool_execution_records WHERE task_id=? ORDER BY started_at,step_id", (task_id,)).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            for key in ("input_summary", "output_summary"):
                item[key] = json.loads(item[key])
            output.append(item)
        return output

    def create_draft(self, task_id: str, session_id: str, data: dict[str, Any]) -> dict[str, Any]:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM rfq_drafts WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone()
            if existing:
                db.execute("COMMIT")
                return self._draft_row(existing)
            if not db.execute("SELECT 1 FROM agent_tasks WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone():
                raise KeyError("TASK_NOT_FOUND")
            now, rfq_id = _now(), "rfq_" + uuid.uuid4().hex[:16]
            data["rfq_id"] = rfq_id
            data["version"] = 1
            draft_status = str(data.get("draft_status") or "DRAFT_READY")
            db.execute("INSERT INTO rfq_drafts VALUES(?,?,?,?,?,?,?,?)",
                       (rfq_id, task_id, session_id, 1, draft_status, json.dumps(data, ensure_ascii=False), now, now))
            row = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=?", (rfq_id,)).fetchone()
            task_status = TaskStatus.NEEDS_INFORMATION if draft_status == "DRAFT_PENDING_INFO" else TaskStatus.DRAFT_READY
            db.execute("UPDATE agent_tasks SET status=?,updated_at=? WHERE task_id=?",
                       (task_status.value, now, task_id))
            db.execute("COMMIT")
            return self._draft_row(row)
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    @staticmethod
    def _draft_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if not row:
            return None
        item = dict(row)
        item["draft"] = json.loads(item.pop("data_json"))
        return item

    def get_draft(self, rfq_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=? AND session_id=?", (rfq_id, session_id)).fetchone()
        return self._draft_row(row)

    def draft_for_task(self, task_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM rfq_drafts WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone()
        return self._draft_row(row)

    def update_draft(self, rfq_id: str, session_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        allowed_updates = {
            "region", "application", "ready_mixed_concrete", "cement_usage",
            "estimated_quantity", "quantity_unit", "delivery_preferences",
        }
        if not isinstance(updates, dict) or not updates or set(updates) - allowed_updates:
            raise ValueError("INVALID_DRAFT_UPDATES")
        if "estimated_quantity" in updates and (
            isinstance(updates["estimated_quantity"], bool)
            or not isinstance(updates["estimated_quantity"], (int, float))
            or updates["estimated_quantity"] <= 0
        ):
            raise ValueError("INVALID_ESTIMATED_QUANTITY")
        if "quantity_unit" in updates and (not isinstance(updates["quantity_unit"], str)
                                              or not updates["quantity_unit"].strip()):
            raise ValueError("INVALID_QUANTITY_UNIT")
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=? AND session_id=?", (rfq_id, session_id)).fetchone()
            if not row:
                raise KeyError("RFQ_NOT_FOUND")
            draft = json.loads(row["data_json"])
            provenance = draft.setdefault("field_provenance", {})
            for key, value in updates.items():
                if key in allowed_updates:
                    draft[key] = value
                    provenance[key] = "CUSTOMER_ESTIMATED" if key == "estimated_quantity" else "CUSTOMER_ASSERTED"
            missing = list(draft.get("missing_information") or [])
            if updates.get("application") not in (None, "UNKNOWN") and "application" in missing:
                missing.remove("application")
            if updates.get("cement_usage") not in (None, "UNKNOWN"):
                missing = [name for name in missing if name not in {"cement_usage", "specific_cement_usage"}]
            if updates.get("estimated_quantity") not in (None, "UNKNOWN") and "estimated_quantity" in missing:
                missing.remove("estimated_quantity")
            draft["missing_information"] = missing
            draft["draft_status"] = (
                "DRAFT_PENDING_INFO"
                if {"cement_usage", "specific_cement_usage"} & set(missing)
                else "DRAFT_READY"
            )
            now, version = _now(), int(row["version"]) + 1
            draft["version"] = version
            db.execute("UPDATE rfq_drafts SET version=?,draft_status=?,data_json=?,updated_at=? WHERE rfq_id=?",
                       (version, draft["draft_status"], json.dumps(draft, ensure_ascii=False), now, rfq_id))
            task_status = TaskStatus.NEEDS_INFORMATION if draft["draft_status"] == "DRAFT_PENDING_INFO" else TaskStatus.DRAFT_READY
            db.execute("UPDATE agent_tasks SET status=?,updated_at=? WHERE task_id=?",
                       (task_status.value, now, row["task_id"]))
            updated = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=?", (rfq_id,)).fetchone()
            db.execute("COMMIT")
            return self._draft_row(updated) or {}
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def confirm_draft(self, rfq_id: str, session_id: str) -> dict[str, Any]:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=? AND session_id=?", (rfq_id, session_id)).fetchone()
            if not row:
                db.execute("ROLLBACK")
                raise KeyError("RFQ_NOT_FOUND")
            if row["draft_status"] not in {"DRAFT_READY", "AWAITING_CONFIRMATION", "CONFIRMED"}:
                db.execute("ROLLBACK")
                raise ValueError("INVALID_DRAFT_STATE")
            now = _now()
            draft_data = json.loads(row["data_json"])
            draft_data["draft_status"] = "CONFIRMED"
            db.execute("UPDATE rfq_drafts SET draft_status='CONFIRMED',data_json=?,updated_at=? WHERE rfq_id=?",
                       (json.dumps(draft_data, ensure_ascii=False), now, rfq_id))
            db.execute("UPDATE agent_tasks SET status=?,updated_at=? WHERE task_id=?",
                       (TaskStatus.CONFIRMED.value, now, row["task_id"]))
            updated = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=?", (rfq_id,)).fetchone()
            db.execute("COMMIT")
        return self._draft_row(updated) or {}

    def save_opportunity(self, rfq_id: str, session_id: str) -> dict[str, Any]:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            draft_row = db.execute("SELECT * FROM rfq_drafts WHERE rfq_id=? AND session_id=?", (rfq_id, session_id)).fetchone()
            if not draft_row:
                raise KeyError("RFQ_NOT_FOUND")
            if draft_row["draft_status"] != "CONFIRMED":
                raise PermissionError("CUSTOMER_CONFIRMATION_REQUIRED")
            existing = db.execute("SELECT * FROM sales_opportunities WHERE rfq_id=? AND session_id=?", (rfq_id, session_id)).fetchone()
            if existing:
                db.execute("COMMIT")
                return self._opportunity_row(existing)
            opportunity_id, now = "opp_" + uuid.uuid4().hex[:16], _now()
            draft = json.loads(draft_row["data_json"])
            db.execute("INSERT INTO sales_opportunities VALUES(?,?,?,?,?,?)",
                       (opportunity_id, draft_row["task_id"], rfq_id, session_id, json.dumps(draft, ensure_ascii=False), now))
            db.execute("UPDATE agent_tasks SET status=?,updated_at=? WHERE task_id=?",
                       (TaskStatus.OPPORTUNITY_SAVED.value, now, draft_row["task_id"]))
            row = db.execute("SELECT * FROM sales_opportunities WHERE opportunity_id=?", (opportunity_id,)).fetchone()
            db.execute("COMMIT")
            return self._opportunity_row(row) or {}
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    @staticmethod
    def _opportunity_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if not row:
            return None
        item = dict(row)
        item["data"] = json.loads(item.pop("data_json"))
        return item

    def get_opportunity(self, opportunity_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM sales_opportunities WHERE opportunity_id=? AND session_id=?", (opportunity_id, session_id)).fetchone()
        return self._opportunity_row(row)

    def opportunity_for_task(self, task_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM sales_opportunities WHERE task_id=? AND session_id=?", (task_id, session_id)).fetchone()
        return self._opportunity_row(row)

    def latest_task_for_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM agent_tasks WHERE session_id=? ORDER BY updated_at DESC LIMIT 1", (session_id,)).fetchone()
        return self._task_row(row)

    def cancel_task(self, task_id: str, session_id: str) -> dict[str, Any]:
        task = self.task(task_id, session_id)
        if not task:
            raise KeyError("TASK_NOT_FOUND")
        if task["status"] in {TaskStatus.CONFIRMED.value, TaskStatus.OPPORTUNITY_SAVED.value}:
            raise ValueError("TASK_ALREADY_CONFIRMED")
        return self.update_task(task_id, session_id, status=TaskStatus.CANCELLED, current_step="cancelled_by_customer")


class SalesAgentOrchestrator:
    """Single-agent, bounded action loop. All model proposals pass registry validation."""

    def __init__(self, store: SalesAgentStore | None = None, *, max_steps: int = 5,
                 total_timeout_seconds: float = 20.0) -> None:
        self._store = store
        self.max_steps = max(1, min(int(max_steps), 5))
        self.total_timeout_seconds = max(1.0, min(float(total_timeout_seconds), 60.0))
        self.tool_registry: dict[str, ToolDefinition] = {}
        self.read_only_registry: dict[str, ToolDefinition] = {}

    def execute_read_only_tool(self, name: str, arguments: dict[str, Any]) -> ActionResult:
        definition = self.read_only_registry.get(name)
        if definition is None:
            return ActionResult("FAILED", {}, error_code="TOOL_NOT_REGISTERED")
        if definition.permission != ToolPermission.READ_ONLY:
            return ActionResult("FAILED", {}, error_code="READ_ONLY_REQUIRED")
        if not isinstance(arguments, dict) or set(arguments) != set(definition.required_arguments):
            return ActionResult("FAILED", {}, error_code="INVALID_TOOL_ARGUMENTS")
        if name in {"web_search", "knowledge_search"} and (not isinstance(arguments.get("query"), str)
                or not arguments["query"].strip() or len(arguments["query"]) > 300):
            return ActionResult("FAILED", {}, error_code="INVALID_TOOL_ARGUMENTS")
        return definition.handler(**arguments)

    def execute_registered_tool(self, name: str, session_id: str, arguments: dict[str, Any], *,
                                customer_confirmed: bool = False) -> ActionResult:
        """Execute a registered business action and persist its real result.

        This entry point is used by the customer-facing RFQ API as well as the
        autonomous loop. Session ownership is resolved by the store before any
        write, and confirmation-only tools require an explicit API-verified
        confirmation signal.
        """
        definitions = self._business_tool_definitions(session_id, customer_confirmed)
        self.tool_registry.update(definitions)
        definition = definitions.get(name)
        if definition is None:
            return ActionResult("FAILED", {}, error_code="TOOL_NOT_REGISTERED")
        if not isinstance(arguments, dict):
            return ActionResult("FAILED", {}, error_code="INVALID_TOOL_ARGUMENTS")
        if not set(definition.required_arguments).issubset(arguments):
            return ActionResult("FAILED", {}, error_code="MISSING_TOOL_ARGUMENT")
        allowed_arguments = {
            "get_rfq_draft": {"rfq_id"},
            "update_rfq_draft": {"rfq_id", "updates"},
            "confirm_rfq_draft": {"rfq_id"},
            "save_sales_opportunity": {"rfq_id"},
            "read_sales_opportunity": {"opportunity_id"},
            "cancel_sales_task": {"task_id"},
        }.get(name, set())
        if set(arguments) - allowed_arguments:
            return ActionResult("FAILED", {}, error_code="UNSUPPORTED_TOOL_ARGUMENT")
        if any(not isinstance(arguments.get(key), str) or not arguments[key].strip()
               for key in definition.required_arguments if key.endswith("_id")):
            return ActionResult("FAILED", {}, error_code="INVALID_TOOL_ARGUMENTS")
        if definition.permission == ToolPermission.EXTERNAL_SIDE_EFFECT:
            return ActionResult("FAILED", {}, error_code="EXTERNAL_ACTION_DISABLED")
        if definition.permission == ToolPermission.CUSTOMER_CONFIRMATION_REQUIRED and not customer_confirmed:
            return ActionResult("FAILED", {}, error_code="CUSTOMER_CONFIRMATION_REQUIRED")
        try:
            result = definition.handler(**arguments)
        except (KeyError, ValueError, PermissionError) as exc:
            return ActionResult("FAILED", {}, error_code=str(exc)[:64] or type(exc).__name__)
        if result.status != "SUCCEEDED":
            return result
        rfq_id = arguments.get("rfq_id")
        if name == "read_sales_opportunity":
            opportunity = result.output.get("opportunity") or {}
            task = self.store.task(str(opportunity.get("task_id") or ""), session_id)
        elif name == "cancel_sales_task":
            task = self.store.task(str(arguments.get("task_id") or ""), session_id)
        else:
            draft = self.store.get_draft(str(rfq_id), session_id) if rfq_id else None
            if not draft:
                return ActionResult("FAILED", {}, error_code="RFQ_NOT_FOUND")
            task = self.store.task(draft["task_id"], session_id)
        if not task:
            return ActionResult("FAILED", {}, error_code="TASK_NOT_FOUND")
        next_status = {
            "confirm_rfq_draft": TaskStatus.CONFIRMED,
            "save_sales_opportunity": TaskStatus.OPPORTUNITY_SAVED,
            "cancel_sales_task": TaskStatus.CANCELLED,
        }.get(name)
        if name == "confirm_rfq_draft" and task["status"] == TaskStatus.OPPORTUNITY_SAVED.value:
            next_status = None
        if name == "save_sales_opportunity" and task["status"] == TaskStatus.OPPORTUNITY_SAVED.value:
            next_status = None
        task = self.store.update_task(
            task["task_id"], session_id, status=next_status, current_step=name,
            artifact_id=result.artifact_id, increment_step=True,
        )
        logged = self.store.record_tool(task["task_id"], name,
            {key: ("<redacted>" if key in {"updates", "confirmation_text"} else value)
             for key, value in arguments.items()}, result, task["step_count"], _now())
        result.output.setdefault("tool_event", logged)
        return result

    def _business_tool_definitions(self, session_id: str, customer_confirmed: bool) -> dict[str, ToolDefinition]:
        def get_rfq_draft(rfq_id: str) -> ActionResult:
            row = self.store.get_draft(rfq_id, session_id)
            return ActionResult("SUCCEEDED", {"draft_record": row}, rfq_id) if row else ActionResult("FAILED", {}, error_code="RFQ_NOT_FOUND")

        def update_rfq_draft(rfq_id: str, updates: dict[str, Any]) -> ActionResult:
            if not isinstance(updates, dict) or not updates:
                return ActionResult("FAILED", {}, error_code="INVALID_DRAFT_UPDATES")
            row = self.store.update_draft(rfq_id, session_id, updates)
            return ActionResult("SUCCEEDED", {"draft_record": row}, rfq_id)

        def confirm_rfq_draft(rfq_id: str) -> ActionResult:
            if not customer_confirmed:
                return ActionResult("FAILED", {}, error_code="CUSTOMER_CONFIRMATION_REQUIRED")
            row = self.store.confirm_draft(rfq_id, session_id)
            return ActionResult("SUCCEEDED", {"draft_record": row}, rfq_id)

        def save_sales_opportunity(rfq_id: str) -> ActionResult:
            if not customer_confirmed:
                return ActionResult("FAILED", {}, error_code="CUSTOMER_CONFIRMATION_REQUIRED")
            row = self.store.save_opportunity(rfq_id, session_id)
            return ActionResult("SUCCEEDED", {"opportunity": row}, row["opportunity_id"])

        def read_sales_opportunity(opportunity_id: str) -> ActionResult:
            row = self.store.get_opportunity(opportunity_id, session_id)
            if not row:
                return ActionResult("FAILED", {}, error_code="OPPORTUNITY_NOT_FOUND")
            return ActionResult("SUCCEEDED", {"opportunity": row}, opportunity_id)

        def cancel_sales_task(task_id: str) -> ActionResult:
            row = self.store.cancel_task(task_id, session_id)
            return ActionResult("SUCCEEDED", {"task_id": task_id, "status": row["status"]}, task_id)

        return {
            "get_rfq_draft": ToolDefinition("get_rfq_draft", ToolPermission.READ_ONLY, ("rfq_id",), get_rfq_draft),
            "update_rfq_draft": ToolDefinition("update_rfq_draft", ToolPermission.LOCAL_DRAFT_WRITE,
                                                ("rfq_id", "updates"), update_rfq_draft),
            "confirm_rfq_draft": ToolDefinition("confirm_rfq_draft", ToolPermission.CUSTOMER_CONFIRMATION_REQUIRED,
                                                 ("rfq_id",), confirm_rfq_draft),
            "save_sales_opportunity": ToolDefinition("save_sales_opportunity", ToolPermission.CUSTOMER_CONFIRMATION_REQUIRED,
                                                      ("rfq_id",), save_sales_opportunity),
            "read_sales_opportunity": ToolDefinition("read_sales_opportunity", ToolPermission.READ_ONLY,
                                                      ("opportunity_id",), read_sales_opportunity),
            "cancel_sales_task": ToolDefinition("cancel_sales_task", ToolPermission.LOCAL_DRAFT_WRITE,
                                                 ("task_id",), cancel_sales_task),
        }

    @property
    def store(self) -> SalesAgentStore:
        if self._store is None:
            self._store = SalesAgentStore()
        return self._store

    @property
    def initialized(self) -> bool:
        return self._store is not None

    @staticmethod
    def is_rfq_request(message: str) -> bool:
        """Recognize a purchase-artifact goal independently of the answer intent.

        This is an eligibility gate for the bounded sales workflow, not an intent
        classifier. Require both an RFQ/purchase artifact and a creation action so
        ordinary Conch product questions continue through the knowledge workflow.
        """
        text = " ".join(str(message or "").casefold().split())
        import re
        if re.search(r"(?:不要|不必|无需|暂不|别).{0,8}(?:创建|生成|保存|执行|调用|修改)|(?:do not|don't|don't|never).{0,12}(?:create|save|execute|invoke|modify)", text):
            return False
        if re.search(r"(?:只是问|只解释|怎么|如何).{0,12}(?:创建|生成|保存).{0,15}(?:rfq|询价)|(?:explain|how to).{0,25}(?:create|save).{0,15}rfq", text):
            return False
        artifact_terms = (
            "rfq", "purchase inquiry", "procurement inquiry", "inquiry draft",
            "purchase draft", "采购询价", "询价单", "询价草稿", "采购草稿",
            "采购需求草稿", "采购需求",
        )
        action_terms = (
            "create", "save", "prepare", "generate", "make", "call", "invoke",
            "创建", "生成", "保存", "准备", "整理", "调用", "执行", "建立",
        )
        has_artifact = any(term in text for term in artifact_terms)
        if has_artifact and any(term in text for term in ("准备好了吗", "准备好没有", "什么情况", "进展如何", "状态如何")):
            return False  # Read the existing artifact; a status question is not creation consent.
        has_action = any(term in text for term in action_terms)
        return has_artifact and has_action

    @staticmethod
    def validate_proposal(proposal: ActionProposal, allowed_tools: set[str]) -> bool:
        return (
            proposal.action in allowed_tools
            and isinstance(proposal.arguments, dict)
            and not proposal.arguments
        )

    def prepare_rfq(self, session_id: str, goal_description: str, context: dict[str, Any],
                    search_products: Callable[[], dict[str, Any]],
                    model_propose: Callable[[list[str], dict[str, Any]], ActionProposal | None] | None = None) -> dict[str, Any]:
        key = "rfq:" + __import__("hashlib").sha256((session_id + ":PREPARE_CEMENT_RFQ").encode()).hexdigest()
        task = self.store.create_or_resume_task(session_id, goal_description, key)
        if task["status"] in {TaskStatus.CONFIRMED.value, TaskStatus.OPPORTUNITY_SAVED.value, TaskStatus.CANCELLED.value}:
            return self.snapshot(task["task_id"], session_id) or {}
        existing_draft = self.store.draft_for_task(task["task_id"], session_id)
        if existing_draft:
            return self.snapshot(task["task_id"], session_id) or {}
        if not self.store.claim_rfq_execution(task["task_id"], session_id):
            # A duplicate request must observe the existing execution instead of
            # replaying tools and colliding with the task's unique step records.
            deadline = time.monotonic() + min(max(self.total_timeout_seconds, 5.0), 90.0)
            while time.monotonic() < deadline:
                time.sleep(0.05)
                task = self.store.task(task["task_id"], session_id) or task
                if task["status"] != TaskStatus.DISCOVERING.value:
                    return self.snapshot(task["task_id"], session_id) or {}
            return self.snapshot(task["task_id"], session_id) or {}
        task = self.store.task(task["task_id"], session_id) or task
        observed: dict[str, Any] = {"context": context, "evidence": None, "draft": self.store.draft_for_task(task["task_id"], session_id)}
        started_loop = time.monotonic()
        planner_sources: list[str] = []
        planner_providers: list[str] = []
        planner_request_status = "NOT_REQUESTED"
        last_tool_observation: dict[str, Any] | None = None
        last_selected_tool: str | None = None
        native_history: list[dict[str, Any]] = []
        for _ in range(self.max_steps):
            if time.monotonic() - started_loop > self.total_timeout_seconds:
                task = self.store.update_task(task["task_id"], session_id, status=TaskStatus.FAILED, last_error="TASK_TIMEOUT")
                break
            handlers = self._tool_handlers(observed, context, search_products, session_id, task["task_id"])
            self.tool_registry = {**self.read_only_registry,
                "read_customer_context": ToolDefinition("read_customer_context", ToolPermission.READ_ONLY, (), handlers["read_customer_context"]),
                "search_conch_products": ToolDefinition("search_conch_products", ToolPermission.READ_ONLY, (), handlers["search_conch_products"]),
                "create_rfq_draft": ToolDefinition("create_rfq_draft", ToolPermission.LOCAL_DRAFT_WRITE, (), handlers["create_rfq_draft"]),
                "get_rfq_draft": ToolDefinition("get_rfq_draft", ToolPermission.READ_ONLY, (), handlers["get_rfq_draft"]),
                "validate_rfq_draft": ToolDefinition("validate_rfq_draft", ToolPermission.READ_ONLY, (), handlers["validate_rfq_draft"]),
            }
            # The autonomous loop binds this task's RFQ ID itself; the public
            # executor accepts an explicit ID and enforces session ownership.
            business_tools = self._business_tool_definitions(session_id, customer_confirmed=False)
            business_tools.pop("get_rfq_draft", None)
            self.tool_registry.update(business_tools)
            allowed = [name for name in self._allowed(observed) if name in self.tool_registry]
            if not allowed:
                task = self.store.update_task(task["task_id"], session_id, status=TaskStatus.DRAFT_READY)
                break
            planning_state = {
                "goal_type": "PREPARE_CEMENT_RFQ", "goal_description": goal_description[:240],
                "step_count": task["step_count"], "observation": self._planner_observation(observed),
                "previous_tool_observation": last_tool_observation,
                "planner_provider": "injected_action_proposal" if model_propose else "local_rules",
                "_native_history": native_history,
                "_request_timeout": max(.25, self.total_timeout_seconds - (time.monotonic() - started_loop)),
            }
            previous_observation_payload = json.dumps(last_tool_observation, ensure_ascii=False,
                                                      sort_keys=True, default=str) if last_tool_observation else ""
            planning_state["planner_input_summary"] = {
                "goal_type": planning_state["goal_type"],
                "allowed_actions": list(allowed),
                "customer_fact_states": planning_state["observation"].get("customer_fact_states", {}),
                "previous_observation_included": bool(last_tool_observation),
                "previous_observation_tool": (last_tool_observation or {}).get("tool_name"),
                "previous_observation_status": (last_tool_observation or {}).get("status"),
                "previous_observation_output_keys": sorted(((last_tool_observation or {}).get("output") or {}).keys())[:24],
                "previous_observation_sha256": hashlib.sha256(previous_observation_payload.encode("utf-8")).hexdigest()
                if previous_observation_payload else None,
            }
            try:
                proposal = model_propose(allowed, planning_state) if model_propose else None
            except Exception:
                proposal = None
                planning_state["planner_request_status"] = "REQUEST_FAILED"
            planner_request_status = str(planning_state.get("planner_request_status") or (
                "MODEL_PROPOSAL_RECEIVED" if proposal else "NO_VALID_MODEL_PROPOSAL"
            ))
            if proposal and self.validate_proposal(proposal, set(allowed)):
                planner = "MODEL"
            else:
                proposal = ActionProposal(action=allowed[0], reason_code="SAFE_STATE_TRANSITION")
                planner = "DETERMINISTIC_FALLBACK"
            planner_sources.append(planner)
            planner_providers.append(str(planning_state.get("planner_provider") or "local_rules"))
            last_selected_tool = proposal.action
            tool = self.tool_registry[proposal.action].handler
            now = _now()
            task = self.store.update_task(task["task_id"], session_id, current_step=proposal.action,
                                          planner=planner, increment_step=True)
            try:
                result = tool()
            except Exception as exc:
                result = ActionResult("FAILED", {}, error_code=type(exc).__name__[:48])
            self.store.record_tool(task["task_id"], proposal.action,
                                   {"planner": planner, "reason_code": proposal.reason_code,
                                    "planner_provider": planning_state.get("planner_provider"),
                                    "planner_request_status": planner_request_status,
                                    "observation_step_count": task["step_count"] - 1,
                                    "planner_input_summary": planning_state.get("planner_input_summary") or {},
                                    "action_proposal_summary": planning_state.get("action_proposal_summary") or {
                                        "action": proposal.action, "reason_code": proposal.reason_code,
                                    }},
                                   result, task["step_count"], now)
            last_tool_observation = {
                "tool_name": proposal.action, "status": result.status,
                "output": self._safe_observation_output(result.output),
                "error_code": result.error_code,
            }
            if result.status != "SUCCEEDED":
                task = self.store.update_task(task["task_id"], session_id, status=TaskStatus.FAILED,
                                              last_error=result.error_code or "TOOL_FAILED")
                break
            if result.artifact_id:
                task = self.store.update_task(task["task_id"], session_id, artifact_id=result.artifact_id)
            observed.update(result.output)
            if proposal.action == "read_customer_context":
                observed["context_read"] = True
            elif proposal.action == "search_conch_products":
                observed["evidence_searched"] = True
            elif proposal.action == "create_rfq_draft":
                observed["draft"] = result.output.get("draft_record")
            elif proposal.action == "get_rfq_draft":
                observed["draft_read_back"] = result.output.get("draft_record")
            elif proposal.action == "validate_rfq_draft":
                observed["validation"] = result.output
                status = TaskStatus.DRAFT_READY if result.output.get("valid") else TaskStatus.NEEDS_INFORMATION
                task = self.store.update_task(task["task_id"], session_id, status=status)
                break
        continuation = {}
        if native_history and model_propose and last_tool_observation and time.monotonic() - started_loop < self.total_timeout_seconds:
            continuation = {"goal_type": "PREPARE_CEMENT_RFQ", "goal_description": goal_description,
                            "observation": self._planner_observation(observed),
                            "previous_tool_observation": last_tool_observation, "_native_history": native_history,
                            "_request_timeout": max(.25, self.total_timeout_seconds - (time.monotonic() - started_loop))}
            try:
                model_propose([], continuation)
            except Exception:
                continuation["planner_request_status"] = "FINAL_RESPONSE_FAILED"
        final = self.snapshot(task["task_id"], session_id) or {}
        final["native_continuation_status"] = continuation.get("planner_request_status", "NOT_REQUESTED")
        final["native_final_observation_included"] = bool((continuation.get("planner_input_summary") or {}).get("native_observation_tool_call_id"))
        final["planner"] = "MODEL" if planner_sources and all(p == "MODEL" for p in planner_sources) else "DETERMINISTIC_FALLBACK"
        final["planner_steps"] = planner_sources
        final["planner_provider"] = planner_providers[-1] if final["planner"] == "MODEL" else "local_rules"
        final["planner_mode"] = final["planner"]
        final["planner_request_status"] = planner_request_status
        final["tool_selected"] = last_selected_tool
        final["tool_execution_status"] = (last_tool_observation or {}).get("status")
        final["tool_observation"] = last_tool_observation
        final["agent_next_action"] = "STOP" if final.get("status") in {
            TaskStatus.DRAFT_READY.value, TaskStatus.NEEDS_INFORMATION.value, TaskStatus.FAILED.value,
        } else final.get("current_step")
        final["verification"] = bool(final.get("draft") and final.get("draft_read_back")
                                      and final["draft"]["rfq_id"] == final["draft_read_back"]["rfq_id"])
        return final

    @staticmethod
    def _allowed(observed: dict[str, Any]) -> list[str]:
        if not observed.get("context_read") and not observed.get("evidence_searched"):
            # Both initial actions are read-only. The planner may choose which
            # evidence it needs first; draft creation remains gated on both.
            return ["read_customer_context", "search_conch_products"]
        if not observed.get("context_read"):
            return ["read_customer_context"]
        if not observed.get("evidence_searched"):
            return ["search_conch_products"]
        if not observed.get("draft"):
            return ["create_rfq_draft"]
        if not observed.get("draft_read_back"):
            return ["get_rfq_draft"]
        if not observed.get("validation"):
            return ["validate_rfq_draft"]
        return []

    @classmethod
    def _planner_observation(cls, observed: dict[str, Any]) -> dict[str, Any]:
        evidence = observed.get("evidence") or {}
        draft = observed.get("draft") or {}
        readback = observed.get("draft_read_back") or {}
        facts = (observed.get("context") or {}).get("facts") or {}
        known_fact_fields = []
        unknown_fact_fields = []
        relevant_fact_fields = {"project_type", "purchase_city", "preferred_brand", "cement_usage",
                                "estimated_purchase_quantity", "ready_mixed_concrete_for_main_structure"}
        for name in relevant_fact_fields | set(facts):
            row = facts.get(name)
            value = row.get("value") if isinstance(row, dict) else row
            target = unknown_fact_fields if value in (None, "", "UNKNOWN") else known_fact_fields
            target.append(str(name)[:80])
        return {
            "context_read": bool(observed.get("context_read")),
            "customer_fact_keys": sorted((observed.get("context") or {}).get("facts", {}).keys())[:40],
            "customer_fact_states": {"known": sorted(known_fact_fields)[:40],
                                     "unknown": sorted(unknown_fact_fields)[:40]},
            "evidence_searched": bool(observed.get("evidence_searched")),
            "evidence_source_count": len(evidence.get("sources") or []),
            "evidence_source_ids": [str(row.get("source_id") or row.get("document_id") or "")[:120]
                                    for row in (evidence.get("sources") or [])[:8]],
            "draft_created": bool(draft.get("rfq_id")),
            "draft_id": draft.get("rfq_id"), "draft_version": draft.get("version"),
            "draft_read_back": bool(readback.get("rfq_id")),
            "validation": dict(observed.get("validation") or {}),
        }

    @staticmethod
    def _safe_observation_output(output: dict[str, Any]) -> dict[str, Any]:
        # Workbench/tool records retain business state but avoid raw customer
        # utterances and free-form contact details.
        if "context" in output:
            facts = output.get("context", {}).get("facts", {})
            return {"context_read": True, "fact_keys": sorted(facts.keys())[:40]}
        if "evidence" in output:
            evidence = output.get("evidence") or {}
            return {"evidence_searched": True, "source_count": len(evidence.get("sources") or []),
                    "source_ids": [str(row.get("source_id") or row.get("document_id") or "")[:120]
                                   for row in (evidence.get("sources") or [])[:8]]}
        if "draft_record" in output:
            row = output.get("draft_record") or {}
            return {"rfq_id": row.get("rfq_id"), "version": row.get("version"),
                    "draft_status": (row.get("draft") or {}).get("draft_status")}
        return {key: value for key, value in output.items() if key in {"valid", "rfq_id", "missing_information"}}

    def _tool_handlers(self, observed: dict[str, Any], context: dict[str, Any], search_products: Callable[[], dict[str, Any]],
                       session_id: str, task_id: str) -> dict[str, Callable[[], ActionResult]]:
        def read_context() -> ActionResult:
            return ActionResult("SUCCEEDED", {"context": context, "context_read": True})
        def search() -> ActionResult:
            found = search_products()
            return ActionResult("SUCCEEDED", {"evidence": found, "evidence_searched": True})
        def create() -> ActionResult:
            draft_data = self._draft_data(context, observed.get("evidence") or {})
            row = self.store.create_draft(task_id, session_id, draft_data)
            return ActionResult("SUCCEEDED", {"draft_record": row}, row["rfq_id"])
        def read() -> ActionResult:
            row = self.store.draft_for_task(task_id, session_id)
            return ActionResult("SUCCEEDED" if row else "FAILED", {"draft_record": row}, row["rfq_id"] if row else None,
                                None if row else "RFQ_READBACK_MISSING")
        def validate() -> ActionResult:
            row = self.store.draft_for_task(task_id, session_id)
            persisted = bool(row and row.get("draft", {}).get("session_id") == session_id
                             and row.get("draft", {}).get("draft_status") in {"DRAFT_READY", "DRAFT_PENDING_INFO"}
                             and row["rfq_id"] == observed.get("draft_read_back", {}).get("rfq_id"))
            missing = row.get("draft", {}).get("missing_information", []) if row else []
            valid = persisted and not ({"cement_usage", "specific_cement_usage"} & set(missing))
            return ActionResult("SUCCEEDED", {"valid": valid, "persisted": persisted,
                                               "rfq_id": row.get("rfq_id") if row else None,
                                               "missing_information": missing})
        return {"read_customer_context": read_context, "search_conch_products": search,
                "create_rfq_draft": create, "get_rfq_draft": read, "validate_rfq_draft": validate}

    @staticmethod
    def _draft_data(context: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
        facts = context.get("facts") or {}
        def value(name: str, default: Any = "UNKNOWN") -> Any:
            row = facts.get(name) or {}
            return row.get("value", default) if isinstance(row, dict) else row if row is not None else default
        ready_mix = value("ready_mixed_concrete_for_main_structure")
        usage = value("cement_usage")
        app = value("project_type")
        missing = [name for name, item in (("product_interest", value("preferred_brand")),
                                            ("estimated_quantity", value("estimated_purchase_quantity")),
                                            ("application", app)) if item == "UNKNOWN"]
        if usage == "UNKNOWN" and ready_mix is not True:
            missing.append("cement_usage")
        if ready_mix is True and facts.get("cement_usage", {}).get("value") in (None, "UNKNOWN"):
            missing.append("specific_cement_usage")
        sources = evidence.get("sources") or []
        region = next((value(name) for name in ("project_city", "project_region", "purchase_region", "purchase_city")
                       if value(name) not in (None, "", "UNKNOWN")), "UNKNOWN")
        area = value("project_area_sqm")
        return {
            "rfq_id": None, "version": 1, "session_id": context.get("session_id"),
            "customer_project": app, "customer_type": "UNKNOWN", "region": region,
            "application": app, "building_area": value("project_area_sqm"), "area_scope": value("area_scope"),
            "floor_count": value("floor_count"), "ready_mixed_concrete": ready_mix,
            "cement_usage": usage, "product_interest": value("preferred_brand"),
            "candidate_products": [], "estimated_quantity": value("estimated_purchase_quantity"),
            "quantity_unit": (facts.get("estimated_purchase_quantity") or {}).get("unit", "UNKNOWN"), "quality_document_requirements": [],
            "delivery_preferences": "UNKNOWN", "missing_information": missing,
            "evidence_references": sources,
            "draft_status": "DRAFT_PENDING_INFO" if ({"cement_usage", "specific_cement_usage"} & set(missing)) else "DRAFT_READY",
            "field_provenance": {"region": "CUSTOMER_ASSERTED" if region != "UNKNOWN" else "UNKNOWN",
                                 "ready_mixed_concrete": "CUSTOMER_ASSERTED" if ready_mix != "UNKNOWN" else "UNKNOWN",
                                 "building_area": "CUSTOMER_ASSERTED" if area != "UNKNOWN" else "UNKNOWN", "area_scope": "UNKNOWN",
                                  "estimated_quantity": (facts.get("estimated_purchase_quantity") or {}).get("epistemic_status", "UNKNOWN"),
                                  "quantity_unit": "CUSTOMER_ASSERTED" if facts.get("estimated_purchase_quantity") else "UNKNOWN", "unit_price": "UNKNOWN",
                                 "inventory": "UNKNOWN", "authorized_dealer": "UNKNOWN", "lead_time": "UNKNOWN"},
            "business_boundary": "LOCAL_DEMO_DRAFT_ONLY; NOT_SENT_TO_CONCH; NO_ORDER_OR_PAYMENT",
        }

    def snapshot(self, task_id: str, session_id: str) -> dict[str, Any] | None:
        task = self.store.task(task_id, session_id)
        if not task:
            return None
        draft = self.store.draft_for_task(task_id, session_id)
        events = self.store.events(task_id, session_id) or []
        for index, event in enumerate(events):
            event["task_id"] = task_id
            event["planner_run_id"] = event.get("run_id")
            event["provider_tool_call_id"] = ((event.get("input_summary") or {}).get("planner_input_summary") or {}).get("provider_tool_call_id")
            event["tool_call_id"] = event.get("provider_tool_call_id") or event.get("run_id")
            event["result_ref"] = event.get("artifact_id")
            output = event.get("output_summary") or {}
            draft_result = output.get("draft_record") or {}
            event["task_version"] = draft_result.get("version")
            if not event.get("result_ref"):
                evidence_result = output.get("evidence") or {}
                source_ids = evidence_result.get("source_ids") or []
                event["result_ref"] = source_ids[0] if source_ids else None
            next_event = events[index + 1] if index + 1 < len(events) else None
            next_planner_input = ((next_event or {}).get("input_summary") or {}).get("planner_input_summary") or {}
            event["continued_after_tool"] = bool(
                next_planner_input.get("previous_observation_included") is True
                and next_planner_input.get("previous_observation_tool") == event.get("tool_name")
                and next_planner_input.get("previous_observation_status") == event.get("status") == "SUCCEEDED"
                and next_planner_input.get("previous_observation_sha256")
            )
        task["draft"] = draft
        task["tool_events"] = events
        latest_event = events[-1] if events else {}
        planner_events = [event for event in events if event.get("tool_name") in {
            "read_customer_context", "search_conch_products", "create_rfq_draft",
            "get_rfq_draft", "validate_rfq_draft",
        }]
        latest_planner_input = (planner_events[-1].get("input_summary") or {}) if planner_events else {}
        task["planner_steps"] = [str((event.get("input_summary") or {}).get("planner") or "DETERMINISTIC_FALLBACK")
                                 for event in planner_events]
        planners = task["planner_steps"]
        task["planner"] = "MODEL" if planners and all(item == "MODEL" for item in planners) else "DETERMINISTIC_FALLBACK"
        task["planner_mode"] = task["planner"]
        task["planner_provider"] = (latest_planner_input.get("planner_provider") if task["planner"] == "MODEL" else "local_rules") or "local_rules"
        task["planner_request_status"] = latest_planner_input.get("planner_request_status") or "NOT_REPORTED"
        task["tool_selected"] = latest_event.get("tool_name")
        task["tool_execution_status"] = latest_event.get("status")
        task["tool_observation"] = ({
            "tool_name": latest_event.get("tool_name"), "status": latest_event.get("status"),
            "output": latest_event.get("output_summary") or {}, "error_code": latest_event.get("error_code"),
        } if latest_event else None)
        task["agent_next_action"] = "STOP" if task.get("status") in {
            TaskStatus.DRAFT_READY.value, TaskStatus.NEEDS_INFORMATION.value, TaskStatus.FAILED.value,
            TaskStatus.CANCELLED.value, TaskStatus.OPPORTUNITY_SAVED.value,
        } else task.get("current_step")
        readback = next((event.get("output_summary", {}).get("draft_record")
                         for event in events if event.get("tool_name") == "get_rfq_draft"), None)
        task["draft_read_back"] = readback
        task["verification"] = bool(draft and readback and draft.get("rfq_id") == readback.get("rfq_id"))
        opportunity = self.store.opportunity_for_task(task_id, session_id)
        task["opportunity"] = opportunity
        return task
