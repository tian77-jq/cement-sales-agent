"""Fail-closed checks for explicitly isolated SalesAgent processes.

The guard is inactive unless SALES_AGENT_ISOLATED_RUN_DIR is set. This keeps
the normal application startup and lazy Store initialization unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


RUN_DIR_ENV = "SALES_AGENT_ISOLATED_RUN_DIR"
DB_PATH_ENV = "SALES_AGENT_DB_PATH"


def _resolved_absolute(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise RuntimeError(f"{label} must be an absolute path")
    return path.resolve()


def validate_isolated_db_target(environ: Mapping[str, str] | None = None) -> Path | None:
    """Validate the configured path before Store initialization can create it."""
    env = os.environ if environ is None else environ
    run_dir_value = env.get(RUN_DIR_ENV)
    if not run_dir_value:
        return None
    db_value = env.get(DB_PATH_ENV)
    if not db_value:
        raise RuntimeError(f"{DB_PATH_ENV} is required in isolated mode")

    run_dir = _resolved_absolute(run_dir_value, RUN_DIR_ENV)
    db_path = _resolved_absolute(db_value, DB_PATH_ENV)
    if not run_dir.is_dir():
        raise RuntimeError(f"{RUN_DIR_ENV} must exist and be a directory")
    try:
        relative = db_path.relative_to(run_dir)
    except ValueError as exc:
        raise RuntimeError(f"{DB_PATH_ENV} resolves outside the isolated run directory") from exc
    if not relative.parts:
        raise RuntimeError(f"{DB_PATH_ENV} must name a database file below the isolated run directory")
    return db_path


def assert_store_isolated(store: object, environ: Mapping[str, str] | None = None) -> bool:
    """Check Store.path and the actual SQLite main connection path."""
    env = os.environ if environ is None else environ
    expected = validate_isolated_db_target(env)
    if expected is None:
        return False
    store_path = _resolved_absolute(str(getattr(store, "path", "")), "Store.path")
    if store_path != expected:
        raise RuntimeError("Store.path does not match SALES_AGENT_DB_PATH")

    connection = store._connect()  # type: ignore[attr-defined]
    try:
        row = connection.execute("PRAGMA database_list").fetchone()
        if row is None or row[1] != "main" or not row[2]:
            raise RuntimeError("SQLite main database path is unavailable")
        actual = Path(row[2]).resolve()
        if actual != expected:
            raise RuntimeError("SQLite main path does not match SALES_AGENT_DB_PATH")
    finally:
        connection.close()
    return True
