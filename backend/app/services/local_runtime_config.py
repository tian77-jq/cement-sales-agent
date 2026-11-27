"""Load optional, ignored project-local runtime settings without logging secrets."""
from __future__ import annotations

import os
from pathlib import Path


_ALLOWED_KEYS = {
    "LLM_PROVIDER", "GENERATION_PROVIDER", "LLM_MODEL", "LLM_API_KEY",
    "DEEPSEEK_API_KEY", "LLM_BASE_URL", "DEEPSEEK_TIMEOUT", "LLM_TIMEOUT",
    "WEB_SEARCH_ENABLED", "WEB_SEARCH_PROVIDER", "WEB_SEARCH_API_KEY", "TAVILY_API_KEY",
}


def load_project_local_runtime_config() -> None:
    """Load only LLM runtime keys from project .env; process environment wins."""
    project_root = Path(__file__).resolve().parents[3]
    env_path = project_root / ".env"
    try:
        rows = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for row in rows:
        line = row.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in _ALLOWED_KEYS:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)
