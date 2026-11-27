from __future__ import annotations

from fastapi import FastAPI
import os

from app.code_version import backend_source_fingerprint, verify_release_manifest
from app.agent.sales_agent import SalesAgent
from app.agent.db_isolation import assert_store_isolated, validate_isolated_db_target
from app.api.routes import build_router
from app.services.local_runtime_config import load_project_local_runtime_config
from app.services.tts import EdgeTTSService, FallbackTTSService, WindowsSpeechTTSService


load_project_local_runtime_config()
release_path = os.getenv("SALES_AGENT_RELEASE_MANIFEST")
release_identity = verify_release_manifest(release_path) if release_path else None
# Validate the environment target before Store initialization can create files.
isolated_target = validate_isolated_db_target()
if release_identity is not None and isolated_target is None:
    raise RuntimeError("RELEASE_REQUIRES_EXPLICIT_ISOLATED_DATABASE")
agent = SalesAgent()
if validate_isolated_db_target() is not None:
    # Complete isolation checks during import, before Uvicorn can accept requests.
    assert_store_isolated(agent.execution.store)
    if release_identity is not None:
        release_identity["database_isolation_verified"] = True
if release_identity is not None:
    configuration = agent.llm.get_runtime_status()
    requirements = release_identity.get("runtime_requirements", {})
    for expected_key, actual_key in (("provider", "actual_provider"), ("model", "model"), ("mode", "mode")):
        if requirements.get(expected_key) is not None and requirements[expected_key] != configuration.get(actual_key):
            raise RuntimeError("RELEASE_RUNTIME_CONFIGURATION_MISMATCH")
app = FastAPI(title="Cement-SalesAgent", version="0.1.0-mvp")
app.include_router(build_router(
    agent, FallbackTTSService(EdgeTTSService(), WindowsSpeechTTSService()),
    code_version=backend_source_fingerprint(),
    release_identity=release_identity,
))
