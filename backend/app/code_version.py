from __future__ import annotations

import hashlib
import json
from importlib import metadata
from pathlib import Path


def backend_source_fingerprint(source_root: Path | None = None) -> str:
    """Return a stable SHA-256 fingerprint for Python sources under backend/app."""
    root = (source_root or Path(__file__).resolve().parent).resolve()
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        relative = source.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def release_fingerprint(manifest: dict) -> str:
    """Versioned artifact identity; distinct from the legacy backend-only hash."""
    payload = {key: value for key, value in manifest.items() if key != "release_fingerprint"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode("utf-8")).hexdigest()


def verify_release_manifest(path: str | Path, project_root: Path | None = None) -> dict:
    """Fail closed on untested/mutated artifacts; reads no credentials or database."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not manifest.get("release_id"):
        raise RuntimeError("RELEASE_MANIFEST_SCHEMA_INVALID")
    if manifest.get("release_fingerprint") != release_fingerprint(manifest):
        raise RuntimeError("RELEASE_MANIFEST_DIGEST_MISMATCH")
    actual_backend = backend_source_fingerprint(root / "backend/app")
    if manifest.get("backend_fingerprint") != actual_backend:
        raise RuntimeError("RELEASE_SOURCE_FINGERPRINT_MISMATCH")
    if manifest.get("tested_backend_fingerprint") != actual_backend or manifest.get("test_status") != "PASS":
        raise RuntimeError("RELEASE_NOT_TESTED")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("RELEASE_FILES_MISSING")
    for relative, expected in files.items():
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or Path(relative).is_absolute() or candidate.name.startswith(".env"):
            raise RuntimeError("RELEASE_FILE_PATH_FORBIDDEN")
        if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise RuntimeError("RELEASE_ARTIFACT_CHANGED")
    for package, expected in manifest.get("dependencies", {}).items():
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            raise RuntimeError("RELEASE_DEPENDENCY_MISSING") from None
        if version != expected:
            raise RuntimeError("RELEASE_DEPENDENCY_CHANGED")
    return {**{key: manifest[key] for key in ("release_id", "release_fingerprint", "backend_fingerprint")},
            "runtime_requirements": manifest.get("runtime_requirements", {})}
