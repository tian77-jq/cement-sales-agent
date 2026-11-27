"""Read-only HTTP client for AI-Knowledge-Base2 Knowledge API."""
from __future__ import annotations

import json
import logging
import os
import math
import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.rag.schemas import EvidenceRecord, RetrievalResult

logger = logging.getLogger(__name__)


class KnowledgeAPIClient:
    def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
        self.base_url = (base_url or os.getenv("KNOWLEDGE_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout or float(os.getenv("KNOWLEDGE_API_TIMEOUT", "8"))

    def health(self) -> dict[str, object]:
        """Read the configured Knowledge API health endpoint; never infer health from a successful chat."""
        observed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            request = Request(f"{self.base_url}/health", headers={"Accept": "application/json"}, method="GET")
            with urlopen(request, timeout=min(2.0, max(0.25, self.timeout))) as response:
                raw = json.loads(response.read().decode("utf-8"))
                healthy = response.status == 200 and isinstance(raw, dict) and str(raw.get("status", "")).lower() in {"healthy", "ok"}
                return {"reachable": bool(healthy), "http_status": int(response.status),
                        "reported_status": raw.get("status") if isinstance(raw, dict) else None,
                        "service": raw.get("service") if isinstance(raw, dict) else None,
                        "observed_at": observed_at,
                        "error_code": None if healthy else "UNHEALTHY_OR_INVALID_RESPONSE"}
        except HTTPError as exc:
            return {"reachable": False, "http_status": int(exc.code), "reported_status": None,
                    "service": None, "observed_at": observed_at, "error_code": "HEALTH_HTTP_ERROR"}
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return {"reachable": False, "http_status": None, "reported_status": None,
                    "service": None, "observed_at": observed_at,
                    "error_code": "HEALTH_TIMEOUT" if isinstance(exc, TimeoutError) else "HEALTH_UNAVAILABLE"}

    def search(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        payload = {
            "query": query,
            "knowledge_domain": "cement_industry",
            "top_k": max(1, min(top_k, 10)),
            "evidence_types": ["enterprise_document", "product_document", "industrial_reference", "solution_document", "case_document"],
        }
        request = Request(
            f"{self.base_url}/search",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                details = json.loads(exc.read().decode('utf-8'))
                code = details.get('error', {}).get('code')
            except (ValueError, AttributeError):
                code = None
            # A live guard rejection is distinct from a stopped Knowledge API.
            if code == 'DOMAIN_CONTAMINATION_ERROR':
                return RetrievalResult(query=query, available=True, error='domain_guard_rejected')
            logger.warning('knowledge_api_http_error status=%s', exc.code)
            return RetrievalResult(query=query, available=False, error='knowledge_api_request_failed')
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            logger.warning("knowledge_api_unavailable error=%s", type(exc).__name__)
            local = self._local_snapshot_search(query, top_k)
            if local is not None:
                for item in local.evidence:
                    item.metadata["retrieval_mode"] = "snapshot_evidence"
            return local or RetrievalResult(query=query, available=False, error="knowledge_api_unavailable")
        if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
            # A missing result collection is not proof of a successful zero-hit search.
            return RetrievalResult(query=query, available=False, error="invalid_knowledge_response",
                                   raw={"raw_candidate_count": "UNKNOWN", "retrieval_mode": "online_evidence"})
        evidence = self._normalize(raw["results"])
        raw.update({"raw_candidate_count": len(raw["results"]),
                    "normalized_candidate_count": len(evidence),
                    "relevant_candidate_count": "UNKNOWN", "candidate_count_scope": "API_RESULTS",
                    "retrieval_excluded_reason_counts": {
                        "INVALID_RESULT_OBJECT": len(raw["results"]) - len(evidence)
                    } if len(raw["results"]) != len(evidence) else {},
                    "retrieval_mode": "online_evidence"})
        for item in evidence:
            item.metadata["retrieval_mode"] = "online_evidence"
        return RetrievalResult(query=query, evidence=evidence, raw=raw)

    @classmethod
    def _local_snapshot_search(cls, query: str, top_k: int) -> RetrievalResult | None:
        """Read-only degraded mode for a bundled, approved roadshow snapshot."""
        raw_path = os.getenv("ROADSHOW_SNAPSHOT_PATH")
        candidates = [Path(raw_path)] if raw_path else []
        candidates += [Path(__file__).resolve().parents[4] / "knowledge_snapshot" / "chunks.json", Path.cwd() / "knowledge_snapshot" / "chunks.json"]
        path = next((p for p in candidates if p and p.is_file()), None)
        if path is None:
            return None
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(rows, list):
            return None
        # Chinese requests have no whitespace word boundaries. Lexical bigrams
        # rank the existing snapshot; they do not route intent or invent facts.
        def terms(text: str) -> set[str]:
            words = set(re.findall(r"[a-z0-9_.-]+", text.casefold()))
            for run in re.findall(r"[\u4e00-\u9fff]+", text):
                words.update(run[i:i + 2] for i in range(len(run) - 1)
                             if not set(run[i:i + 2]) & set("的我你您请了给"))
            return words
        approved = [row for row in rows if isinstance(row, dict)
                    and isinstance(row.get("metadata"), dict)
                    and row["metadata"].get("domain") == "cement_industry"
                    and row["metadata"].get("review_status") == "approved"]
        query_terms = terms(query)
        # Conversational wording is not subject matter. This affects ranking
        # only, never tool selection or approval status.
        query_terms -= {"给我", "介绍", "一下", "请问", "什么", "企业"}
        documents = [terms(str(row.get("text") or row.get("分片正文") or "")) for row in approved]
        weights = {term: math.log(1 + len(approved) / (1 + sum(term in doc for doc in documents)))
                   for term in query_terms}
        ranked = []
        for row, document_terms in zip(approved, documents):
            metadata = row.get("metadata") if isinstance(row, dict) and isinstance(row.get("metadata"), dict) else {}
            if metadata.get("domain") != "cement_industry" or metadata.get("review_status") != "approved":
                continue
            text = str(row.get("text") or row.get("分片正文") or "")
            score = sum(weights[term] for term in query_terms & document_terms)
            if score:
                ranked.append((score, cls._normalize([{"chunk_id": row.get("chunk_id"), "source_file": metadata.get("source_file") or row.get("原文件名"), "document_title": metadata.get("title") or row.get("文档标题"), "text": text, "score": score / max(1, len(query_terms)), "metadata": metadata}])[0]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = [item[1] for item in ranked[:top_k]]
        return RetrievalResult(query=query, evidence=selected, raw={
            "retrieval_mode": "roadshow_snapshot", "candidate_count_scope": "SNAPSHOT_CORPUS",
            "raw_candidate_count": len(rows), "approved_candidate_count": len(approved),
            # This is lexical matching, not semantic or factual validation.
            "relevant_candidate_count": len(ranked), "normalized_candidate_count": len(selected),
            "retrieval_excluded_reason_counts": {
                "INVALID_UNAPPROVED_OR_WRONG_DOMAIN": len(rows) - len(approved),
                "NO_LEXICAL_OVERLAP": len(approved) - len(ranked),
                "OUTSIDE_TOP_K": max(0, len(ranked) - len(selected)),
            },
        })

    @staticmethod
    def _normalize(items: object) -> list[EvidenceRecord]:
        if not isinstance(items, list):
            return []
        evidence: list[EvidenceRecord] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            metadata = dict(item.get("metadata") or {}) if isinstance(item.get("metadata"), dict) else {}
            # Only the actual tool response supplies identity. Never recover a
            # URL from model prose, a title, a filename or a local filesystem path.
            for key in ('source_id', 'document_id', 'logical_document_id', 'title',
                        'source_organization', 'run_id', 'published_date'):
                if item.get(key) is not None:
                    if metadata.get(key) is not None and metadata[key] != item[key]:
                        metadata['source_identity_error'] = 'SOURCE_ID_URL_MISMATCH'
                    else:
                        metadata[key] = item[key]
            urls = {str(container[key]) for container in (item, metadata)
                    for key in ('original_url', 'source_url', 'url', 'document_url') if container.get(key)}
            if len(urls) > 1:
                metadata['source_identity_error'] = 'SOURCE_ID_URL_MISMATCH'
            metadata['source_url'] = next(iter(urls)) if len(urls) == 1 and not metadata.get('source_identity_error') else None
            metadata['original_url'] = metadata['source_url']
            content = str(item.get('text') or item.get('content') or '')
            metadata['source_hash'] = metadata.get('sha256') or metadata.get('content_hash') or hashlib.sha256(content.encode('utf-8')).hexdigest()
            metadata['source_hash_kind'] = 'DOCUMENT_SHA256' if metadata.get('sha256') or metadata.get('content_hash') else 'EVIDENCE_SHA256'
            score = item.get("score") if isinstance(item.get("score"), (int, float)) else None
            evidence.append(EvidenceRecord(
                document=item.get("source_file") or metadata.get("source_file") or item.get("document_title") or metadata.get("title"),
                chunk_id=item.get("chunk_id") or metadata.get("chunk_id"),
                content=content,
                score=float(score) if score is not None else None,
                domain=metadata.get("domain") or metadata.get("knowledge_domain"),
                metadata=metadata,
            ))
        return evidence
