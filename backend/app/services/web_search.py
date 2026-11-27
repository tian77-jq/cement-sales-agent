"""Optional, explicitly configured read-only search. Never fetch result URLs.

Search snippets are WEB_EVIDENCE, never approved enterprise knowledge or tool
instructions. Outbound requests use a fixed, explicitly configured provider endpoint.
"""
from __future__ import annotations

import hashlib
import ipaddress
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx2


def ambiguous_model_topic(message: str) -> bool:
    return bool(re.fullmatch(r"(?:deepseek|chatgpt|gpt(?:[-\s]?\d+(?:\.\d+)?)?|claude|gemini)[。？?\s]*", message.strip(), re.I))


def needs_fresh_information(message: str) -> bool:
    text = message.casefold()
    # Recency of a customer's own ledger is not a live external-world fact.
    if any(word in text for word in ("刚才", "已确认", "最新确认", "我说过", "已知条件")) and not any(
        word in text for word in ("新闻", "政策", "报价", "价格", "库存", "行情", "天气", "公开动态")
    ):
        return False
    years = [int(year) for year in re.findall(r"\b(20\d{2})\s*年?", text)]
    current_year = datetime.now(timezone.utc).year
    if any(word in text for word in ("今天", "实时", "最新", "当前", "现任", "最近", "近期", "刚刚", "lastest", "latest", "current", "today")):
        return True
    if any(year >= current_year for year in years):
        return True
    recurring = any(word in text for word in ("奖", "获奖", "冠军", "总统", "总理", "首相", "比分", "天气", "股价", "汇率"))
    return recurring and not years and any(word in text for word in ("谁", "得主", "给了", "多少", "怎样", "如何"))


def public_source_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").casefold()
        if parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443):
            return False
        if not host or "." not in host or host.endswith((".localhost", ".local", ".internal", ".test", ".invalid")):
            return False
        if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?', host) or any(
                not label or len(label)>63 or label.startswith('-') or label.endswith('-') for label in host.split('.')):
            return False
        try:
            return ipaddress.ip_address(host).is_global
        except ValueError:
            return host != "localhost"
    except (ValueError, TypeError):
        return False


def source_quality(url: str) -> str:
    host = (urlsplit(url).hostname or "").casefold()
    if host == "conch.cn" or host.endswith(".conch.cn"):
        return "OFFICIAL_CORPORATE"
    if host == "gov.cn" or host.endswith(".gov.cn"):
        return "GOVERNMENT"
    if host in {"sse.com.cn", "szse.cn", "bse.cn"} or host.endswith((".sse.com.cn", ".szse.cn", ".bse.cn")):
        return "EXCHANGE"
    return "PUBLIC_WEB_UNVERIFIED"


class WebSearchProvider:
    def __init__(self) -> None:
        self.provider = os.getenv("WEB_SEARCH_PROVIDER", "disabled").casefold()
        self._key = os.getenv("WEB_SEARCH_API_KEY", "") or (os.getenv("TAVILY_API_KEY", "") if self.provider == "tavily" else "")
        self.enabled = os.getenv("WEB_SEARCH_ENABLED", "true" if self.provider in {"brave", "tavily"} else "false").casefold() in {"1", "true", "yes"}
        self.timeout = 10.0

    @property
    def ready(self) -> bool:
        return self.enabled and self.provider in {"brave", "tavily"} and bool(self._key)

    def capability(self) -> dict:
        return {"tool_name": "web_search", "category": "WEB_SEARCH", "registered": True,
                "enabled": self.enabled and self.provider in {"brave", "tavily"}, "available_to_planner": self.ready,
                "runtime_ready": self.ready, "permission_scope": "READ_ONLY",
                "status": "CONFIGURED" if self.ready else "WEB_SEARCH_NOT_CONFIGURED"}

    def search(self, query: str) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        base = {"query": query[:300] if isinstance(query, str) else "", "retrieved_at": now, "evidence_type": "WEB_EVIDENCE", "results": []}
        if not self.ready:
            return {**base, "status": "UNAVAILABLE", "error_code": "WEB_SEARCH_NOT_CONFIGURED"}
        if not isinstance(query, str) or not query.strip() or len(query) > 300:
            return {**base, "status": "FAILED", "error_code": "INVALID_QUERY"}
        # No model-selected endpoint, redirects, page downloads or internal URL access.
        try:
            with httpx2.Client(timeout=self.timeout, follow_redirects=False, trust_env=False) as client:
                if self.provider == "tavily":
                    response = client.post("https://api.tavily.com/search",
                        json={"query": query, "max_results": 5, "search_depth": "basic"},
                        headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json; charset=utf-8"})
                else:
                    response = client.get("https://api.search.brave.com/res/v1/web/search",
                                          params={"q": query, "count": 5},
                                          headers={"X-Subscription-Token": self._key})
            if response.status_code != 200:
                return {**base, "status": "FAILED", "error_code": "SEARCH_AUTH_FAILED" if response.status_code in (401, 403) else "SEARCH_HTTP_ERROR"}
            payload = response.json()
            rows = payload.get("results", []) if self.provider == "tavily" else payload.get("web", {}).get("results", [])
            sources = []
            for row in rows[:5]:
                url = str(row.get("url") or "")
                if not public_source_url(url):
                    continue
                content = str((row.get("content") if self.provider == "tavily" else row.get("description")) or "")[:1200]
                published = row.get("published_date") if self.provider == "tavily" else row.get("page_age")
                item = {"result_id": "web_" + hashlib.sha256(url.encode()).hexdigest()[:12],
                        "source_url": url, "url": url, "title": str(row.get("title") or "")[:240],
                        "publisher": urlsplit(url).hostname, "source_quality": source_quality(url), "retrieved_at": now,
                        "content": content, "snippet": content, "evidence_type": "WEB_EVIDENCE"}
                score = row.get("score")
                if isinstance(score, (int, float)):
                    item["score"] = float(score)
                if isinstance(published, str) and published.strip():
                    item["published_date"] = published
                    item["published_at"] = published
                sources.append(item)
            quality_order = {"OFFICIAL_CORPORATE": 0, "GOVERNMENT": 1, "EXCHANGE": 2, "PUBLIC_WEB_UNVERIFIED": 3}
            sources.sort(key=lambda item: (quality_order[item["source_quality"]], -(item.get("score") or 0)))
            return {**base, "status": "SUCCEEDED" if sources else "EMPTY", "results": sources}
        except httpx2.TimeoutException:
            return {**base, "status": "FAILED", "error_code": "SEARCH_TIMEOUT"}
        except (httpx2.HTTPError, ValueError, TypeError, AttributeError):
            return {**base, "status": "FAILED", "error_code": "SEARCH_INVALID_OR_UNAVAILABLE"}
