"""Opt-in pluggable web search and clean page excerpt fetcher with SCADG provenance logging.

Owned by Lane 2 (Kabir). Implements `WebToolsProtocol` from `contracts.py`.
Disabled by default (`enabled=False`) to preserve offline-first guarantees.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from chain_of_command.contracts import SCADGProtocol
from chain_of_command.graph.models import (
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
)

_MAX_EXCERPT_CHARS = 8000


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text converter skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif lower in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            cleaned = data.strip()
            if cleaned:
                self._parts.append(cleaned + " ")

    def get_text(self) -> str:
        joined = "".join(self._parts)
        joined = re.sub(r"[ \t]+", " ", joined)
        joined = re.sub(r"\n\s*\n+", "\n\n", joined)
        return joined.strip()


class _DuckDuckGoHTMLParser(HTMLParser):
    """Extract result titles, URLs, and snippets from DuckDuckGo HTML endpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title_link = False
        self._in_snippet = False
        self._current_url = ""
        self._current_title_parts: list[str] = []
        self._current_snippet_parts: list[str] = []

    @staticmethod
    def _unwrap_ddg_url(href: str) -> str:
        if "duckduckgo.com/l/?" in href or href.startswith("/l/?"):
            parsed = urlparse(href)
            uddg = parse_qs(parsed.query).get("uddg")
            if uddg:
                return unquote(uddg[0])
        return href

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._in_title_link = True
            self._current_url = self._unwrap_ddg_url(attr_map.get("href") or "")
            self._current_title_parts = []
        elif "result__snippet" in cls:
            self._in_snippet = True
            self._current_snippet_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
            title = "".join(self._current_title_parts).strip()
            if self._current_url:
                self.results.append({"title": title, "url": self._current_url, "snippet": ""})
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False
            snippet = "".join(self._current_snippet_parts).strip()
            if self.results and snippet:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._current_title_parts.append(data)
        elif self._in_snippet:
            self._current_snippet_parts.append(data)


def _html_to_clean_text(html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    return parser.get_text()[:_MAX_EXCERPT_CHARS]


class WebTools:
    """Opt-in web search and clean page excerpt retrieval with SCADG provenance."""

    def __init__(
        self,
        enabled: bool = False,
        provider: str = "duckduckgo",
        *,
        api_key: str | None = None,
        searxng_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 15.0,
        agent_id: str = "web_tools",
    ) -> None:
        self.enabled = enabled
        self.provider = provider.strip().lower() or "duckduckgo"
        self.api_key = api_key
        self.searxng_url = searxng_url
        self._transport = transport
        self._timeout_sec = timeout_sec
        self._agent_id = agent_id

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise PermissionError(
                "Web tools are disabled in offline-first mode. "
                "Set enable_web_search=True (or COC_ENABLE_WEB_SEARCH=true) to opt in."
            )

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport,
            timeout=self._timeout_sec,
            follow_redirects=True,
            headers={"User-Agent": "chain-of-command/0.1 (+offline-first-opt-in)"},
        )

    async def _search_duckduckgo(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        resp = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            data = resp.json()
            return self._normalize_json_results(data)

        parser = _DuckDuckGoHTMLParser()
        parser.feed(resp.text)
        return parser.results[:8]

    async def _search_tavily(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        payload: dict[str, Any] = {
            "query": query,
            "max_results": 5,
            "include_answer": False,
        }
        if self.api_key:
            payload["api_key"] = self.api_key
        resp = await client.post("https://api.tavily.com/search", json=payload)
        resp.raise_for_status()
        return self._normalize_json_results(resp.json())

    async def _search_brave(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["X-Subscription-Token"] = self.api_key
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": 5},
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_items = data.get("web", {}).get("results", [])
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("description", "")),
            }
            for item in raw_items
            if item.get("url")
        ]

    async def _search_searxng(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        base = (self.searxng_url or "http://127.0.0.1:8888").rstrip("/")
        resp = await client.get(
            f"{base}/search",
            params={"q": query, "format": "json"},
        )
        resp.raise_for_status()
        return self._normalize_json_results(resp.json())

    @staticmethod
    def _normalize_json_results(data: dict[str, Any]) -> list[dict[str, str]]:
        raw_items = data.get("results", [])
        items: list[dict[str, str]] = []
        for item in raw_items:
            url = str(item.get("url") or item.get("href") or "").strip()
            if not url:
                continue
            items.append(
                {
                    "title": str(item.get("title", "")).strip(),
                    "url": url,
                    "snippet": str(
                        item.get("content") or item.get("snippet") or item.get("description") or ""
                    ).strip(),
                }
            )
        return items[:8]

    async def web_search(
        self,
        query: str,
        scadg: SCADGProtocol,
    ) -> tuple[EvidenceNode, str]:
        """Search configured provider and log verbatim URLs + excerpts to SCADG BEFORE returning."""
        self._require_enabled()
        async with self._make_client() as client:
            if self.provider == "tavily":
                results = await self._search_tavily(client, query)
            elif self.provider == "brave":
                results = await self._search_brave(client, query)
            elif self.provider == "searxng":
                results = await self._search_searxng(client, query)
            elif self.provider == "duckduckgo":
                results = await self._search_duckduckgo(client, query)
            else:
                raise ValueError(f"Unsupported web search provider: '{self.provider}'")

        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            lines.append(f"[{idx}] {item['title']}\nURL: {item['url']}\nExcerpt: {item['snippet']}")
        formatted = "\n\n".join(lines)[:_MAX_EXCERPT_CHARS] if lines else "No search results."

        retrieved_at = datetime.now(UTC).isoformat()
        digest = hashlib.sha256(formatted.encode("utf-8")).hexdigest()
        primary_url = results[0]["url"] if results else None

        node = EvidenceNode(
            id=f"E_web_{uuid.uuid4().hex[:8]}",
            source_type=EvidenceSourceType.WEB_SEARCH,
            locator=f"{self.provider}://{query}",
            quote_or_stdout=formatted,
            code_hash=digest,
            url=primary_url,
            retrieved_at=retrieved_at,
            owner_agent=self._agent_id,
            verified=True,
        )
        await scadg.commit_delta(
            GraphDelta(agent_id=self._agent_id, task_id="web_search", evidence=[node])
        )
        return node, formatted

    async def web_fetch(
        self,
        url: str,
        scadg: SCADGProtocol,
    ) -> tuple[EvidenceNode, str]:
        """Fetch a web page, extract clean text, and commit immutable WEB_FETCH EvidenceNode."""
        self._require_enabled()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid URL for web_fetch: {url!r}")

        async with self._make_client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            raw_text = resp.text

        clean_excerpt = (
            _html_to_clean_text(raw_text)
            if ("html" in content_type or "<html" in raw_text[:500].lower())
            else raw_text[:_MAX_EXCERPT_CHARS].strip()
        )
        retrieved_at = datetime.now(UTC).isoformat()
        digest = hashlib.sha256(clean_excerpt.encode("utf-8")).hexdigest()

        node = EvidenceNode(
            id=f"E_fetch_{uuid.uuid4().hex[:8]}",
            source_type=EvidenceSourceType.WEB_FETCH,
            locator=url,
            quote_or_stdout=clean_excerpt,
            code_hash=digest,
            url=url,
            retrieved_at=retrieved_at,
            owner_agent=self._agent_id,
            verified=True,
        )
        await scadg.commit_delta(
            GraphDelta(agent_id=self._agent_id, task_id="web_fetch", evidence=[node])
        )
        return node, clean_excerpt


__all__ = ["WebTools"]
