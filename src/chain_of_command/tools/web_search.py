"""Opt-in pluggable web search and clean page excerpt fetcher with SCADG provenance logging.

Owned by Lane 2 (Kabir). Implements `WebToolsProtocol` from `contracts.py`.
Disabled by default (`enabled=False`) to preserve offline-first guarantees.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import re
import socket
import uuid
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from chain_of_command.contracts import SCADGProtocol
from chain_of_command.graph.models import (
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
)

_MAX_EXCERPT_CHARS = 8000
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB hard stream cap for web_fetch
_MAX_REDIRECTS = 5
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
)
_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "ip6-localhost",
        "ip6-loopback",
    }
)


_NAT64_NETWORK = ipaddress.IPv6Network("64:ff9b::/96")


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True for any non-global, multicast, reserved, private, or NAT64 address."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_blocked_ip(ip.ipv4_mapped)
        if ip in _NAT64_NETWORK:
            return True
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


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

    def _make_client(self, *, follow_redirects: bool = True) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport,
            timeout=self._timeout_sec,
            follow_redirects=follow_redirects,
            trust_env=False,
            headers={"User-Agent": "chain-of-command/0.1 (+offline-first-opt-in)"},
        )

    async def _validate_public_url(self, url: str) -> str | None:
        """Validate scheme/host/IP and return a pinned global IP when live DNS resolves one."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
            raise ValueError(f"Invalid URL for web_fetch: {url!r}")

        host = parsed.hostname.rstrip(".").lower()
        if host in _BLOCKED_HOSTNAMES or any(
            host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
        ):
            raise PermissionError(f"SSRF blocked: private/local hostname '{host}' is not allowed.")

        # Direct IP literal check (IPv4, IPv6, IPv4-mapped IPv6)
        try:
            direct_ip = ipaddress.ip_address(host)
        except ValueError:
            direct_ip = None
        if direct_ip is not None:
            if _is_blocked_ip(direct_ip):
                raise PermissionError(
                    f"SSRF blocked: target IP '{host}' is loopback/private/link-local."
                )
            return None

        # Shorthand numeric IPv4 encodings (e.g., 127.1, 2130706433, 0x7f000001)
        try:
            packed = socket.inet_aton(host)
        except OSError:
            packed = None
        if packed is not None:
            shorthand_ip = ipaddress.IPv4Address(packed)
            if _is_blocked_ip(shorthand_ip):
                raise PermissionError(
                    f"SSRF blocked: shorthand target IP '{host}' resolves to '{shorthand_ip}'."
                )
            return str(shorthand_ip)

        # DNS resolution check on real network calls (skipped for injected unit-test MockTransport)
        if self._transport is None:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            try:
                infos = await asyncio.to_thread(
                    socket.getaddrinfo,
                    host,
                    port,
                    type=socket.SOCK_STREAM,
                )
            except OSError as exc:
                raise PermissionError(f"Failed to resolve host '{host}': {exc}") from exc
            first_ip: str | None = None
            for _family, _type, _proto, _canon, sockaddr in infos:
                resolved_str = str(sockaddr[0])
                resolved_ip = ipaddress.ip_address(resolved_str.split("%", 1)[0])
                if _is_blocked_ip(resolved_ip):
                    raise PermissionError(
                        f"SSRF blocked: hostname '{host}' resolved to private/loopback IP '{resolved_ip}'."
                    )
                if first_ip is None:
                    first_ip = resolved_str
            if first_ip is None:
                raise PermissionError(f"DNS resolution for '{host}' returned no addresses.")
            return first_ip
        return None

    @staticmethod
    def _pin_url_to_ip(
        url: str,
        pinned_ip: str | None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if not pinned_ip:
            return url, {}, {}
        parsed = urlparse(url)
        clean_ip = pinned_ip.split("%", 1)[0]
        ip_host = f"[{clean_ip}]" if ":" in clean_ip else clean_ip
        netloc_pinned = f"{ip_host}:{parsed.port}" if parsed.port else ip_host
        pinned_url = parsed._replace(netloc=netloc_pinned).geturl()
        host_name = parsed.hostname or ""
        host_hdr = f"[{host_name}]" if ":" in host_name else host_name
        if parsed.port is not None:
            host_hdr = f"{host_hdr}:{parsed.port}"
        headers = {"Host": host_hdr} if host_hdr else {}
        extensions: dict[str, Any] = (
            {"sni_hostname": parsed.hostname}
            if parsed.scheme == "https" and parsed.hostname
            else {}
        )
        return pinned_url, headers, extensions

    @staticmethod
    async def _read_stream_text(resp: httpx.Response) -> tuple[str, str]:
        content_type = resp.headers.get("content-type", "").lower()
        encoding = resp.encoding or "utf-8"
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            remaining = _MAX_RESPONSE_BYTES - len(buf)
            if remaining <= 0:
                break
            buf.extend(chunk[:remaining])
            if len(buf) >= _MAX_RESPONSE_BYTES:
                break
        return bytes(buf).decode(encoding, errors="replace"), content_type

    async def _read_bounded_response(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        async with client.stream(
            method, url, params=params, json=json_body, headers=headers
        ) as resp:
            resp.raise_for_status()
            return await self._read_stream_text(resp)

    async def _search_duckduckgo(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        body, content_type = await self._read_bounded_response(
            client, "GET", "https://html.duckduckgo.com/html/", params={"q": query}
        )
        if "application/json" in content_type:
            return self._normalize_json_results(json.loads(body))

        parser = _DuckDuckGoHTMLParser()
        parser.feed(body)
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
        body, _ = await self._read_bounded_response(
            client, "POST", "https://api.tavily.com/search", json_body=payload
        )
        return self._normalize_json_results(json.loads(body))

    async def _search_brave(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["X-Subscription-Token"] = self.api_key
        body, _ = await self._read_bounded_response(
            client,
            "GET",
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": 5},
            headers=headers,
        )
        data = json.loads(body)
        if not isinstance(data, dict):
            return []
        web_obj = data.get("web")
        raw_items = web_obj.get("results") if isinstance(web_obj, dict) else []
        if not isinstance(raw_items, list):
            return []
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("description", "")),
            }
            for item in raw_items
            if isinstance(item, dict) and item.get("url")
        ]

    async def _search_searxng(
        self,
        client: httpx.AsyncClient,
        query: str,
    ) -> list[dict[str, str]]:
        if not self.searxng_url or not self.searxng_url.strip():
            raise ValueError("searxng_url must be configured when provider='searxng'.")
        base = self.searxng_url.strip().rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid searxng_url: {self.searxng_url!r}")
        body, _ = await self._read_bounded_response(
            client, "GET", f"{base}/search", params={"q": query, "format": "json"}
        )
        return self._normalize_json_results(json.loads(body))

    @staticmethod
    def _normalize_json_results(data: Any) -> list[dict[str, str]]:
        if not isinstance(data, dict):
            return []
        raw_items = data.get("results")
        if not isinstance(raw_items, list):
            return []
        items: list[dict[str, str]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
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
        async with self._make_client(follow_redirects=(self.provider != "searxng")) as client:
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
        """Fetch a public web page safely (SSRF-protected + capped streaming) and commit EvidenceNode."""
        self._require_enabled()
        current_url = url
        raw_text = ""
        content_type = ""

        async with self._make_client(follow_redirects=False) as client:
            for _hop in range(_MAX_REDIRECTS + 1):
                pinned_ip = await self._validate_public_url(current_url)
                req_url, pin_headers, pin_ext = self._pin_url_to_ip(current_url, pinned_ip)
                req_headers = {**pin_headers, "Connection": "close"} if pinned_ip else pin_headers
                async with client.stream(
                    "GET", req_url, headers=req_headers or None, extensions=pin_ext or None
                ) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise ValueError(
                                f"Redirect response ({resp.status_code}) missing Location header."
                            )
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    raw_text, content_type = await self._read_stream_text(resp)
                    break
            else:
                raise ValueError(f"Too many redirects (> {_MAX_REDIRECTS}) fetching {url!r}")

        clean_excerpt = (
            await asyncio.to_thread(_html_to_clean_text, raw_text)
            if ("html" in content_type or "<html" in raw_text[:500].lower())
            else raw_text[:_MAX_EXCERPT_CHARS].strip()
        )
        retrieved_at = datetime.now(UTC).isoformat()
        digest = hashlib.sha256(clean_excerpt.encode("utf-8")).hexdigest()

        node = EvidenceNode(
            id=f"E_fetch_{uuid.uuid4().hex[:8]}",
            source_type=EvidenceSourceType.WEB_FETCH,
            locator=current_url,
            quote_or_stdout=clean_excerpt,
            code_hash=digest,
            url=current_url,
            retrieved_at=retrieved_at,
            owner_agent=self._agent_id,
            verified=True,
        )
        await scadg.commit_delta(
            GraphDelta(agent_id=self._agent_id, task_id="web_fetch", evidence=[node])
        )
        return node, clean_excerpt


__all__ = ["WebTools"]
