"""Unified async httpx BYOK LLM client supporting OpenAI-compat, Ollama, Anthropic, and Gemini."""

from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from chain_of_command.config import ModelEndpointConfig, ThinkingMode
from chain_of_command.graph.models import LLMResponse, ParsedOutput
from chain_of_command.llm.parser import extract_thought_and_payload, split_thinking

_DEFAULT_URLS: dict[str, str] = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "sglang": "http://127.0.0.1:30000/v1",
    "ollama": "http://127.0.0.1:11434",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}
_REASONING_MODEL_RE = re.compile(r"(?:^|/)(?:o1|o3|o4|gpt-5)(?:[-.]|$)", re.IGNORECASE)
_ANTHROPIC_NON_THINKING_RE = re.compile(
    r"claude-(?:2|3-(?:haiku|sonnet|opus|5-)|3\.5-)", re.IGNORECASE
)
_GEMINI_LEVEL_MODEL_RE = re.compile(
    r"gemini-(?:3|4)(?:[.\-]|$)|(?:flash|pro)-latest|gemini-omni",
    re.IGNORECASE,
)
_RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_CLOUD_API_KEY_ENV: dict[str, str] = {
    "nvidia": "NVIDIA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def validate_endpoint_credentials(endpoint: ModelEndpointConfig) -> None:
    """Fail fast when a public cloud LLM provider is selected without an API key."""
    env_var = _CLOUD_API_KEY_ENV.get(endpoint.provider)
    if env_var is None:
        return
    if (endpoint.api_key or "").strip() or (endpoint.base_url or "").strip():
        return
    raise ValueError(
        f"Missing API key for provider '{endpoint.provider}'. "
        f"Set {env_var} (or COC_LLM_API_KEY) in .env, enter an API key in the Observatory UI, "
        f"or switch to a configured provider/local model."
    )


def _gemini_thinking_config(
    model: str,
    *,
    thinking_mode: ThinkingMode,
    thinking_budget: int | None,
) -> dict[str, Any] | None:
    """Build generationConfig.thinkingConfig respecting 2.5 (budget) vs 3.x/4 (level)."""
    lowered = model.strip().lower()
    if "-tts" in lowered:
        return None
    if _GEMINI_LEVEL_MODEL_RE.search(lowered):
        off_level = "minimal" if "flash-lite" in lowered else "low"
        if thinking_mode == "off" or thinking_budget == 0:
            return {"thinkingLevel": off_level}
        if thinking_budget is not None:
            level = (
                "low"
                if thinking_budget <= 2048
                else ("medium" if thinking_budget <= 8192 else "high")
            )
            return {"thinkingLevel": level, "includeThoughts": True}
        if thinking_mode == "low":
            return {"thinkingLevel": "low", "includeThoughts": True}
        return {"includeThoughts": True}

    if thinking_mode == "off" or thinking_budget == 0:
        if "2.5-pro" in lowered:
            return {"thinkingBudget": 128}
        if any(tag in lowered for tag in ("2.5", "thinking")):
            return {"thinkingBudget": 0}
        return None
    if thinking_budget is not None and any(tag in lowered for tag in ("2.5", "thinking")):
        if "2.5-pro" in lowered:
            budget = max(128, int(thinking_budget))
        else:
            budget = thinking_budget
        return {"thinkingBudget": budget, "includeThoughts": True}
    if any(tag in lowered for tag in ("2.5", "thinking")):
        if thinking_mode == "low":
            return {"thinkingBudget": 1024, "includeThoughts": True}
        return {"includeThoughts": True}
    return None


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        delay = float(raw)
        return max(0.0, min(delay, 30.0))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delay = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, min(delay, 30.0))
    except (TypeError, ValueError, OverflowError):
        return None


def _join_thinking(*parts: str | None) -> str | None:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return "\n".join(dict.fromkeys(cleaned)) if cleaned else None


class LLMClient:
    """Async BYOK adapter implementing `LLMClientProtocol` via direct `httpx` wire formats."""

    def __init__(
        self,
        endpoint: ModelEndpointConfig,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_delay: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.endpoint = endpoint
        self._max_retries = max(1, max_retries)
        self._retry_delay = max(0.0, retry_delay)
        self._http = httpx.AsyncClient(timeout=timeout, transport=transport)
        self.last_repair_calls: int = 0

    async def aclose(self) -> None:
        """Close the underlying `httpx.AsyncClient`."""
        await self._http.aclose()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1536,
        expect_logprobs: bool = False,
        thinking_mode: ThinkingMode = "default",
        thinking_budget: int | None = None,
    ) -> LLMResponse:
        """Execute a single provider-normalized completion request."""
        return await self._complete_raw(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            expect_logprobs=expect_logprobs,
            thinking_mode=thinking_mode,
            thinking_budget=thinking_budget,
            json_mode=False,
        )

    async def complete_json_with_repair(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1536,
        thinking_mode: ThinkingMode = "default",
    ) -> tuple[LLMResponse, ParsedOutput]:
        """Run a reasoning turn, then trigger one cheap think-off JSON repair call only if needed."""
        self.last_repair_calls = 0
        is_nim = (
            self.endpoint.provider == "nvidia"
            or "integrate.api.nvidia.com" in self._base_url().lower()
        )
        if is_nim:
            resp = await self._complete_raw(
                messages,
                temperature=0.2,
                max_tokens=max_tokens,
                expect_logprobs=False,
                thinking_mode=thinking_mode,
                thinking_budget=None,
                json_mode=True,
            )
        else:
            resp = await self.complete(
                messages,
                max_tokens=max_tokens,
                thinking_mode=thinking_mode,
            )
        parsed = extract_thought_and_payload(resp)
        if parsed.payload is not None:
            return resp, parsed

        prior_snippet = (resp.text or parsed.thinking or "").strip()[-2000:] or "(empty response)"
        repair_messages = [
            *messages,
            {"role": "assistant", "content": prior_snippet},
            {
                "role": "user",
                "content": (
                    "Return ONLY a single valid JSON object matching the requested schema. "
                    "No markdown fences, no commentary."
                ),
            },
        ]
        is_openai_reasoning = self.endpoint.provider in {"openai", "openrouter"} and bool(
            _REASONING_MODEL_RE.search(self.endpoint.model)
        )
        if (resp.finish_reason or "").lower() in {"length", "max_tokens"}:
            repair_max_tokens = min(max(max_tokens, 3072), 4096)
        elif is_openai_reasoning:
            repair_max_tokens = max(max_tokens, 1024)
        elif len(resp.text) > 400 or resp.output_tokens >= 400 or max_tokens >= 2048:
            repair_max_tokens = min(max(max_tokens, 2048), 4096)
        else:
            repair_max_tokens = min(512, max_tokens)
        self.last_repair_calls = 1
        repair_resp = await self._complete_raw(
            repair_messages,
            temperature=0.0,
            max_tokens=repair_max_tokens,
            expect_logprobs=False,
            thinking_mode="off",
            thinking_budget=None,
            json_mode=True,
        )
        repaired = extract_thought_and_payload(repair_resp)
        preserved_thinking = _join_thinking(resp.thinking, parsed.thinking, repaired.thinking)
        combined_resp = LLMResponse(
            text=repair_resp.text,
            thinking=preserved_thinking,
            input_tokens=resp.input_tokens + repair_resp.input_tokens,
            output_tokens=resp.output_tokens + repair_resp.output_tokens,
            logprobs=repair_resp.logprobs,
            model=repair_resp.model or resp.model,
            finish_reason=repair_resp.finish_reason,
        )
        combined_parsed = ParsedOutput(
            reasoning=repaired.reasoning,
            thinking=preserved_thinking,
            payload=repaired.payload,
            parse_error=repaired.parse_error,
        )
        return combined_resp, combined_parsed

    async def _complete_raw(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        expect_logprobs: bool,
        thinking_mode: ThinkingMode,
        thinking_budget: int | None,
        json_mode: bool,
    ) -> LLMResponse:
        provider = self.endpoint.provider
        if provider == "ollama":
            url, headers, payload = self._build_ollama_request(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_mode=thinking_mode,
                json_mode=json_mode,
            )
            parser = self._parse_ollama_response
        elif provider == "anthropic":
            url, headers, payload = self._build_anthropic_request(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_mode=thinking_mode,
                thinking_budget=thinking_budget,
                json_mode=json_mode,
            )
            parser = self._parse_anthropic_response
        elif provider == "gemini":
            url, headers, payload = self._build_gemini_request(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_mode=thinking_mode,
                thinking_budget=thinking_budget,
                json_mode=json_mode,
            )
            parser = self._parse_gemini_response
        else:
            url, headers, payload = self._build_openai_compat_request(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                expect_logprobs=expect_logprobs,
                thinking_mode=thinking_mode,
                thinking_budget=thinking_budget,
                json_mode=json_mode,
            )
            parser = self._parse_openai_compat_response

        data = await self._post_with_retry(url, headers, payload)
        return parser(data)

    async def _post_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        is_prod_delay = self._retry_delay >= 0.1
        max_429_attempts = max(self._max_retries, 7) if is_prod_delay else max(self._max_retries, 5)
        total_slept = 0.0
        max_total_sleep = 60.0
        attempt = 0
        while attempt < max_429_attempts:
            try:
                resp = await self._http.post(url, headers=headers, json=payload)
                is_overload = resp.status_code == 429 or (resp.status_code == 503 and is_prod_delay)
                retry_limit = max_429_attempts if is_overload else self._max_retries
                if resp.status_code in _RETRY_STATUS_CODES and attempt + 1 < retry_limit:
                    backoff = self._retry_delay * (2**attempt)
                    if resp.status_code == 429 and is_prod_delay:
                        backoff = min(max(backoff, 5.0 * (attempt + 1)), 25.0)
                    elif resp.status_code == 503 and is_prod_delay:
                        backoff = min(max(backoff, 2.5 * (attempt + 1)), 15.0)
                    if is_prod_delay:
                        backoff *= random.uniform(0.75, 1.0)
                    retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                    wait_sec = max(backoff, retry_after or 0.0)
                    if not is_prod_delay or total_slept + wait_sec <= max_total_sleep:
                        await asyncio.sleep(wait_sec)
                        total_slept += wait_sec
                        attempt += 1
                        continue
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    snippet = re.sub(r"\s+", " ", (resp.text or "").strip())[:240]
                    if snippet:
                        raise httpx.HTTPStatusError(
                            f"{exc} | response={snippet}",
                            request=exc.request,
                            response=exc.response,
                        ) from exc
                    raise
                data = resp.json()
                if not isinstance(data, dict):
                    raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
                return data
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt + 1 >= self._max_retries:
                    raise
                await asyncio.sleep(self._retry_delay * (2**attempt))
                attempt += 1
        assert last_exc is not None
        raise last_exc

    def _base_url(self) -> str:
        return (self.endpoint.base_url or _DEFAULT_URLS[self.endpoint.provider]).rstrip("/")

    def _build_openai_compat_request(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        expect_logprobs: bool,
        thinking_mode: ThinkingMode,
        thinking_budget: int | None = None,
        json_mode: bool,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self._base_url()
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"

        is_reasoning = self.endpoint.provider in {"openai", "openrouter"} and bool(
            _REASONING_MODEL_RE.search(self.endpoint.model)
        )
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
        }
        if is_reasoning:
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning_effort"] = "medium" if thinking_mode == "default" else "low"
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens

        if expect_logprobs and not is_reasoning:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

        is_nim = self.endpoint.provider == "nvidia" or "integrate.api.nvidia.com" in base.lower()
        if thinking_mode == "off" and (self.endpoint.provider in {"vllm", "sglang"} or is_nim):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif is_nim:
            budget = (
                thinking_budget
                if thinking_budget is not None
                else (256 if thinking_mode == "low" else 512)
            )
            payload["chat_template_kwargs"] = {
                "enable_thinking": True,
                "reasoning_budget": max(64, int(budget)),
            }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        return url, headers, payload

    def _parse_openai_compat_response(self, data: Mapping[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        raw_content = message.get("content") or ""
        reasoning_content = message.get("reasoning_content") or message.get("reasoning")
        thinking, cleaned_text = split_thinking(str(raw_content), reasoning_content)

        logprobs_content = None
        lp = first.get("logprobs")
        if isinstance(lp, Mapping) and isinstance(lp.get("content"), list):
            logprobs_content = lp["content"]

        usage = data.get("usage") or {}
        return LLMResponse(
            text=cleaned_text,
            thinking=thinking,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            logprobs=logprobs_content,
            model=str(data.get("model") or self.endpoint.model),
            finish_reason=first.get("finish_reason"),
        )

    def _build_ollama_request(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        thinking_mode: ThinkingMode,
        json_mode: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self._base_url()
        for suffix in ("/v1/chat/completions", "/v1", "/api/chat"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        url = f"{base}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"

        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if thinking_mode == "off":
            payload["think"] = False
        if json_mode:
            payload["format"] = "json"
        return url, headers, payload

    def _parse_ollama_response(self, data: Mapping[str, Any]) -> LLMResponse:
        message = data.get("message") or {}
        raw_content = str(message.get("content") or "")
        thinking, cleaned_text = split_thinking(raw_content, message.get("thinking"))
        return LLMResponse(
            text=cleaned_text,
            thinking=thinking,
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            output_tokens=int(data.get("eval_count", 0) or 0),
            model=str(data.get("model") or self.endpoint.model),
            finish_reason=data.get("done_reason"),
        )

    def _build_anthropic_request(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        thinking_mode: ThinkingMode,
        thinking_budget: int | None,
        json_mode: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self._base_url()
        if base.endswith("/v1/messages"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/messages"
        else:
            url = f"{base}/v1/messages"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.endpoint.api_key:
            headers["x-api-key"] = self.endpoint.api_key

        system_blocks: list[dict[str, Any]] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_blocks.append({"type": "text", "text": msg.get("content", "")})
            else:
                role = "assistant" if msg.get("role") == "assistant" else "user"
                content = msg.get("content", "") or "(empty)"
                if chat_messages and chat_messages[-1]["role"] == role:
                    chat_messages[-1]["content"] = f"{chat_messages[-1]['content']}\n\n{content}"
                else:
                    chat_messages.append({"role": role, "content": content})
        if system_blocks:
            # Anthropic caps cache_control breakpoints at 4; marking the last prefix block caches the whole prefix.
            system_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        if json_mode:
            system_blocks.append({"type": "text", "text": "Output ONLY a valid JSON object."})
        if not chat_messages or chat_messages[0]["role"] != "user":
            chat_messages.insert(0, {"role": "user", "content": "Proceed."})

        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_blocks:
            payload["system"] = system_blocks

        supports_thinking = not _ANTHROPIC_NON_THINKING_RE.search(self.endpoint.model)
        if (
            thinking_mode != "off"
            and thinking_budget != 0
            and (thinking_budget is not None or supports_thinking)
        ):
            raw_budget = thinking_budget if thinking_budget is not None else 1024
            budget = max(1024, int(raw_budget))
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            payload["temperature"] = (
                1.0  # Required by Anthropic whenever extended thinking is enabled.
            )
            payload["max_tokens"] = max(max_tokens, budget + 256)

        return url, headers, payload

    def _parse_anthropic_response(self, data: Mapping[str, Any]) -> LLMResponse:
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for block in data.get("content") or []:
            if not isinstance(block, Mapping):
                continue
            btype = block.get("type")
            if btype == "thinking":
                thinking_parts.append(str(block.get("thinking") or ""))
            elif btype == "text":
                text_parts.append(str(block.get("text") or ""))

        usage = data.get("usage") or {}
        input_tokens = (
            int(usage.get("input_tokens", 0) or 0)
            + int(usage.get("cache_creation_input_tokens", 0) or 0)
            + int(usage.get("cache_read_input_tokens", 0) or 0)
        )
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            thinking=_join_thinking(*thinking_parts),
            input_tokens=input_tokens,
            output_tokens=int(usage.get("output_tokens", 0) or 0),
            model=str(data.get("model") or self.endpoint.model),
            finish_reason=data.get("stop_reason"),
        )

    def _build_gemini_request(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        thinking_mode: ThinkingMode,
        thinking_budget: int | None,
        json_mode: bool,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self._base_url()
        model_id = self.endpoint.model.strip().removeprefix("models/")
        if base.endswith(":generateContent"):
            url = base
        elif base.endswith("/models"):
            url = f"{base}/{model_id}:generateContent"
        else:
            url = f"{base}/models/{model_id}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["x-goog-api-key"] = self.endpoint.api_key

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append({"text": content})
            else:
                gem_role = "model" if role == "assistant" else "user"
                part_text = content or "(empty)"
                if contents and contents[-1]["role"] == gem_role:
                    contents[-1]["parts"].append({"text": part_text})
                else:
                    contents.append({"role": gem_role, "parts": [{"text": part_text}]})
        if not contents or contents[0]["role"] != "user":
            contents.insert(0, {"role": "user", "parts": [{"text": "Proceed."}]})

        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        thinking_cfg = _gemini_thinking_config(
            self.endpoint.model,
            thinking_mode=thinking_mode,
            thinking_budget=thinking_budget,
        )
        if thinking_cfg is not None:
            gen_config["thinkingConfig"] = thinking_cfg

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        return url, headers, payload

    def _parse_gemini_response(self, data: Mapping[str, Any]) -> LLMResponse:
        candidates = data.get("candidates") or []
        first = candidates[0] if candidates else {}
        parts = (first.get("content") or {}).get("parts") or []
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            txt = str(part.get("text") or "")
            if part.get("thought"):
                thinking_parts.append(txt)
            else:
                text_parts.append(txt)

        usage = data.get("usageMetadata") or {}
        output_tokens = int(usage.get("candidatesTokenCount", 0) or 0) + int(
            usage.get("thoughtsTokenCount", 0) or 0
        )
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            thinking=_join_thinking(*thinking_parts),
            input_tokens=int(usage.get("promptTokenCount", 0) or 0),
            output_tokens=output_tokens,
            model=self.endpoint.model,
            finish_reason=first.get("finishReason"),
        )
