"""Frozen runtime configuration, 4-layer BYOK resolution, and hardware profile detection.

FROZEN SPINE FILE (Lane 1 — Ari): Teammates must not modify on feature branches
without a `[CONTRACT]` PR (`contract-change` label).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ProfileName = Literal["low_mem", "slm", "standard"]
ProviderName = Literal[
    "nvidia",
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "ollama",
    "vllm",
    "sglang",
]
ThinkingMode = Literal["default", "low", "off"]

_LOCAL_HOST_HINTS = ("127.0.0.1", "localhost", "0.0.0.0", "[::1]", ":11434")
_DEFAULT_MODELS: dict[str, str] = {
    "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-3.5-flash-lite",
    "openrouter": "openai/gpt-4.1-mini",
    "ollama": "qwen2.5:7b-instruct",
    "vllm": "Qwen/Qwen2.5-7B-Instruct",
    "sglang": "Qwen/Qwen2.5-7B-Instruct",
}
_SMALL_OPEN_MODEL_RE = re.compile(
    r"(qwen|llama|phi|gemma|mistral|mixtral|deepseek|gpt-oss|yi-|command-r)",
    re.IGNORECASE,
)
_FRONTIER_CLOUD_RE = re.compile(
    r"(gpt-4|gpt-5|o1|o3|o4|claude-|gemini-|nemotron)",
    re.IGNORECASE,
)


class StrictConfigModel(BaseModel):
    """Base configuration model rejecting unknown fields loudly."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelEndpointConfig(StrictConfigModel):
    """Resolved LLM provider endpoint settings."""

    provider: ProviderName = "openai"
    model: str = "gpt-4.1-mini"
    api_key: str | None = None
    base_url: str | None = None


class ProfileSettings(StrictConfigModel):
    """Hardware- and model-tier-adaptive execution profile parameters (Spec §5.8)."""

    name: ProfileName
    concurrency: int
    suffix_budget_tokens: int
    max_output_tokens_reasoning: int
    max_output_tokens_strict: int
    merged_blind_audit: bool
    enable_voting: bool
    evse_top_k: int
    max_llm_calls: int
    time_budget_sec: int
    sandbox_rss_limit_mb: int
    sandbox_vmem_limit_mb: int
    enable_query_peer: bool


_PROFILE_TABLE: dict[ProfileName, ProfileSettings] = {
    "low_mem": ProfileSettings(
        name="low_mem",
        concurrency=1,
        suffix_budget_tokens=700,
        max_output_tokens_reasoning=1536,
        max_output_tokens_strict=512,
        merged_blind_audit=True,
        enable_voting=False,
        evse_top_k=3,
        max_llm_calls=28,
        time_budget_sec=300,
        sandbox_rss_limit_mb=256,
        sandbox_vmem_limit_mb=1536,
        enable_query_peer=False,
    ),
    "slm": ProfileSettings(
        name="slm",
        concurrency=6,
        suffix_budget_tokens=900,
        max_output_tokens_reasoning=2048,
        max_output_tokens_strict=512,
        merged_blind_audit=False,
        enable_voting=True,
        evse_top_k=8,
        max_llm_calls=80,
        time_budget_sec=300,
        sandbox_rss_limit_mb=512,
        sandbox_vmem_limit_mb=2048,
        enable_query_peer=True,
    ),
    "standard": ProfileSettings(
        name="standard",
        concurrency=6,
        suffix_budget_tokens=1200,
        max_output_tokens_reasoning=2560,
        max_output_tokens_strict=768,
        merged_blind_audit=True,
        enable_voting=False,
        evse_top_k=8,
        max_llm_calls=80,
        time_budget_sec=720,
        sandbox_rss_limit_mb=512,
        sandbox_vmem_limit_mb=2048,
        enable_query_peer=True,
    ),
}


class RuntimeConfig(StrictConfigModel):
    """Fully resolved runtime configuration passed across orchestrator, tools, and MCP server."""

    endpoint: ModelEndpointConfig
    profile: ProfileSettings
    enable_web_search: bool = False
    web_search_provider: str = "duckduckgo"
    workspace_root: Path | None = None
    data_dir: Path = Field(default_factory=lambda: Path(".coc"))
    r_max: int = 2
    c_max: int = 2
    max_hops: int = 2
    max_pair_exchanges: int = 3
    query_timeout_sec: float = 4.0
    sandbox_timeout_sec: int = 15


def get_profile_settings(name: ProfileName) -> ProfileSettings:
    """Return immutable profile settings for the requested profile name."""
    return _PROFILE_TABLE[name]


def detect_profile(
    base_url: str | None,
    model: str,
    provider: str | None = None,
) -> ProfileName:
    """Auto-detect execution profile (`low_mem`, `slm`, or `standard`) from endpoint and model."""
    normalized_url = (base_url or "").strip().lower()
    normalized_provider = (provider or "").strip().lower()
    normalized_model = model.strip()

    if any(hint in normalized_url for hint in _LOCAL_HOST_HINTS):
        return "low_mem"
    if normalized_provider == "ollama" and (
        not normalized_url or any(hint in normalized_url for hint in _LOCAL_HOST_HINTS)
    ):
        return "low_mem"

    if "trycloudflare.com" in normalized_url or normalized_provider in {"vllm", "sglang"}:
        return "slm"
    if _SMALL_OPEN_MODEL_RE.search(normalized_model) and not _FRONTIER_CLOUD_RE.search(
        normalized_model
    ):
        return "slm"

    return "standard"


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if not lowered:
            return None
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean value: {value!r}")
    return bool(value)


def _clean_env_val(raw: Any) -> str:
    """Return stripped env string, treating blank or unexpanded `${...}` templates as unset."""
    text = str(raw or "").strip()
    if text.startswith("${") and text.endswith("}"):
        return ""
    return text


def _infer_provider_from_env(env_map: Mapping[str, Any]) -> ProviderName:
    explicit = _clean_env_val(env_map.get("COC_LLM_PROVIDER"))
    if explicit:
        return explicit.lower()  # type: ignore[return-value] # reason: validated by ModelEndpointConfig
    if _clean_env_val(env_map.get("NVIDIA_API_KEY")) or _clean_env_val(env_map.get("NIM_API_KEY")):
        return "nvidia"
    if _clean_env_val(env_map.get("ANTHROPIC_API_KEY")):
        return "anthropic"
    if _clean_env_val(env_map.get("GEMINI_API_KEY")):
        return "gemini"
    if _clean_env_val(env_map.get("OPENROUTER_API_KEY")):
        return "openrouter"
    if _clean_env_val(env_map.get("OLLAMA_HOST")):
        return "ollama"
    return "openai"


def _pick_env_api_key(
    env_map: Mapping[str, Any],
    provider: str,
    *,
    allow_global_coc_key: bool = True,
) -> str | None:
    if allow_global_coc_key:
        global_key = _clean_env_val(env_map.get("COC_LLM_API_KEY"))
        if global_key:
            return global_key
    provider_key_map: dict[str, tuple[str, ...]] = {
        "nvidia": ("NVIDIA_API_KEY", "NIM_API_KEY"),
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "gemini": ("GEMINI_API_KEY",),
        "openrouter": ("OPENROUTER_API_KEY",),
    }
    for key_name in provider_key_map.get(provider, ()):
        cleaned = _clean_env_val(env_map.get(key_name))
        if cleaned:
            return cleaned
    return None


def _normalize_layer(layer: Mapping[str, Any] | None) -> dict[str, Any]:
    if not layer:
        return {}
    lowered_keys = {str(k).lower(): v for k, v in layer.items() if v is not None}
    alias_map = {
        "provider": ("provider", "x-llm-provider"),
        "model": ("model", "model_override", "x-llm-model"),
        "api_key": ("api_key", "x-llm-api-key"),
        "base_url": ("base_url", "x-llm-base-url"),
        "profile": ("profile", "x-llm-profile"),
        "enable_web_search": ("enable_web_search", "x-coc-web-search"),
        "web_search_provider": ("web_search_provider",),
        "workspace_root": ("workspace_root", "workspace_path", "x-coc-workspace-root"),
        "data_dir": ("data_dir",),
    }
    normalized: dict[str, Any] = {}
    for canonical, candidates in alias_map.items():
        for candidate in candidates:
            if candidate in lowered_keys and lowered_keys[candidate] is not None:
                val = lowered_keys[candidate]
                if isinstance(val, str) and not val.strip():
                    continue
                normalized[canonical] = val
                break
    return normalized


def resolve_config(
    *,
    env: Mapping[str, Any] | None = None,
    stored: Mapping[str, Any] | None = None,
    tool_args: Mapping[str, Any] | None = None,
    request_meta: Mapping[str, Any] | None = None,
) -> RuntimeConfig:
    """Resolve configuration with precedence: request_meta > tool_args > stored > env."""
    env_map: Mapping[str, Any] = os.environ if env is None else env
    inferred_provider = _infer_provider_from_env(env_map)

    env_base_url = _clean_env_val(env_map.get("COC_LLM_BASE_URL")) or (
        _clean_env_val(env_map.get("OLLAMA_HOST")) if inferred_provider == "ollama" else ""
    )
    env_model = _clean_env_val(env_map.get("COC_LLM_MODEL"))
    env_profile = _clean_env_val(env_map.get("COC_PROFILE")) or None
    env_ws_root = _clean_env_val(env_map.get("COC_WORKSPACE_ROOT")) or None
    env_data_dir = _clean_env_val(env_map.get("COC_DATA_DIR")) or None
    env_web_provider = _clean_env_val(env_map.get("COC_WEB_SEARCH_PROVIDER")) or "duckduckgo"

    merged: dict[str, Any] = {
        "provider": inferred_provider,
        "model": env_model or None,
        "base_url": env_base_url or None,
        "api_key": None,
        "profile": env_profile,
        "enable_web_search": _parse_bool(env_map.get("COC_ENABLE_WEB_SEARCH")),
        "web_search_provider": env_web_provider,
        "workspace_root": env_ws_root,
        "data_dir": env_data_dir,
    }

    allow_env_api_key = True
    for layer in (stored, tool_args, request_meta):
        norm = _normalize_layer(layer)
        # Clear provider-scoped fields when a higher layer switches provider without supplying them.
        if (
            "provider" in norm
            and str(norm["provider"]).strip().lower() != str(merged["provider"]).strip().lower()
        ):
            for scoped_key in ("api_key", "base_url", "model"):
                merged[scoped_key] = None
            allow_env_api_key = True
        if "base_url" in norm:
            prev_url = str(merged.get("base_url") or "").strip().rstrip("/")
            next_url = str(norm["base_url"]).strip().rstrip("/")
            if next_url != prev_url and "api_key" not in norm:
                merged["api_key"] = None
                allow_env_api_key = False
        merged.update(norm)

    final_provider = str(merged["provider"]).strip().lower()
    if merged.get("api_key") is None and allow_env_api_key:
        merged["api_key"] = _pick_env_api_key(
            env_map,
            final_provider,
            allow_global_coc_key=(final_provider == inferred_provider),
        )
    final_model = (
        str(merged["model"]).strip()
        if merged.get("model")
        else _DEFAULT_MODELS.get(final_provider, "gpt-4.1-mini")
    )

    endpoint = ModelEndpointConfig(
        provider=final_provider,  # type: ignore[arg-type] # reason: validated by Pydantic
        model=final_model,
        api_key=str(merged["api_key"]) if merged.get("api_key") is not None else None,
        base_url=str(merged["base_url"]) if merged.get("base_url") is not None else None,
    )

    if merged.get("profile"):
        raw_profile = str(merged["profile"]).strip().lower().replace("-", "_")
        if raw_profile not in _PROFILE_TABLE:
            raise ValueError(
                f"Unknown profile {merged['profile']!r}; expected one of {tuple(_PROFILE_TABLE)}"
            )
        profile_name: ProfileName = raw_profile  # type: ignore[assignment] # reason: validated against _PROFILE_TABLE
    else:
        profile_name = detect_profile(endpoint.base_url, endpoint.model, provider=endpoint.provider)
    profile = get_profile_settings(profile_name)

    enable_web_search = _parse_bool(merged.get("enable_web_search"))
    ws_root_raw = merged.get("workspace_root")
    ws_root = Path(ws_root_raw) if ws_root_raw is not None else None

    return RuntimeConfig(
        endpoint=endpoint,
        profile=profile,
        enable_web_search=bool(enable_web_search) if enable_web_search is not None else False,
        web_search_provider=str(merged.get("web_search_provider") or "duckduckgo"),
        workspace_root=ws_root,
        data_dir=Path(str(merged.get("data_dir") or ".coc")),
    )
