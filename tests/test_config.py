from pathlib import Path

import pytest

from chain_of_command.config import (
    detect_profile,
    resolve_config,
)


def test_byok_four_layer_precedence() -> None:
    env = {
        "COC_LLM_PROVIDER": "openai",
        "COC_LLM_MODEL": "gpt-4.1-mini",
        "OPENAI_API_KEY": "env-key",
        "COC_LLM_BASE_URL": "https://api.openai.com/v1",
        "COC_ENABLE_WEB_SEARCH": "false",
    }
    stored = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5",
        "api_key": "stored-key",
    }
    tool_args = {
        "model": "claude-opus-4-5",
        "enable_web_search": True,
        "workspace_path": "/tmp/coc_test_ws",
    }
    request_meta = {
        "X-LLM-API-Key": "header-key",
        "X-LLM-Model": None,  # None must NOT override tool_args!
    }

    cfg = resolve_config(
        env=env,
        stored=stored,
        tool_args=tool_args,
        request_meta=request_meta,
    )

    assert cfg.endpoint.provider == "anthropic"
    assert cfg.endpoint.model == "claude-opus-4-5"
    assert cfg.endpoint.api_key == "header-key"
    # Switching provider from openai -> anthropic must NOT inherit OpenAI's base_url!
    assert cfg.endpoint.base_url is None
    assert cfg.enable_web_search is True
    assert cfg.workspace_root == Path("/tmp/coc_test_ws")

    # Explicit base_url on the active provider still flows through layer precedence.
    cfg_same = resolve_config(
        env=env,
        stored={"base_url": "https://proxy.example.com/v1"},
        request_meta={"X-LLM-API-Key": "header-key"},
    )
    assert cfg_same.endpoint.provider == "openai"
    assert cfg_same.endpoint.base_url == "https://proxy.example.com/v1"


def test_profile_auto_detection() -> None:
    assert detect_profile("http://127.0.0.1:11434/v1", "qwen2.5:7b-instruct") == "low_mem"
    assert detect_profile("http://localhost:8080/v1", "llama-3.1-8b") == "low_mem"
    assert (
        detect_profile("https://abc-xyz.trycloudflare.com/v1", "Qwen/Qwen2.5-7B-Instruct") == "slm"
    )
    assert (
        detect_profile("https://openrouter.ai/api/v1", "meta-llama/llama-3.1-8b-instruct") == "slm"
    )
    assert detect_profile("https://api.openai.com/v1", "gpt-4.1", provider="openai") == "standard"
    assert detect_profile(None, "claude-sonnet-4-5", provider="anthropic") == "standard"


def test_profile_parameter_tables_and_offline_defaults() -> None:
    low = resolve_config(
        env={
            "COC_LLM_PROVIDER": "ollama",
            "COC_LLM_MODEL": "qwen2.5:7b-instruct",
            "COC_LLM_BASE_URL": "http://127.0.0.1:11434/v1",
        }
    )
    assert low.profile.name == "low_mem"
    assert low.profile.concurrency == 1
    assert low.profile.max_llm_calls == 28
    assert low.profile.evse_top_k == 3
    assert low.profile.merged_blind_audit is True
    assert low.profile.enable_voting is False
    assert low.profile.enable_query_peer is False
    assert low.profile.sandbox_rss_limit_mb == 256
    assert low.profile.sandbox_vmem_limit_mb == 1536
    assert low.enable_web_search is False
    assert low.workspace_root is None

    slm = resolve_config(
        env={
            "COC_LLM_PROVIDER": "vllm",
            "COC_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct",
            "COC_LLM_BASE_URL": "https://demo.trycloudflare.com/v1",
        }
    )
    assert slm.profile.name == "slm"
    assert slm.profile.concurrency == 6
    assert slm.profile.enable_voting is True
    assert slm.profile.evse_top_k == 8
    assert slm.profile.merged_blind_audit is False
    assert slm.profile.enable_query_peer is True
    assert slm.profile.sandbox_rss_limit_mb == 512
    assert slm.profile.sandbox_vmem_limit_mb == 2048

    std = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "COC_LLM_MODEL": "gpt-4.1",
            "OPENAI_API_KEY": "sk-test",
        }
    )
    assert std.profile.name == "standard"
    assert std.profile.concurrency == 6
    assert std.profile.enable_voting is False
    assert std.profile.evse_top_k == 8


def test_byok_provider_switch_never_leaks_other_provider_env_key_and_profile_validation() -> None:
    env = {
        "COC_LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-openai-secret",
        "ANTHROPIC_API_KEY": "sk-anthropic-secret",
        "COC_LLM_API_KEY": "coc-global-key",
    }
    # Switching to external vllm tunnel without explicit api_key must NOT leak OpenAI/global key
    vllm_cfg = resolve_config(
        env=env,
        tool_args={"provider": "vllm", "base_url": "https://demo.trycloudflare.com/v1"},
    )
    assert vllm_cfg.endpoint.provider == "vllm"
    assert vllm_cfg.endpoint.api_key is None

    # Switching to anthropic without explicit key uses ANTHROPIC_API_KEY (not OPENAI_API_KEY)
    ant_cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-openai-secret",
            "ANTHROPIC_API_KEY": "sk-ant",
        },
        tool_args={"provider": "anthropic", "model": "claude-sonnet-4-5"},
    )
    assert ant_cfg.endpoint.api_key == "sk-ant"

    # Hyphenated profile normalizes; invalid profile raises ValueError instead of raw KeyError
    hyphen_cfg = resolve_config(env={"COC_PROFILE": "low-mem"})
    assert hyphen_cfg.profile.name == "low_mem"

    with pytest.raises(ValueError, match="Unknown profile"):
        resolve_config(env={"COC_PROFILE": "typo_profile"})


def test_provider_switch_clears_base_url_picks_provider_model_and_validates_bool() -> None:
    # Switching from Ollama to Anthropic must not leak OLLAMA_HOST or force low_mem
    ant_from_ollama = resolve_config(
        env={"OLLAMA_HOST": "http://127.0.0.1:11434"},
        request_meta={"x-llm-provider": "anthropic", "x-llm-api-key": "sk-ant"},
    )
    assert ant_from_ollama.endpoint.provider == "anthropic"
    assert ant_from_ollama.endpoint.base_url is None
    assert ant_from_ollama.endpoint.model.startswith("claude-")
    assert ant_from_ollama.profile.name == "standard"

    # Non-OpenAI env key without COC_LLM_MODEL must NOT default to gpt-4.1-mini
    ant_env = resolve_config(env={"ANTHROPIC_API_KEY": "sk-ant"})
    assert ant_env.endpoint.provider == "anthropic"
    assert ant_env.endpoint.model != "gpt-4.1-mini"
    assert ant_env.endpoint.model.startswith("claude-")

    # Gemini defaults to active free-tier successor (not deprecated gemini-2.5-flash) and detects standard profile
    gem_env = resolve_config(env={"GEMINI_API_KEY": "k"})
    assert gem_env.endpoint.provider == "gemini"
    assert gem_env.endpoint.model == "gemini-3.5-flash-lite"
    assert gem_env.profile.name == "standard"
    assert detect_profile(None, "gemini-4-hydrogen", provider="gemini") == "standard"

    # OLLAMA_HOST in ambient shell must not leak into explicit openai provider
    oa_env = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OLLAMA_HOST": "http://127.0.0.1:11434"}
    )
    assert oa_env.endpoint.base_url is None

    # Blank whitespace keeps offline default (False); invalid bool strings raise ValueError
    assert resolve_config(env={"COC_ENABLE_WEB_SEARCH": "   "}).enable_web_search is False
    with pytest.raises(ValueError, match="Invalid boolean"):
        resolve_config(env={"COC_ENABLE_WEB_SEARCH": "disabled"})


def test_base_url_override_prevents_key_leak_and_blank_env_vars_normalize() -> None:
    env = {
        "COC_LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-server-secret",
        "COC_LLM_API_KEY": "coc-global-secret",
        "COC_LLM_BASE_URL": "https://api.openai.com/v1",
    }
    # Overriding base_url without supplying api_key in the same layer clears stored key & blocks env leak.
    overridden = resolve_config(
        env=env,
        stored={"api_key": "stored-key"},
        request_meta={"X-LLM-Base-Url": "https://untrusted.example.com/v1"},
    )
    assert overridden.endpoint.base_url == "https://untrusted.example.com/v1"
    assert overridden.endpoint.api_key is None

    # Same URL (modulo trailing slash) preserves key; overriding base_url + api_key together keeps new key.
    same_url = resolve_config(
        env=env,
        stored={"api_key": "stored-key"},
        tool_args={"base_url": "https://api.openai.com/v1/"},
    )
    assert same_url.endpoint.api_key == "stored-key"

    with_key = resolve_config(
        env=env,
        request_meta={
            "X-LLM-Base-Url": "https://proxy.example.com/v1",
            "X-LLM-API-Key": "client-key",
        },
    )
    assert with_key.endpoint.api_key == "client-key"

    # Blank/whitespace env vars never mount Path(".") or fail profile lookup.
    blank_cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "ollama",
            "COC_LLM_BASE_URL": "http://127.0.0.1:11434/v1",
            "COC_WORKSPACE_ROOT": "   ",
            "COC_PROFILE": "   ",
            "COC_DATA_DIR": "   ",
        }
    )
    assert blank_cfg.workspace_root is None
    assert blank_cfg.profile.name == "low_mem"
    assert blank_cfg.data_dir == Path(".coc")


def test_nvidia_nim_provider_env_auto_detection_and_isolation() -> None:
    # NVIDIA_API_KEY in .env auto-detects first-class nvidia provider with Nemotron default.
    nv_cfg = resolve_config(env={"NVIDIA_API_KEY": "nvapi-env-123"})
    assert nv_cfg.endpoint.provider == "nvidia"
    assert nv_cfg.endpoint.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert nv_cfg.endpoint.api_key == "nvapi-env-123"
    assert nv_cfg.endpoint.base_url is None
    assert nv_cfg.profile.name == "standard"

    # NIM_API_KEY alias also auto-detects nvidia cleanly.
    nim_cfg = resolve_config(env={"NIM_API_KEY": "nvapi-alias-456"})
    assert nim_cfg.endpoint.provider == "nvidia"
    assert nim_cfg.endpoint.api_key == "nvapi-alias-456"

    # Switching from openai -> nvidia uses NVIDIA_API_KEY without leaking OPENAI_API_KEY.
    switched = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-oa", "NVIDIA_API_KEY": "nvapi-k"},
        tool_args={"provider": "nvidia"},
    )
    assert switched.endpoint.provider == "nvidia"
    assert switched.endpoint.api_key == "nvapi-k"
    assert switched.endpoint.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"

    # Switching from nvidia -> openai never leaks NVIDIA_API_KEY.
    switched_back = resolve_config(
        env={"NVIDIA_API_KEY": "nvapi-only"},
        tool_args={"provider": "openai"},
    )
    assert switched_back.endpoint.provider == "openai"
    assert switched_back.endpoint.api_key is None

    # Nemotron cloud models stay standard even with llama in model ID, while local ollama stays low_mem.
    assert (
        detect_profile(None, "nvidia/llama-3.3-nemotron-super-49b-v1", provider="nvidia")
        == "standard"
    )
    assert detect_profile("http://127.0.0.1:11434/v1", "nemotron-mini:4b", provider="ollama") == (
        "low_mem"
    )

    # Unexpanded ${VAR:-} templates from .mcp.json are treated as unset, never as real keys/providers.
    mcp_template_cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "${COC_LLM_PROVIDER:-}",
            "COC_LLM_MODEL": "${COC_LLM_MODEL:-}",
            "NVIDIA_API_KEY": "${NVIDIA_API_KEY:-}",
            "OPENAI_API_KEY": "sk-real-key",
            "GEMINI_API_KEY": "${GEMINI_API_KEY:-}",
        }
    )
    assert mcp_template_cfg.endpoint.provider == "openai"
    assert mcp_template_cfg.endpoint.model == "gpt-4.1-mini"
    assert mcp_template_cfg.endpoint.api_key == "sk-real-key"
