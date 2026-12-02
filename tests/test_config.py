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
