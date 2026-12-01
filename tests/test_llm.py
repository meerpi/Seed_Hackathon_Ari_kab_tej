from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from chain_of_command.config import ModelEndpointConfig
from chain_of_command.contracts import LLMClientProtocol
from chain_of_command.graph.models import (
    ClaimNode,
    EpistemicTier,
    HesitationFlag,
    LLMResponse,
)
from chain_of_command.llm.client import LLMClient
from chain_of_command.llm.parser import extract_thought_and_payload, scan_thought_hesitation
from chain_of_command.llm.voting import first_to_ahead_by_k, is_red_flagged


def _mock_transport(
    handler: Any,
) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_llm_client_implements_frozen_protocol() -> None:
    client = LLMClient(ModelEndpointConfig(provider="openai", model="gpt-4.1", api_key="k"))
    assert isinstance(client, LLMClientProtocol)


async def test_vllm_thinking_off_and_reasoning_content_parsing() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode()))
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-8B",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Checking unit math.",
                                "content": "<think>Double-check 2+2.</think>Final answer: 4",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-8B",
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = LLMClient(
        ModelEndpointConfig(
            provider="vllm", model="Qwen/Qwen3-8B", base_url="http://vllm.local/v1"
        ),
        transport=_mock_transport(handler),
    )

    resp_default = await client.complete(
        [{"role": "user", "content": "2+2?"}], thinking_mode="default"
    )
    assert "chat_template_kwargs" not in seen_payloads[0]
    assert "response_format" not in seen_payloads[0]
    assert resp_default.thinking == "Checking unit math.\nDouble-check 2+2."
    assert resp_default.text == "Final answer: 4"

    await client.complete([{"role": "user", "content": "json"}], thinking_mode="off")
    assert seen_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in seen_payloads[1]


async def test_ollama_routes_to_native_api_chat_with_think_false() -> None:
    seen_urls: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "message": {
                    "role": "assistant",
                    "thinking": "Native ollama thought.",
                    "content": '{"status": "ready"}',
                },
                "prompt_eval_count": 31,
                "eval_count": 9,
                "done_reason": "stop",
            },
        )

    client = LLMClient(
        ModelEndpointConfig(
            provider="ollama",
            model="qwen3:8b",
            base_url="http://127.0.0.1:11434/v1",
        ),
        transport=_mock_transport(handler),
    )
    resp = await client.complete([{"role": "user", "content": "hi"}], thinking_mode="off")

    assert seen_urls[0] == "http://127.0.0.1:11434/api/chat"
    assert seen_payloads[0]["think"] is False
    assert seen_payloads[0]["stream"] is False
    assert resp.thinking == "Native ollama thought."
    assert resp.text == '{"status": "ready"}'
    assert resp.input_tokens == 31
    assert resp.output_tokens == 9


async def test_anthropic_wire_format_thinking_temperature_and_ephemeral_cache() -> None:
    seen_payloads: list[dict[str, Any]] = []
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        seen_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "thinking", "thinking": "Verify constraints."},
                    {"type": "text", "text": "Confirmed."},
                ],
                "usage": {"input_tokens": 100, "cache_read_input_tokens": 50, "output_tokens": 18},
                "stop_reason": "end_turn",
            },
        )

    client = LLMClient(
        ModelEndpointConfig(provider="anthropic", model="claude-sonnet-4-5", api_key="ant-key"),
        transport=_mock_transport(handler),
    )
    msgs = [
        {"role": "system", "content": "[STATIC PREFIX A + B]"},
        {"role": "user", "content": "Analyze"},
    ]
    resp = await client.complete(
        msgs,
        temperature=0.1,
        max_tokens=2048,
        thinking_mode="default",
        thinking_budget=1024,
    )

    assert seen_headers[0]["x-api-key"] == "ant-key"
    assert seen_payloads[0]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert seen_payloads[0]["temperature"] == 1.0
    assert seen_payloads[0]["system"] == [
        {
            "type": "text",
            "text": "[STATIC PREFIX A + B]",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert resp.thinking == "Verify constraints."
    assert resp.text == "Confirmed."
    assert resp.input_tokens == 150
    assert resp.output_tokens == 18

    await client.complete(msgs, temperature=0.1, max_tokens=512, thinking_mode="off")
    assert "thinking" not in seen_payloads[1]
    assert seen_payloads[1]["temperature"] == 0.1


async def test_gemini_wire_format_and_openai_reasoning_effort() -> None:
    gemini_payloads: list[dict[str, Any]] = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        gemini_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Internal thought", "thought": True},
                                {"text": "Final answer"},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12},
            },
        )

    g_client = LLMClient(
        ModelEndpointConfig(provider="gemini", model="gemini-2.5-flash", api_key="gem-key"),
        transport=_mock_transport(gemini_handler),
    )
    g_resp = await g_client.complete(
        [
            {"role": "system", "content": "[STATIC PREFIX A + B]"},
            {"role": "user", "content": "Solve"},
        ],
        thinking_mode="off",
    )
    assert gemini_payloads[0]["systemInstruction"] == {"parts": [{"text": "[STATIC PREFIX A + B]"}]}
    assert gemini_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert g_resp.thinking == "Internal thought"
    assert g_resp.text == "Final answer"

    openai_payloads: list[dict[str, Any]] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        openai_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "model": "o3-mini",
                "choices": [{"message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            },
        )

    o_client = LLMClient(
        ModelEndpointConfig(provider="openai", model="o3-mini", api_key="sk-test"),
        transport=_mock_transport(openai_handler),
    )
    await o_client.complete([{"role": "user", "content": "hi"}], thinking_mode="low")
    assert openai_payloads[0]["reasoning_effort"] == "low"
    assert openai_payloads[0]["max_completion_tokens"] == 1536


async def test_complete_json_with_repair_and_retry_on_429() -> None:
    calls: list[dict[str, Any]] = []
    attempt = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        body = json.loads(request.content.decode())
        calls.append(body)
        if attempt == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        if attempt == 2:
            # Truncated inside <think> with no JSON emitted
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-8B",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think>I am still calculating 21 * 2 = 42...",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 100},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-8B",
                "choices": [{"message": {"role": "assistant", "content": '{"answer": 42}'}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10},
            },
        )

    client = LLMClient(
        ModelEndpointConfig(
            provider="vllm", model="Qwen/Qwen3-8B", base_url="http://vllm.local/v1"
        ),
        transport=_mock_transport(handler),
        retry_delay=0.0,
    )
    resp, parsed = await client.complete_json_with_repair(
        [{"role": "user", "content": "Compute"}],
        max_tokens=1536,
        thinking_mode="default",
    )

    assert len(calls) == 3  # 1 failed 429 + 1 reasoning + 1 cheap repair
    assert calls[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls[2]["max_tokens"] == 512
    assert calls[2]["response_format"] == {"type": "json_object"}
    assert parsed.payload == {"answer": 42}
    assert parsed.thinking is not None and "42" in parsed.thinking
    assert resp.input_tokens == 80
    assert resp.output_tokens == 110


def test_extract_thought_and_payload_handles_unclosed_think_last_block_and_repairs() -> None:
    # 1. Unclosed <think> before fenced JSON block + trailing commas + single quotes
    resp_unclosed = LLMResponse(
        text=(
            "<think>Wait, let me check the rate...\n"
            "```json\n"
            "{'url': 'https://example.com/a//b', 'values': [1, 2,], 'note': “ok”,}\n"
            "```"
        )
    )
    parsed = extract_thought_and_payload(resp_unclosed)
    assert parsed.parse_error is None
    assert parsed.thinking == "Wait, let me check the rate..."
    assert parsed.payload == {
        "url": "https://example.com/a//b",
        "values": [1, 2],
        "note": "ok",
    }

    # 2. Last valid ===JSON=== or ```json block wins, plus // comments and raw newlines
    resp_multi = LLMResponse(
        text=(
            'Example sketch:\n```json\n{"draft": true}\n```\n'
            "Actual output:\n===JSON===\n"
            "{\n"
            "  // real delta\n"
            '  "summary": "line1\nline2",\n'
            '  "draft": false,\n'
            "}\n"
        )
    )
    parsed_multi = extract_thought_and_payload(resp_multi)
    assert parsed_multi.parse_error is None
    assert parsed_multi.payload == {"summary": "line1\nline2", "draft": False}

    # 3. Truncated JSON returns parse_error without crashing
    resp_trunc = LLMResponse(text='```json\n{"claims": [{"id": "C1"')
    parsed_trunc = extract_thought_and_payload(resp_trunc)
    assert parsed_trunc.payload is None
    assert parsed_trunc.parse_error is not None


def test_scan_thought_hesitation_detects_derived_guess_and_numeric_logprobs() -> None:
    thinking = (
        "Let's estimate the speedup. I'm guessing roughly 40% reduction in tail latency. "
        "Also the baseline cost is clearly stated."
    )
    derived_claim = ClaimNode(
        id="C1",
        text="Tail latency sees a 40% reduction.",
        epistemic_tier=EpistemicTier.DERIVED,
        supported_by=["E1"],
        owner_agent="spec_1",
    )
    assumption_claim = ClaimNode(
        id="C2",
        text="Tail latency sees a 40% reduction.",
        epistemic_tier=EpistemicTier.EXPLICIT_ASSUMPTION,
        supported_by=["A1"],
        owner_agent="spec_1",
    )
    unrelated_claim = ClaimNode(
        id="C3",
        text="Baseline server count is 12 nodes.",
        epistemic_tier=EpistemicTier.SOURCE_VERIFIED,
        supported_by=["P1"],
        owner_agent="spec_1",
    )

    flags = scan_thought_hesitation(thinking, [derived_claim, assumption_claim, unrelated_claim])
    assert len(flags) == 1
    assert isinstance(flags[0], HesitationFlag)
    assert flags[0].node_id == "C1"
    assert flags[0].severity == "hard"

    # Logprob margin check: ignore filler word "the", flag tight margin on numeric token "40"
    logprobs = [
        {
            "token": "the",
            "logprob": -0.7,
            "top_logprobs": [{"token": "the", "logprob": -0.7}, {"token": "a", "logprob": -0.72}],
        },
        {
            "token": "40",
            "logprob": -0.85,
            "top_logprobs": [{"token": "40", "logprob": -0.85}, {"token": "50", "logprob": -0.95}],
        },
    ]
    lp_flags = scan_thought_hesitation(None, [derived_claim, unrelated_claim], logprobs=logprobs)
    assert len(lp_flags) == 1
    assert lp_flags[0].node_id == "C1"


def test_maker_red_flagging_and_first_to_ahead_by_k() -> None:
    # >2.5x expected tokens -> flagged
    long_resp = LLMResponse(text='{"ok": true}', output_tokens=260)
    flagged, reason = is_red_flagged(long_resp, max_expected_tokens=100)
    assert flagged is True and reason is not None

    # Refusal -> flagged
    refusal_resp = LLMResponse(text="I cannot verify that figure.", output_tokens=8)
    flagged_ref, reason_ref = is_red_flagged(
        refusal_resp, max_expected_tokens=100, require_valid_payload=False
    )
    assert flagged_ref is True and reason_ref == "refusal"

    # Malformed JSON -> flagged when require_valid_payload=True
    bad_json_resp = LLMResponse(text="{broken", output_tokens=5)
    flagged_bad, _ = is_red_flagged(
        bad_json_resp, max_expected_tokens=100, require_valid_payload=True
    )
    assert flagged_bad is True

    # Valid concise JSON -> passes
    good_resp = LLMResponse(text='{"ok": true}', output_tokens=10)
    assert is_red_flagged(good_resp, max_expected_tokens=100) == (False, None)

    # Canonicalization prevents formatting split & waits for lead >= k
    assert first_to_ahead_by_k(['{"a": 1}', '{"b": 2}', '{"a": 1}'], k=2) is None
    winner = first_to_ahead_by_k(
        [
            '{"b": 2.0, "a": 1}',
            '{"a": 9}',
            '{"a": 1.0, "b": 2}',
            '{"a": 1, "b": 2.00}',
        ],
        k=2,
    )
    assert winner is not None
    assert json.loads(winner) == {"a": 1, "b": 2}
    with pytest.raises(ValueError):
        first_to_ahead_by_k(["a"], k=0)
