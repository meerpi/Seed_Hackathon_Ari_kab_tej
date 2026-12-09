from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from chain_of_command.config import ModelEndpointConfig, ProviderName
from chain_of_command.contracts import LLMClientProtocol
from chain_of_command.graph.models import (
    ClaimNode,
    EpistemicTier,
    HesitationFlag,
    LLMResponse,
)
from chain_of_command.llm.client import LLMClient, validate_endpoint_credentials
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


async def test_real_tcp_http_server_retries_and_fail_fast() -> None:
    seen_requests: list[tuple[str, str, dict[str, Any]]] = []
    call_count = 0

    async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal call_count
        call_count += 1
        head_raw = await reader.readuntil(b"\r\n\r\n")
        lines = head_raw.decode("utf-8").split("\r\n")
        method, path, _ = lines[0].split(" ", 2)
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        body = json.loads((await reader.readexactly(length)).decode("utf-8")) if length else {}
        seen_requests.append((method, path, body))

        if call_count == 1:
            resp_bytes = b'{"error": "temporary"}'
            status = "503 Service Unavailable"
        elif path == "/fail401/chat/completions":
            resp_bytes = b'{"error": "unauthorized"}'
            status = "401 Unauthorized"
        else:
            resp_bytes = json.dumps(
                {
                    "model": "Qwen/Qwen3-8B",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "TCP check.",
                                "content": "{'status': 'ok',}",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                }
            ).encode("utf-8")
            status = "200 OK"

        writer.write(
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(resp_bytes)}\r\n"
            f"Connection: close\r\n\r\n".encode("ascii")
            + resp_bytes
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        # 1) Real TCP roundtrip: 503 retries once -> 200 -> deterministic JSON repair skips extra LLM call
        async with LLMClient(
            ModelEndpointConfig(
                provider="sglang",
                model="Qwen/Qwen3-8B",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="tok",
            ),
            retry_delay=0.01,
        ) as client:
            resp, parsed = await client.complete_json_with_repair(
                [{"role": "user", "content": "ping"}],
                thinking_mode="off",
            )
            assert len(seen_requests) == 2
            assert seen_requests[1][1] == "/v1/chat/completions"
            assert seen_requests[1][2]["chat_template_kwargs"] == {"enable_thinking": False}
            assert resp.thinking == "TCP check."
            assert parsed.payload == {"status": "ok"}

        # 2) 401 fails fast on first attempt (no retry)
        async with LLMClient(
            ModelEndpointConfig(
                provider="openai",
                model="gpt-4.1",
                base_url=f"http://127.0.0.1:{port}/fail401",
                api_key="bad",
            ),
            retry_delay=0.01,
        ) as bad_client:
            before = call_count
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await bad_client.complete([{"role": "user", "content": "hi"}], expect_logprobs=True)
            assert exc_info.value.response.status_code == 401
            assert call_count == before + 1
            assert seen_requests[-1][2]["logprobs"] is True
    finally:
        server.close()
        await server.wait_closed()


def test_parser_handles_apostrophes_non_json_braces_and_scaled_decimal_hesitation() -> None:
    prose = LLMResponse(
        text='Here\'s what I found:\n{"ok": true}\nSide note: {not valid json at all}'
    )
    parsed = extract_thought_and_payload(prose)
    assert parsed.parse_error is None
    assert parsed.payload == {"ok": True}

    thinking = "I'm guessing roughly 99.9% uptime and probably around $1.2M total cost."
    claims = [
        {"id": "C1", "text": "Service SLA reaches 99.9%.", "epistemic_tier": "DERIVED"},
        {"id": "C2", "text": "Total cost is $1,200,000.", "epistemic_tier": "COMPUTED"},
    ]
    flags = scan_thought_hesitation(
        thinking,
        claims,
        logprobs=[
            {"token": "99.9", "logprob": -0.5, "top_logprobs": {"99.9": -0.5, "99.5": -0.7}},
        ],
    )
    assert {f.node_id for f in flags} == {"C1", "C2"}


def test_voting_edge_cases_and_fenced_ballot_canonicalization() -> None:
    assert is_red_flagged(LLMResponse(text="   "), max_expected_tokens=50) == (True, "empty_output")
    # output_tokens=0 falls back to len(text)//4 (>2.5 * 10 = 25 tokens -> >=104 chars)
    flagged, reason = is_red_flagged(
        LLMResponse(text='{"x": "' + "a" * 110 + '"}', output_tokens=0),
        max_expected_tokens=10,
    )
    assert flagged is True and reason is not None and reason.startswith("excess_length")
    assert is_red_flagged(
        LLMResponse(text="I don't know the exact value."),
        max_expected_tokens=50,
        require_valid_payload=False,
    ) == (True, "refusal")

    winner = first_to_ahead_by_k(
        ['```json\n{"b": 2, "a": 1.0}\n```', '{"a": 1, "b": 2.0}'],
        k=2,
    )
    assert winner == '{"a":1,"b":2}'


async def test_audit_fixes_anthropic_haiku_cache_limit_vllm_reasoning_and_ollama_json_repair() -> (
    None
):
    anthropic_payloads: list[dict[str, Any]] = []

    def ant_handler(request: httpx.Request) -> httpx.Response:
        anthropic_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    ant_client = LLMClient(
        ModelEndpointConfig(provider="anthropic", model="claude-3-5-haiku-latest", api_key="k"),
        transport=_mock_transport(ant_handler),
    )
    # Default call on non-thinking Haiku with >4 system blocks must NOT force thinking or >4 cache_control blocks
    sys_msgs = [{"role": "system", "content": f"sys {i}"} for i in range(6)]
    await ant_client.complete([*sys_msgs, {"role": "user", "content": "hi"}], temperature=0.2)
    assert "thinking" not in anthropic_payloads[0]
    assert anthropic_payloads[0]["temperature"] == 0.2
    cached_blocks = [b for b in anthropic_payloads[0]["system"] if "cache_control" in b]
    assert len(cached_blocks) == 1 and cached_blocks[0]["text"] == "sys 5"

    # Newer vLLM exposes `message.reasoning` instead of `reasoning_content`
    vllm_client = LLMClient(
        ModelEndpointConfig(
            provider="vllm", model="Qwen/Qwen3-8B", base_url="http://vllm.local/v1"
        ),
        transport=_mock_transport(
            lambda _: httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-8B",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning": "New vLLM field",
                                "content": "ok",
                            }
                        }
                    ],
                },
            )
        ),
    )
    v_resp = await vllm_client.complete([{"role": "user", "content": "hi"}])
    assert v_resp.thinking == "New vLLM field"

    # Ollama repair path sets native `"format": "json"` on /api/chat
    ollama_payloads: list[dict[str, Any]] = []

    def ol_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        ollama_payloads.append(body)
        if len(ollama_payloads) == 1:
            return httpx.Response(200, json={"message": {"content": "no json yet"}})
        return httpx.Response(200, json={"message": {"content": '{"fixed": true}'}})

    ol_client = LLMClient(
        ModelEndpointConfig(provider="ollama", model="qwen3:8b", base_url="http://127.0.0.1:11434"),
        transport=_mock_transport(ol_handler),
    )
    _, parsed = await ol_client.complete_json_with_repair([{"role": "user", "content": "hi"}])
    assert parsed.payload == {"fixed": True}
    assert "format" not in ollama_payloads[0]
    assert ollama_payloads[1]["format"] == "json"
    assert ollama_payloads[1]["think"] is False


def test_audit_fixes_parser_trailing_prose_stray_brace_and_hesitation_precision() -> None:
    # #5: Unclosed ===JSON=== block followed by trailing prose must still parse
    resp_trailing = LLMResponse(
        text='===JSON===\n{"answer": 42}\nHope that helps! Note: see section {1}.'
    )
    parsed_trailing = extract_thought_and_payload(resp_trailing)
    assert parsed_trailing.parse_error is None
    assert parsed_trailing.payload == {"answer": 42}

    # #6: Stray unmatched `{` in prose before raw JSON object must not swallow valid JSON
    resp_stray = LLMResponse(text='Set {x in domain\n{"answer": 7}')
    parsed_stray = extract_thought_and_payload(resp_stray)
    assert parsed_stray.parse_error is None
    assert parsed_stray.payload == {"answer": 7}

    # #10: Generic single word ("server") in speculative sentence must NOT flag grounded COMPUTED numeric claim
    thinking = "I'm guessing server latency is roughly 50ms. Next let's verify server cost."
    claims = [
        ClaimNode(
            id="C_cost",
            text="Total server cost is $500.",
            epistemic_tier=EpistemicTier.COMPUTED,
            supported_by=["E1"],
            owner_agent="spec_1",
        )
    ]
    assert scan_thought_hesitation(thinking, claims) == []
    # Schema meta-planning phrasing must not flag verified claims either
    assert (
        scan_thought_hesitation(
            "Maybe I should note that server cost is $500? Decisions: maybe a decision on $500.",
            claims,
        )
        == []
    )


async def test_audit2_client_anthropic_alternation_empty_repair_gemini_system_only_and_retry_after() -> (
    None
):
    # Anthropic consecutive user messages merge cleanly, and empty repair snippet never sends ""
    ant_bodies: list[dict[str, Any]] = []

    def ant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        ant_bodies.append(body)
        if len(ant_bodies) == 1:
            return httpx.Response(200, json={"content": [{"type": "text", "text": ""}]})
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": true}'}]})

    ant = LLMClient(
        ModelEndpointConfig(provider="anthropic", model="claude-sonnet-4-5", api_key="k"),
        transport=_mock_transport(ant_handler),
    )
    _, parsed = await ant.complete_json_with_repair(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "part 1"},
            {"role": "user", "content": "part 2"},
        ]
    )
    assert parsed.payload == {"ok": True}
    assert len(ant_bodies[0]["messages"]) == 1
    assert "part 1" in ant_bodies[0]["messages"][0]["content"]
    assert "part 2" in ant_bodies[0]["messages"][0]["content"]
    # Repair call must strictly alternate user/assistant/user with non-empty content
    repair_msgs = ant_bodies[1]["messages"]
    assert [m["role"] for m in repair_msgs] == ["user", "assistant", "user"]
    assert all(m["content"].strip() for m in repair_msgs)

    # Gemini system-only call injects non-empty user contents instead of sending contents=[]
    gem_bodies: list[dict[str, Any]] = []

    def gem_handler(request: httpx.Request) -> httpx.Response:
        gem_bodies.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    gem = LLMClient(
        ModelEndpointConfig(provider="gemini", model="gemini-2.5-flash", api_key="k"),
        transport=_mock_transport(gem_handler),
    )
    await gem.complete([{"role": "system", "content": "Only system"}])
    assert len(gem_bodies[0]["contents"]) == 1
    assert gem_bodies[0]["contents"][0]["role"] == "user"

    # Retry-After header on HTTP 429 succeeds cleanly without choking on non-numeric values
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )

    oa = LLMClient(
        ModelEndpointConfig(provider="openai", model="gpt-4.1-mini", api_key="k"),
        retry_delay=0.0,
        transport=_mock_transport(retry_handler),
    )
    resp = await oa.complete([{"role": "user", "content": "hi"}])
    assert resp.text == "ok"
    assert attempts == 2


async def test_audit3_repair_system_only_user_first_gemini_models_url_apostrophe_and_units() -> (
    None
):
    from chain_of_command.llm.parser import repair_json_text

    # 1. Anthropic & Gemini repair on system-only calls must prepend user turn before assistant/model
    for prov, model in [("anthropic", "claude-sonnet-4-5"), ("gemini", "gemini-2.5-flash")]:
        payloads: list[dict[str, Any]] = []
        urls: list[str] = []

        def _handler(
            request: httpx.Request,
            *,
            p: str = prov,
            seen_urls: list[str] = urls,
            seen_payloads: list[dict[str, Any]] = payloads,
        ) -> httpx.Response:
            seen_urls.append(str(request.url))
            seen_payloads.append(json.loads(request.content.decode()))
            first = len(seen_payloads) == 1
            txt = "not json" if first else '{"ok": true}'
            if p == "anthropic":
                return httpx.Response(200, json={"content": [{"type": "text", "text": txt}]})
            return httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": txt}]}}]}
            )

        kwargs: dict[str, Any] = {"provider": prov, "model": model, "api_key": "k"}
        if prov == "gemini":
            kwargs["base_url"] = "https://generativelanguage.googleapis.com/v1beta/models"
        async with LLMClient(
            ModelEndpointConfig(**kwargs), transport=_mock_transport(_handler)
        ) as client:
            _, parsed = await client.complete_json_with_repair(
                [{"role": "system", "content": "Return JSON."}],
                thinking_mode="off",
            )
        assert parsed.payload == {"ok": True}
        if prov == "anthropic":
            roles = [m["role"] for m in payloads[1]["messages"]]
            assert roles[0] == "user"
            assert roles == ["user", "assistant", "user"]
        else:
            roles = [c["role"] for c in payloads[1]["contents"]]
            assert roles[0] == "user"
            assert roles == ["user", "model", "user"]
            assert "/models/models/" not in urls[0]
            assert urls[0].endswith("/v1beta/models/gemini-2.5-flash:generateContent")

    # Gemini low thinking sets includeThoughts so live thought traces populate LLMResponse.thinking
    gem_think_bodies: list[dict[str, Any]] = []
    gem_think = LLMClient(
        ModelEndpointConfig(provider="gemini", model="gemini-2.5-flash", api_key="k"),
        transport=_mock_transport(
            lambda r: (
                gem_think_bodies.append(json.loads(r.content.decode())),
                httpx.Response(
                    200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
                ),
            )[1]
        ),
    )
    await gem_think.complete([{"role": "user", "content": "hi"}], thinking_mode="low")
    await gem_think.aclose()
    assert gem_think_bodies[0]["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 1024,
        "includeThoughts": True,
    }

    # Gemini 3.x/4 models must emit thinkingLevel instead of deprecated thinkingBudget
    gem34_cases: list[tuple[str, Any, int | None, dict[str, Any]]] = [
        ("gemini-3.5-flash-lite", "off", None, {"thinkingLevel": "minimal"}),
        ("gemini-3.5-flash-lite", "default", None, {"includeThoughts": True}),
        ("gemini-4-hydrogen", "off", None, {"thinkingLevel": "low"}),
        ("gemini-4-hydrogen", "low", None, {"thinkingLevel": "low", "includeThoughts": True}),
        ("gemini-4-hydrogen", "default", 9000, {"thinkingLevel": "high", "includeThoughts": True}),
        ("gemini-3.8-flash", "default", None, {"includeThoughts": True}),
    ]
    for gem_model, t_mode, t_budget, expected_cfg in gem34_cases:
        seen_bodies: list[dict[str, Any]] = []
        async with LLMClient(
            ModelEndpointConfig(provider="gemini", model=gem_model, api_key="k"),
            transport=_mock_transport(
                lambda r, store=seen_bodies: (
                    store.append(json.loads(r.content.decode())),
                    httpx.Response(
                        200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
                    ),
                )[1]
            ),
        ) as g34:
            await g34.complete(
                [{"role": "user", "content": "hi"}],
                thinking_mode=t_mode,
                thinking_budget=t_budget,
            )
        assert seen_bodies[0]["generationConfig"]["thinkingConfig"] == expected_cfg

    # 2. repair_json_text must clean \' inside double-quoted JSON strings
    raw_escaped = r'{"text": "don\'t fail on escaped apostrophes"}'
    assert json.loads(repair_json_text(raw_escaped)) == {
        "text": "don't fail on escaped apostrophes"
    }

    # 3. scan_thought_hesitation must catch numbers with attached units (e.g. 40ms, 30s)
    unit_flags = scan_thought_hesitation(
        "Wait, I'm guessing latency is around 40ms with a 30s timeout.",
        [
            ClaimNode(
                id="C_lat",
                text="Latency 40ms.",
                epistemic_tier=EpistemicTier.COMPUTED,
                owner_agent="spec_1",
            )
        ],
    )
    assert [f.node_id for f in unit_flags] == ["C_lat"]


def test_parser_linear_on_unclosed_braces_and_retry_after_window() -> None:
    import time

    from chain_of_command.llm.client import _parse_retry_after

    pathological = ("{unclosed " * 2500) + '{"ok": true}'
    t0 = time.perf_counter()
    parsed = extract_thought_and_payload(LLMResponse(text=pathological))
    elapsed = time.perf_counter() - t0
    assert parsed.payload == {"ok": True}
    assert elapsed < 0.2

    # Single-quoted JSON inside prose still parses cleanly alongside nested brace inside quotes
    sq = extract_thought_and_payload(LLMResponse(text="Note: don't fail {'a': '}', 'b': 2}"))
    assert sq.payload == {"a": "}", "b": 2}

    assert _parse_retry_after("18") == 18.0
    assert _parse_retry_after("120") == 30.0


async def test_nvidia_nim_thinking_off_and_length_truncated_json_repair() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Long chain of thought that hit length cap.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 2560},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"decomposable": true, "tasks": [{"task_id": "T1"}]}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 140, "completion_tokens": 40},
            },
        )

    async with LLMClient(
        ModelEndpointConfig(
            provider="openai",
            model="nvidia/nemotron-3.5-super-vl-120b-a12b",
            api_key="nvapi-test",
            base_url="https://integrate.api.nvidia.com/v1",
        ),
        transport=_mock_transport(handler),
        retry_delay=0.0,
    ) as client:
        resp, parsed = await client.complete_json_with_repair(
            [{"role": "user", "content": "Plan tasks"}],
            max_tokens=2560,
            thinking_mode="low",
        )

    assert len(seen_payloads) == 2
    assert seen_payloads[0]["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_budget": 256,
    }
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}
    assert seen_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_payloads[1]["max_tokens"] == 3072
    assert seen_payloads[1]["response_format"] == {"type": "json_object"}
    assert parsed.payload == {"decomposable": True, "tasks": [{"task_id": "T1"}]}
    assert parsed.thinking is not None and "length cap" in parsed.thinking
    assert resp.output_tokens == 2600


async def test_parser_truncated_nested_json_inner_backticks_and_max_tokens_repair() -> None:
    # 1. Truncated outer JSON with closed nested object must fail (not return inner dict),
    #    even when preceded by an earlier valid fenced block.
    trunc_fenced = extract_thought_and_payload(
        LLMResponse(
            text=(
                '```json\n{"example": 1}\n```\n'
                '```json\n{"draft_text": "hi", "delta": {"figures": [{"id": "F1"}, {"id": "F2"'
            )
        )
    )
    assert trunc_fenced.payload is None
    assert trunc_fenced.parse_error is not None

    trunc_raw = extract_thought_and_payload(
        LLMResponse(text='{"draft_text": "hi", "delta": {"figures": [{"id": "F1"}')
    )
    assert trunc_raw.payload is None
    assert trunc_raw.parse_error is not None

    # 2. Fenced JSON containing inner triple backticks inside a string recovers full outer dict.
    inner_bt = extract_thought_and_payload(
        LLMResponse(
            text=(
                "```json\n"
                '{"draft_text": "Example:\\n```python\\nprint(1)\\n```\\nDone.", "ok": true}\n'
                "```"
            )
        )
    )
    assert inner_bt.parse_error is None
    assert inner_bt.payload == {
        "draft_text": "Example:\n```python\nprint(1)\n```\nDone.",
        "ok": True,
    }

    # 3. Gemini MAX_TOKENS & Anthropic max_tokens expand repair token budget on empty output.
    cases: tuple[tuple[ProviderName, str, dict[str, Any], tuple[str, ...]], ...] = (
        (
            "gemini",
            "gemini-2.5-flash",
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "thinking...", "thought": True}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ]
            },
            ("generationConfig", "maxOutputTokens"),
        ),
        (
            "anthropic",
            "claude-sonnet-4-5",
            {
                "content": [{"type": "thinking", "thinking": "thinking..."}],
                "stop_reason": "max_tokens",
            },
            ("max_tokens",),
        ),
    )
    for provider, model, first_resp, token_key in cases:
        seen: list[dict[str, Any]] = []

        def _handler(
            request: httpx.Request,
            *,
            p: str = provider,
            first: dict[str, Any] = first_resp,
            store_seen: list[dict[str, Any]] = seen,
        ) -> httpx.Response:
            store_seen.append(json.loads(request.content.decode()))
            if len(store_seen) == 1:
                return httpx.Response(200, json=first)
            if p == "gemini":
                return httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]},
                )
            return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": true}'}]})

        async with LLMClient(
            ModelEndpointConfig(provider=provider, model=model, api_key="k"),
            transport=_mock_transport(_handler),
        ) as client:
            _, parsed = await client.complete_json_with_repair(
                [{"role": "user", "content": "Solve"}],
                max_tokens=2048,
            )
        assert parsed.payload == {"ok": True}
        repair_body = seen[1]
        for k in token_key:
            repair_body = repair_body[k]
        assert repair_body == 3072

    # 4. Partial truncated JSON on length limit also gets expanded repair token budget (3072).
    partial_seen: list[dict[str, Any]] = []

    def _partial_handler(request: httpx.Request) -> httpx.Response:
        partial_seen.append(json.loads(request.content.decode()))
        if len(partial_seen) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"draft_text": "partial'},
                            "finish_reason": "length",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}]},
        )

    async with LLMClient(
        ModelEndpointConfig(provider="openai", model="gpt-4o", api_key="k"),
        transport=_mock_transport(_partial_handler),
    ) as partial_client:
        _, partial_parsed = await partial_client.complete_json_with_repair(
            [{"role": "user", "content": "Solve"}],
            max_tokens=2048,
        )
    assert partial_parsed.payload == {"ok": True}
    assert partial_seen[1]["max_tokens"] == 3072


async def test_anthropic_and_gemini_provider_wire_edge_cases() -> None:
    """Verify Anthropic min thinking budget, cache breakpoint, Gemini 2.5 Pro/2.0 & models/ prefix."""
    ant_seen: list[dict[str, Any]] = []
    ant_headers: list[dict[str, str]] = []

    def _ant_handler(request: httpx.Request) -> httpx.Response:
        ant_headers.append(dict(request.headers))
        ant_seen.append(json.loads(request.content.decode()))
        if len(ant_seen) == 1:
            return httpx.Response(200, json={"content": [{"type": "text", "text": "not json"}]})
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": true}'}]})

    async with LLMClient(
        ModelEndpointConfig(provider="anthropic", model="claude-sonnet-4-5", api_key="ant-key"),
        transport=_mock_transport(_ant_handler),
    ) as ant_client:
        # Budget < 1024 clamps up to 1024 cleanly
        _, parsed = await ant_client.complete_json_with_repair(
            [
                {"role": "system", "content": "Static system prefix."},
                {"role": "user", "content": "Solve"},
            ],
            max_tokens=512,
        )
        assert parsed.payload == {"ok": True}
        assert ant_headers[0]["x-api-key"] == "ant-key"
        assert ant_seen[0]["thinking"]["budget_tokens"] == 1024
        assert ant_seen[0]["max_tokens"] == 1280
        # Repair turn marks cache_control on the static prefix block, not the appended JSON hint
        assert ant_seen[1]["system"][0].get("cache_control") == {"type": "ephemeral"}
        assert "cache_control" not in ant_seen[1]["system"][-1]

        sub_resp = await ant_client.complete(
            [{"role": "user", "content": "Small budget"}],
            thinking_budget=256,
            max_tokens=512,
        )
        assert sub_resp.model == "claude-sonnet-4-5"
        assert ant_seen[-1]["thinking"]["budget_tokens"] == 1024

    gem_urls: list[str] = []
    gem_payloads: list[dict[str, Any]] = []

    def _gem_handler(request: httpx.Request) -> httpx.Response:
        gem_urls.append(str(request.url))
        gem_payloads.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    async with LLMClient(
        ModelEndpointConfig(
            provider="gemini", model="models/gemini-2.5-pro", api_key="gem-pro-key"
        ),
        transport=_mock_transport(_gem_handler),
    ) as gem_pro:
        await gem_pro.complete([{"role": "user", "content": "hi"}], thinking_mode="off")
    assert gem_urls[0].endswith("/v1beta/models/gemini-2.5-pro:generateContent")
    assert "/models/models/" not in gem_urls[0]
    assert gem_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 128}

    gem20_payloads: list[dict[str, Any]] = []
    async with LLMClient(
        ModelEndpointConfig(provider="gemini", model="gemini-2.0-flash", api_key="gem-20-key"),
        transport=_mock_transport(
            lambda req: (
                gem20_payloads.append(json.loads(req.content.decode())),
                httpx.Response(400, json={"error": {"message": "bad payload"}}),
            )[1]
        ),
        retry_delay=0.0,
    ) as gem_20:
        with pytest.raises(httpx.HTTPStatusError, match="bad payload"):
            await gem_20.complete([{"role": "user", "content": "hi"}], thinking_mode="off")
    assert "thinkingConfig" not in gem20_payloads[0]["generationConfig"]


@pytest.mark.asyncio
async def test_audit_hardening_llm_thinking_repair_count_smart_quotes_and_bpe_logprobs() -> None:
    """Verify gemini-2.0 thinking guard, last_repair_calls tracking, smart quotes JSON repair, and BPE logprob merge."""
    import json
    from unittest.mock import AsyncMock, patch

    from chain_of_command.config import ModelEndpointConfig
    from chain_of_command.graph.models import ClaimNode, EpistemicTier, LLMResponse
    from chain_of_command.llm.client import LLMClient, _gemini_thinking_config
    from chain_of_command.llm.parser import extract_thought_and_payload, scan_thought_hesitation

    # 1. gemini-2.0 models must not receive thinkingConfig for thinking_mode="low".
    assert (
        _gemini_thinking_config("gemini-2.0-flash", thinking_mode="low", thinking_budget=None)
        is None
    )
    assert (
        _gemini_thinking_config("gemini-2.5-flash", thinking_mode="low", thinking_budget=None)
        is not None
    )

    # 2. Smart-quoted JSON parses cleanly; incomplete nested JSON with outer key is not closed falsely.
    smart = "{\u201canswer\u201d: \u201cok\u201d}"
    parsed_smart = extract_thought_and_payload(LLMResponse(text=smart, model="m"))
    assert parsed_smart.payload == {"answer": "ok"}

    # 3. BPE split numeric logprobs ('42', '.', '5') merge into 42.5 match against claim.
    claims = [
        ClaimNode(
            id="C1",
            text="Error rate is 42.5%.",
            epistemic_tier=EpistemicTier.DERIVED,
            owner_agent="spec_1",
        )
    ]
    logprobs = [
        {
            "token": "42",
            "top_logprobs": [{"token": "42", "logprob": -0.1}, {"token": "40", "logprob": -2.5}],
        },
        {
            "token": ".",
            "top_logprobs": [{"token": ".", "logprob": -0.05}, {"token": ",", "logprob": -3.0}],
        },
        {
            "token": "5",
            "top_logprobs": [{"token": "5", "logprob": -0.7}, {"token": "6", "logprob": -0.8}],
        },
    ]
    flags = scan_thought_hesitation("", claims, logprobs=logprobs)
    assert len(flags) == 1 and flags[0].node_id == "C1"

    # 4. complete_json_with_repair tracks last_repair_calls accurately.
    client = LLMClient(
        ModelEndpointConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test")
    )
    try:
        with patch.object(
            client,
            "_complete_raw",
            new=AsyncMock(
                side_effect=[
                    LLMResponse(
                        text="not json", model="gpt-4o-mini", input_tokens=5, output_tokens=5
                    ),
                    LLMResponse(
                        text=json.dumps({"fixed": True}),
                        model="gpt-4o-mini",
                        input_tokens=4,
                        output_tokens=4,
                    ),
                ]
            ),
        ):
            _resp, parsed = await client.complete_json_with_repair(
                [{"role": "user", "content": "hi"}]
            )
            assert parsed.payload == {"fixed": True}
            assert client.last_repair_calls == 1
    finally:
        await client.aclose()


async def test_first_class_nvidia_provider_defaults_to_nim_url_and_thinking_budget() -> None:
    seen_urls: list[str] = []
    seen_auth: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_auth.append(request.headers.get("authorization", ""))
        seen_payloads.append(json.loads(request.content.decode()))
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "non-json prose",
                                "reasoning_content": "Checked numbers.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10},
            },
        )

    endpoint = ModelEndpointConfig(
        provider="nvidia",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        api_key="nvapi-first-class",
    )
    validate_endpoint_credentials(endpoint)

    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        validate_endpoint_credentials(
            ModelEndpointConfig(
                provider="nvidia",
                model="nvidia/nemotron-3.5-super-vl-120b-a12b",
                api_key=None,
            )
        )

    async with LLMClient(endpoint, transport=_mock_transport(handler), retry_delay=0.0) as client:
        resp, parsed = await client.complete_json_with_repair(
            [{"role": "user", "content": "Return JSON"}],
            max_tokens=1024,
            thinking_mode="low",
        )

    assert seen_urls == [
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "https://integrate.api.nvidia.com/v1/chat/completions",
    ]
    assert seen_auth == ["Bearer nvapi-first-class", "Bearer nvapi-first-class"]
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}
    assert seen_payloads[0]["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_budget": 256,
    }
    assert seen_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert parsed.payload == {"ok": True}
    assert resp.thinking == "Checked numbers."
