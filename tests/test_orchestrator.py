"""End-to-end TDD tests for Task 9: Lead, Specialist, Synthesizer, DAGScheduler & RunOrchestrator."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from chain_of_command.config import RuntimeConfig, resolve_config
from chain_of_command.contracts import OrchestratorProtocol, ThinkingMode
from chain_of_command.graph.models import LLMResponse, ParsedOutput, RunState, TaskStatus
from chain_of_command.graph.store import RunStore
from chain_of_command.llm.parser import extract_thought_and_payload
from chain_of_command.scheduler.orchestrator import RunOrchestrator
from chain_of_command.tools.workspace import WorkspaceTools


class _RoutingScriptLLM:
    """Deterministic `LLMClientProtocol` router inspecting roles/prompts to drive full DAG flows."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], ThinkingMode, int], str],
    ) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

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
        text = self._responder(messages, thinking_mode, len(self.calls))
        if asyncio.iscoroutine(text):
            text = await text
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "expect_logprobs": expect_logprobs,
                "thinking_mode": thinking_mode,
                "thinking_budget": thinking_budget,
            }
        )
        return LLMResponse(
            text=str(text),
            input_tokens=40,
            output_tokens=max(1, len(str(text)) // 4),
            model="scripted-test",
        )

    async def complete_json_with_repair(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1536,
        thinking_mode: ThinkingMode = "default",
    ) -> tuple[LLMResponse, ParsedOutput]:
        resp = await self.complete(
            messages,
            max_tokens=max_tokens,
            thinking_mode=thinking_mode,
        )
        parsed = extract_thought_and_payload(resp)
        return resp, parsed


def test_orchestrator_satisfies_protocol_and_no_heavy_imports(tmp_path: Path) -> None:
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    store = RunStore(tmp_path / "proto.db")
    try:
        orch = RunOrchestrator(cfg, store)
        assert isinstance(orch, OrchestratorProtocol)
        assert "sympy" not in sys.modules
        assert "z3" not in sys.modules
    finally:
        store.close()


@pytest.mark.asyncio
async def test_low_mem_non_decomposable_runs_unified_specialist_and_merged_audit(
    tmp_path: Path,
) -> None:
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "ollama",
            "COC_LLM_MODEL": "qwen2.5:7b-instruct",
            "COC_LLM_BASE_URL": "http://127.0.0.1:11434/v1",
            "COC_DATA_DIR": str(tmp_path / "coc"),
        }
    )
    assert cfg.profile.name == "low_mem"
    assert cfg.profile.concurrency == 1
    assert cfg.profile.merged_blind_audit is True
    assert cfg.profile.enable_query_peer is False

    store = RunStore(tmp_path / "low_mem.db")
    saw_merged_auditor = 0

    def _respond(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        nonlocal saw_merged_auditor
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt or "Lead Architect" in sys_txt:
            return json.dumps(
                {
                    "decomposable": False,
                    "rationale": "Single tight sequential check.",
                    "prompt_facts": [{"id": "P1", "quote": "Fixed budget is $50,000."}],
                    "global_invariants": ["Budget <= 50000"],
                    "constraints": [],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Unified Check",
                            "objective": "Verify $50,000 budget.",
                            "meta_skill": "constraint_verifier",
                            "depends_on": [],
                            "verification_checklist": ["Cite @P1"],
                        }
                    ],
                }
            )
        if "merged_blind_auditor" in sys_txt or "combined verification auditor" in sys_txt:
            saw_merged_auditor += 1
            return json.dumps({"tickets": []})
        if "Cross-Step Contradiction Auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Verified: fixed budget is $50,000."
        return json.dumps(
            {
                "draft_text": "Confirmed fixed budget is $50,000 (@P1).",
                "delta": {
                    "figures": [
                        {
                            "id": "F1",
                            "entity": "budget",
                            "metric": "cap",
                            "value": 50000.0,
                            "raw_text": "$50,000",
                            "unit": "USD",
                            "origin": "PROMPT",
                            "source_ids": ["P1"],
                        }
                    ],
                    "claims": [
                        {
                            "id": "C1",
                            "text": "Budget is $50,000.",
                            "epistemic_tier": "PROMPT_FACT",
                            "supported_by": ["P1", "F1"],
                        }
                    ],
                },
            }
        )

    llm = _RoutingScriptLLM(_respond)
    orch = RunOrchestrator(cfg, store, llm_client=llm)
    try:
        result = await orch.run("Confirm fixed budget of $50,000.", run_id="run_low_mem")
        assert result.status.state == RunState.COMPLETED
        assert "$50,000" in result.final_answer
        assert len(result.snapshot.tasks) == 1
        assert result.snapshot.tasks[0].status == TaskStatus.VERIFIED
        # LOW_MEM profile must invoke 1 merged blind audit call rather than 3 separate calls
        assert saw_merged_auditor == 1
        events = {e["type"]: e["payload"] for e in store.list_events("run_low_mem")}
        assert "planning_started" in events
        assert events["plan_compiled"]["tasks"] and events["plan_compiled"]["rationale"]
        assert "sympy" not in sys.modules
        assert "z3" not in sys.modules
    finally:
        store.close()


@pytest.mark.asyncio
async def test_parallel_dag_rework_with_real_sandbox_barrier_and_post_synthesis_gate(
    tmp_path: Path,
) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "costs.txt").write_text("base=75000\nextra=50000\n", encoding="utf-8")

    cfg: RuntimeConfig = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "COC_LLM_MODEL": "gpt-4.1",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "coc_par"),
        }
    )
    assert cfg.profile.name == "standard"

    store = RunStore(tmp_path / "par.db")
    t1_attempts = 0
    static_prefixes_seen: list[str] = []
    progress_phases: list[tuple[float, str]] = []
    saw_t3_after_t1_verified = False

    def _respond(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        nonlocal t1_attempts, saw_t3_after_t1_verified
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "[STATIC PREFIX A]" in sys_txt and "[STATIC PREFIX B]" in user_txt:
            assert "[STATIC PREFIX B]" not in sys_txt
            prefix_b = user_txt.split("\n---\n", 1)[0]
            static_prefixes_seen.append(f"{sys_txt}\n\n{prefix_b}")

        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "Cost calculation (T1) and policy note (T2) run in parallel; summary action (T3) depends on T1.",
                    "prompt_facts": [
                        {"id": "P1", "quote": "Compute total from costs.txt under $130,000 cap."}
                    ],
                    "global_invariants": ["total_cost <= 130000"],
                    "constraints": [
                        {
                            "id": "K1",
                            "description": "Total cost must stay <= 130000",
                            "expression_py": "total_cost <= 130000",
                            "bound_keys": ["total_cost"],
                        }
                    ],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Cost Sum",
                            "objective": "Read costs.txt and compute total_cost in sandbox.",
                            "meta_skill": "quantitative_modeler",
                            "depends_on": [],
                            "owner_globs": ["costs.txt"],
                        },
                        {
                            "task_id": "T2",
                            "title": "Cap Constraint",
                            "objective": "Record the $130,000 cap invariant.",
                            "meta_skill": "constraint_verifier",
                            "depends_on": [],
                            "owner_globs": [],
                        },
                        {
                            "task_id": "T3",
                            "title": "Approve Plan",
                            "objective": "Decide feasibility based on T1 verified total_cost.",
                            "meta_skill": "tradeoff_architect",
                            "depends_on": ["T1"],
                            "owner_globs": [],
                        },
                    ],
                }
            )

        if (
            "context-blind Source" in sys_txt
            or "context-blind Contradiction" in sys_txt
            or "combined verification auditor" in sys_txt
            or "Epistemic Falsifier" in sys_txt
            or "Cross-Step Contradiction Auditor" in sys_txt
        ):
            return json.dumps({"tickets": []})

        if "Surgical Synthesis Patcher" in sys_txt or "Repair ONLY the flagged" in user_txt:
            return (
                "Verified total cost is $125,000 (from $75,000 + $50,000), within the $130,000 cap."
            )

        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            # Synthesize with a fake unbacked 42.9% figure + agent chatter to verify Delta Gate & scrubber
            return (
                "As spec_1 found, verified total cost is $125,000 (below the $130,000 cap), "
                "achieving an unbacked 42.9% savings margin."
            )

        if "TASK T1:" in user_txt:
            if "TOOL_RESULT" not in user_txt:
                t1_attempts += 1
                if t1_attempts == 1:
                    # First attempt hallucinated "42%" without sandbox -> Stage 3A catches!
                    return json.dumps(
                        {
                            "draft_text": "Cost savings are 42%.",
                            "delta": {
                                "claims": [
                                    {
                                        "id": "C_bad",
                                        "text": "Cost savings are 42%.",
                                        "epistemic_tier": "DERIVED",
                                        "supported_by": ["P1"],
                                    }
                                ]
                            },
                        }
                    )
                # Rework attempt uses batched multi-tool call (read_file + python_sandbox)
                assert "REWORK_TICKETS" in user_txt or "42%" in user_txt
                return json.dumps(
                    {
                        "tool_calls": [
                            {
                                "tool": "read_file",
                                "args": {"path": "costs.txt", "start_line": 1, "end_line": 10},
                            },
                            {"tool": "python_sandbox", "args": {"code": "print(75000 + 50000)"}},
                        ]
                    }
                )
            # Extract real EvidenceNode IDs recorded by WorkspaceTools & PythonSandbox from TOOL_RESULT
            import re

            file_matches = re.findall(r"E_file_[0-9]+_[0-9a-f]+", user_txt)
            file_ev_id = file_matches[-1] if file_matches else "E1"
            ev_matches = re.findall(r"E_sbx_[0-9a-f]+", user_txt)
            ev_id = ev_matches[-1] if ev_matches else "E2"
            return json.dumps(
                {
                    "draft_text": "Computed total cost is $125,000 from $75,000 + $50,000.",
                    "delta": {
                        "figures": [
                            {
                                "id": "F_base",
                                "entity": "project",
                                "metric": "base_cost",
                                "value": 75000.0,
                                "raw_text": "$75,000",
                                "unit": "USD",
                                "origin": "FILE",
                                "source_ids": [file_ev_id],
                            },
                            {
                                "id": "F_extra",
                                "entity": "project",
                                "metric": "extra_cost",
                                "value": 50000.0,
                                "raw_text": "$50,000",
                                "unit": "USD",
                                "origin": "FILE",
                                "source_ids": [file_ev_id],
                            },
                            {
                                "id": "F_tot",
                                "entity": "project",
                                "metric": "total_cost",
                                "value": 125000.0,
                                "raw_text": "$125,000",
                                "unit": "USD",
                                "origin": "COMPUTED",
                                "source_ids": [ev_id],
                            },
                        ],
                        "claims": [
                            {
                                "id": "C_tot",
                                "text": "Computed total cost is $125,000.",
                                "epistemic_tier": "COMPUTED",
                                "supported_by": [ev_id, "F_tot"],
                            }
                        ],
                    },
                }
            )

        if "TASK T2:" in user_txt:
            return json.dumps(
                {
                    "draft_text": "Budget cap invariant is $130,000 (@P1).",
                    "delta": {
                        "figures": [
                            {
                                "id": "F_cap",
                                "entity": "project",
                                "metric": "budget_cap",
                                "value": 130000.0,
                                "raw_text": "$130,000",
                                "unit": "USD",
                                "origin": "PROMPT",
                                "source_ids": ["P1"],
                            }
                        ]
                    },
                }
            )

        if "TASK T3:" in user_txt:
            snap = store.load_graph_snapshot("run_par_1")
            if snap and any(
                t.task_id == "T1" and t.status == TaskStatus.VERIFIED for t in snap.tasks
            ):
                saw_t3_after_t1_verified = True
            return json.dumps(
                {
                    "draft_text": "Proceed because $125,000 total cost stays under the $130,000 cap.",
                    "delta": {
                        "decisions": [
                            {
                                "id": "D1",
                                "action": "Proceed within $130,000 cap at $125,000 total cost.",
                                "rationale_ids": ["C_tot", "F_tot"],
                                "depends_on": ["C_tot"],
                            }
                        ]
                    },
                }
            )

        return json.dumps({"draft_text": "Fallback.", "delta": {}})

    llm = _RoutingScriptLLM(_respond)
    orch = RunOrchestrator(cfg, store, llm_client=llm)

    async def _on_prog(progress: float, phase: str) -> None:
        progress_phases.append((progress, phase))

    try:
        res = await orch.run(
            "Compute total from costs.txt under $130,000 cap.",
            run_id="run_par_1",
            workspace_path=ws_dir,
            blind_output=True,
            progress_cb=_on_prog,
        )
        assert res.status.state == RunState.COMPLETED
        # Verification barrier + rework confirmed
        assert t1_attempts == 2
        assert saw_t3_after_t1_verified is True
        # Post-Synthesis Delta Gate removed hallucinated 42.9% and scrubbed spec_1 chatter
        assert "42.9%" not in res.final_answer
        assert "spec_1" not in res.final_answer
        assert "$125,000" in res.final_answer
        # Byte-identical [STATIC PREFIX A + B] shared across all specialists and synthesizer!
        assert len(static_prefixes_seen) >= 4
        assert len(set(static_prefixes_seen)) == 1
        assert progress_phases[-1] == (1.0, "completed")
        # Rejection audit history persisted in snapshot
        assert len(res.snapshot.rejections) >= 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_atms_stale_reenqueue_c_max_cap_and_slm_maker_voting(tmp_path: Path) -> None:
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "vllm",
            "COC_LLM_MODEL": "Qwen/Qwen3-8B",
            "COC_LLM_BASE_URL": "https://demo.trycloudflare.com/v1",
            "COC_DATA_DIR": str(tmp_path / "coc_slm"),
        }
    )
    assert cfg.profile.name == "slm"
    assert cfg.profile.enable_voting is True

    store = RunStore(tmp_path / "atms.db")
    lead_votes = 0
    t2_runs = 0
    t3_runs = 0

    def _respond(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        nonlocal lead_votes, t2_runs, t3_runs
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")

        if "Lead Architect" in user_txt:
            lead_votes += 1
            if lead_votes == 1:
                return "{invalid_red_flagged_json"
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "A1 baseline -> T2 -> T3 downstream check.",
                    "prompt_facts": [{"id": "P1", "quote": "Target delivery must finish cleanly."}],
                    "global_invariants": [],
                    "constraints": [],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Assumption",
                            "objective": "Propose A1 lead time assumption.",
                            "meta_skill": "causal_risk_analyst",
                            "depends_on": [],
                        },
                        {
                            "task_id": "T2",
                            "title": "Downstream Plan",
                            "objective": "Emit D1 dependent on A1.",
                            "meta_skill": "tradeoff_architect",
                            "depends_on": ["T1"],
                        },
                        {
                            "task_id": "T3",
                            "title": "Override Assumption",
                            "objective": "Revise A1 via evidence check.",
                            "meta_skill": "constraint_verifier",
                            "depends_on": ["T2"],
                        },
                    ],
                }
            )

        if "context-blind" in sys_txt or "Cross-Step Contradiction Auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "Conformal Back-Off" in sys_txt:
            return json.dumps({"actions": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Updated delivery schedule verified after downstream assumption revision."

        if "TASK T1:" in user_txt:
            return json.dumps(
                {
                    "draft_text": "Assumed 10-day lead time (@A1).",
                    "delta": {
                        "assumptions": [
                            {
                                "id": "A1",
                                "statement": "Vendor ships in 10 days.",
                                "parameter_name": "lead_days",
                                "assumed_value_or_range": "10 days",
                                "sensitivity_threshold": "flips > 14 days",
                            }
                        ]
                    },
                }
            )

        if "TASK T2:" in user_txt:
            t2_runs += 1
            if t2_runs == 1:
                return json.dumps(
                    {
                        "draft_text": "Decision D1 depends on A1.",
                        "delta": {
                            "decisions": [
                                {
                                    "id": "D1",
                                    "action": "Ship under 10-day baseline.",
                                    "rationale_ids": ["A1"],
                                    "depends_on": ["A1"],
                                }
                            ]
                        },
                    }
                )
            return json.dumps(
                {
                    "draft_text": "Re-computed D1_v2 under updated A1_v2.",
                    "delta": {
                        "decisions": [
                            {
                                "id": "D1_v2",
                                "action": "Add buffer for 20-day vendor shipment.",
                                "rationale_ids": ["A1_v2"],
                                "depends_on": ["A1_v2"],
                            }
                        ],
                        "edges": [
                            {"source_id": "D1_v2", "target_id": "D1", "edge_type": "SUPERSEDES"}
                        ],
                    },
                }
            )

        if "TASK T3:" in user_txt:
            t3_runs += 1
            if t3_runs == 1:
                # T3 supersedes A1 -> triggers ATMS STALE on T2's D1 and re-enqueues T2 cleanly!
                return json.dumps(
                    {
                        "draft_text": "Superseded A1 with A1_v2.",
                        "delta": {
                            "assumptions": [
                                {
                                    "id": "A1_v2",
                                    "statement": "Vendor ships in 20 days.",
                                    "parameter_name": "lead_days",
                                    "assumed_value_or_range": "20 days",
                                    "sensitivity_threshold": "flips < 15 days",
                                }
                            ],
                            "edges": [
                                {
                                    "source_id": "A1_v2",
                                    "target_id": "A1",
                                    "edge_type": "SUPERSEDES",
                                }
                            ],
                        },
                    }
                )
            return json.dumps({"draft_text": "Final check passed.", "delta": {}})

        return json.dumps({"draft_text": "ok", "delta": {}})

    llm = _RoutingScriptLLM(_respond)
    orch = RunOrchestrator(cfg, store, llm_client=llm)
    try:
        res = await orch.run("Plan vendor delivery with downstream assumption revision.")
        assert res.status.state == RunState.COMPLETED
        # MAKER voting polled >= 3 candidates on slm Lead step
        assert lead_votes >= 3
        # ATMS STALE cascade caused T2 to execute twice cleanly within C_max=2!
        assert t2_runs == 2
        decs = {d.id: d.status for d in res.snapshot.decisions}
        assert "D1_v2" in decs and decs["D1_v2"] == "VERIFIED"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_workspace_atomic_patch_apply_and_jail_enforcement(tmp_path: Path) -> None:
    ws_dir = tmp_path / "repo"
    ws_dir.mkdir()
    (ws_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (ws_dir / "notes.md").write_text("OLD\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_WORKSPACE_ROOT": str(ws_dir),
            "COC_DATA_DIR": str(tmp_path / "coc_ws"),
        }
    )
    store = RunStore(tmp_path / "ws.db")

    def _respond(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "Disjoint file edits.",
                    "prompt_facts": [{"id": "P1", "quote": "Update app.py and notes.md"}],
                    "global_invariants": [],
                    "constraints": [],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Edit app.py",
                            "objective": "Update app.py VALUE to 2.",
                            "meta_skill": "quantitative_modeler",
                            "depends_on": [],
                            "owner_globs": ["app.py"],
                        },
                        {
                            "task_id": "T2",
                            "title": "Edit notes.md",
                            "objective": "Update notes.md to NEW.",
                            "meta_skill": "rule_compliance_mapper",
                            "depends_on": [],
                            "owner_globs": ["notes.md"],
                        },
                    ],
                }
            )
        if "context-blind" in sys_txt or "Cross-Step Contradiction Auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Updated app.py and notes.md cleanly."
        if "TASK T1:" in user_txt:
            if "TOOL_RESULT" not in user_txt:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "app.py", "new_content": "VALUE = 2\n"},
                    }
                )
            return json.dumps({"draft_text": "Staged app.py edit (@P1).", "delta": {}})
        if "TASK T2:" in user_txt:
            if "TOOL_RESULT" not in user_txt:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "notes.md", "new_content": "NEW\n"},
                    }
                )
            return json.dumps({"draft_text": "Staged notes.md edit (@P1).", "delta": {}})
        return json.dumps({"draft_text": "ok", "delta": {}})

    orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_respond))
    try:
        # Jail escape check upfront
        with pytest.raises(PermissionError):
            await orch.run("Escape attempt", workspace_path=outside)

        # apply_patches=False keeps disk untouched
        res_staged = await orch.run(
            "Stage updates only",
            run_id="run_stage_only",
            workspace_path=ws_dir,
            apply_patches=False,
        )
        assert res_staged.applied_patches == []
        assert (ws_dir / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"

        # apply_patches=True applies atomically and rollback reverts cleanly!
        res_applied = await orch.run(
            "Apply updates",
            run_id="run_apply",
            workspace_path=ws_dir,
            apply_patches=True,
        )
        assert sorted(res_applied.applied_patches) == ["app.py", "notes.md"]
        assert (ws_dir / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
        assert (ws_dir / "notes.md").read_text(encoding="utf-8") == "NEW\n"

        restored = WorkspaceTools.rollback_run_patches("run_apply", store, jail_root=ws_dir)
        assert sorted(restored) == ["app.py", "notes.md"]
        assert (ws_dir / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert (ws_dir / "notes.md").read_text(encoding="utf-8") == "OLD\n"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cancellation_cleans_child_tasks_and_persists_cancelled(tmp_path: Path) -> None:
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "coc_cancel"),
        }
    )
    store = RunStore(tmp_path / "cancel.db")

    async def _slow_respond(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "Slow parallel tasks.",
                    "prompt_facts": [{"id": "P1", "quote": "Run long analysis."}],
                    "global_invariants": [],
                    "constraints": [],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Slow 1",
                            "objective": "Wait cleanly.",
                            "meta_skill": "causal_risk_analyst",
                        },
                        {
                            "task_id": "T2",
                            "title": "Slow 2",
                            "objective": "Wait cleanly.",
                            "meta_skill": "constraint_verifier",
                        },
                    ],
                }
            )
        await asyncio.sleep(5.0)
        return json.dumps({"draft_text": "Done", "delta": {}})

    orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_slow_respond))  # type: ignore[arg-type] # reason: test async responder
    try:
        task = asyncio.create_task(orch.run("Long running prompt", run_id="run_cancel_1"))
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        st = store.get_run_status("run_cancel_1")
        assert st is not None
        assert st.state == RunState.CANCELLED
        events = store.list_events("run_cancel_1")
        assert any(e["type"] == "run_cancelled" for e in events)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_specialist_at_prefix_ref_coercion_and_monotonic_evidence_occ(
    tmp_path: Path,
) -> None:
    """Variant `@E_...` / `evidence_ids` coerce cleanly and new EvidenceNodes never trip OCC."""
    from chain_of_command.agents.specialist import _coerce_delta
    from chain_of_command.graph.models import (
        ClaimNode,
        EpistemicTier,
        EvidenceNode,
        EvidenceSourceType,
        GraphDelta,
        TaskNode,
    )
    from chain_of_command.graph.scadg import SCADGEngine

    task = TaskNode(
        task_id="T_coerce",
        title="Coerce test",
        objective="Coerce variant refs",
        assigned_agent="spec_1",
        meta_skill="quantitative_modeler",
    )
    delta, draft = _coerce_delta(
        {
            "draft_text": "Value is 42",
            "delta": {
                "figures": [
                    {
                        "id": "F_var",
                        "entity": "unit",
                        "metric": "val",
                        "value": 42,
                        "raw_text": "42",
                        "unit": "USD",
                        "origin": "FILE",
                        "evidence_ids": ["@E_file_1_abc"],
                    }
                ],
                "claims": [
                    {
                        "id": "C_var",
                        "text": "Value is 42",
                        "epistemic_tier": "DIRECT",
                        "supported_by": ["@E_file_1_abc", "@F_var"],
                    }
                ],
            },
        },
        task,
    )
    assert draft == "Value is 42"
    assert delta.figures[0].source_ids == ["E_file_1_abc"]
    assert delta.claims[0].supported_by == ["E_file_1_abc", "F_var"]

    engine = SCADGEngine("run_mono_occ")
    v0 = engine.get_snapshot().version
    ev_new = EvidenceNode(
        id="E_sbx_new123",
        source_type=EvidenceSourceType.PYTHON_SANDBOX,
        locator="sandbox://python_sandbox/new123",
        quote_or_stdout="42",
        code_hash="a" * 64,
        owner_agent="spec_1",
        verified=True,
    )
    await engine.commit_delta(GraphDelta(agent_id="spec_1", task_id="tool", evidence=[ev_new]))
    # Even against stale start_version v0, citing newly appended EvidenceNode is monotonic (no conflict)
    res = await engine.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T_coerce",
            claims=[
                ClaimNode(
                    id="C_mono",
                    text="Verified via new sandbox run.",
                    epistemic_tier=EpistemicTier.COMPUTED,
                    supported_by=["E_sbx_new123"],
                    owner_agent="spec_1",
                )
            ],
        ),
        expected_version=v0,
    )
    assert res.accepted is True


@pytest.mark.asyncio
async def test_audit_fixes_finally_cleanup_and_disputed_wave_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup runs even if flush_pending_commits raises, and DISPUTED nodes mark VERIFIED tasks BACKED_OFF when budget exhausted."""
    from chain_of_command.tools.workspace import WorkspaceTools

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "a.txt").write_text("x=1\n", encoding="utf-8")

    cleaned_sandbox = False
    cleaned_overlays = False

    orig_sbx_clean = __import__(
        "chain_of_command.tools.sandbox", fromlist=["PythonSandbox"]
    ).PythonSandbox.cleanup_all
    orig_ws_clean = WorkspaceTools.cleanup_overlays

    def _spy_sbx(self: Any) -> None:
        nonlocal cleaned_sandbox
        cleaned_sandbox = True
        orig_sbx_clean(self)

    def _spy_ws(self: Any) -> None:
        nonlocal cleaned_overlays
        cleaned_overlays = True
        orig_ws_clean(self)

    async def _boom_flush(self: Any) -> None:
        raise RuntimeError("background sqlite write boom")

    monkeypatch.setattr("chain_of_command.tools.sandbox.PythonSandbox.cleanup_all", _spy_sbx)
    monkeypatch.setattr(WorkspaceTools, "cleanup_overlays", _spy_ws)
    monkeypatch.setattr(WorkspaceTools, "flush_pending_commits", _boom_flush)

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "coc_fin"),
        }
    )
    store = RunStore(tmp_path / "fin.db")

    def _ok_resp(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": False,
                    "rationale": "Single.",
                    "prompt_facts": [{"id": "P1", "quote": "Do work."}],
                    "tasks": [{"task_id": "T1", "title": "Do", "objective": "Do"}],
                }
            )
        if "context-blind" in "\n".join(m["content"] for m in msgs if m["role"] == "system"):
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "All clear."
        return json.dumps({"draft_text": "All clear.", "delta": {}})

    orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_ok_resp))
    try:
        with pytest.raises(RuntimeError, match="background sqlite write boom"):
            await orch.run("Do work.", run_id="run_fin_err", workspace_path=ws_dir)
        assert cleaned_sandbox is True
        assert cleaned_overlays is True
    finally:
        store.close()

    monkeypatch.undo()

    # DISPUTED collision between sibling tasks under tight cascade/budget stops VERIFIED leak
    store2 = RunStore(tmp_path / "disp.db")
    cfg_tight = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_PROFILE": "low_mem",
            "COC_DATA_DIR": str(tmp_path / "coc_disp"),
        }
    )
    cfg_tight = cfg_tight.model_copy(
        update={
            "c_max": 0,
            "profile": cfg_tight.profile.model_copy(update={"concurrency": 2}),
        }
    )

    async def _disp_resp(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "Two equal-tier claims",
                    "prompt_facts": [{"id": "P1", "quote": "Check metric $100 vs $200."}],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Claim 1",
                            "objective": "Emit F1",
                            "meta_skill": "constraint_verifier",
                        },
                        {
                            "task_id": "T2",
                            "title": "Claim 2",
                            "objective": "Emit F2 colliding with F1",
                            "meta_skill": "constraint_verifier",
                        },
                    ],
                }
            )
        if "context-blind" in "\n".join(m["content"] for m in msgs if m["role"] == "system"):
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Disputed metric reported transparently."
        if "TASK T1:" in user_txt:
            return json.dumps(
                {
                    "draft_text": "Metric equals $100 (@P1).",
                    "delta": {
                        "figures": [
                            {
                                "id": "F1",
                                "entity": "e",
                                "metric": "m",
                                "value": 100.0,
                                "raw_text": "$100",
                                "unit": "USD",
                                "origin": "PROMPT",
                                "source_ids": ["P1"],
                            }
                        ]
                    },
                }
            )
        # Wait until T1 reaches VERIFIED before T2 submits conflicting F2 (turning F1 DISPUTED).
        for _ in range(50):
            snap = store2.load_graph_snapshot("run_disp_1")
            if snap and any(
                t.task_id == "T1" and t.status == TaskStatus.VERIFIED for t in snap.tasks
            ):
                break
            await asyncio.sleep(0.01)
        return json.dumps(
            {
                "draft_text": "Metric equals $200 (@P1).",
                "delta": {
                    "figures": [
                        {
                            "id": "F2",
                            "entity": "e",
                            "metric": "m",
                            "value": 200.0,
                            "raw_text": "$200",
                            "unit": "USD",
                            "origin": "PROMPT",
                            "source_ids": ["P1"],
                        }
                    ]
                },
            }
        )

    orch2 = RunOrchestrator(
        cfg_tight,
        store2,
        llm_client=_RoutingScriptLLM(_disp_resp),  # type: ignore[arg-type] # reason: test async responder
    )
    try:
        res2 = await orch2.run("Check metric.", run_id="run_disp_1")
        assert all(t.status == TaskStatus.BACKED_OFF for t in res2.snapshot.tasks)
    finally:
        store2.close()


@pytest.mark.asyncio
async def test_dag_occ_retry_discards_aborted_attempt_staged_patch(tmp_path: Path) -> None:
    """Finding #5 + #11: staged edits from an aborted OCC retry must NOT remain in staged_patches."""
    from chain_of_command.graph.models import (
        ClaimNode,
        EpistemicTier,
        ExecutionPlan,
        FigureNode,
        FigureOrigin,
        GraphDelta,
        NodeStatus,
        PromptFactNode,
        TaskNode,
    )
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.tools.workspace import WorkspaceTools

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "note.txt").write_text("init\n", encoding="utf-8")

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "coc_occ_patch"),
        }
    )
    store = RunStore(tmp_path / "occ_patch.db")
    scadg = SCADGEngine("run_occ_patch", store=store)
    p1 = PromptFactNode(id="P1", quote="Note rule.")
    f_init = FigureNode(
        id="F_init",
        entity="e",
        metric="m",
        value=10.0,
        raw_text="10",
        unit="",
        origin=FigureOrigin.PROMPT,
        source_ids=["P1"],
        owner_agent="spec_0",
    )
    await scadg.commit_delta(
        GraphDelta(agent_id="lead", task_id="intake", prompt_facts=[p1], figures=[f_init])
    )
    task = TaskNode(
        task_id="T_occ",
        title="OCC Patch Task",
        objective="Mutate then retry cleanly",
        meta_skill="constraint_verifier",
        assigned_agent="spec_1",
        owner_globs=["note.txt"],
    )
    await scadg.sync_tasks([task])

    ws = WorkspaceTools(ws_dir, scadg, owner_globs={"spec_1": ["note.txt"]}, run_id="run_occ_patch")
    attempts = 0

    class _OCCSpecialist:
        async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> Any:
            nonlocal attempts
            from chain_of_command.agents.specialist import SpecialistResult

            attempts += 1
            if attempts == 1:
                # Stage a spurious patch, AND mark F_init STALE so OCC rejects this attempt!
                ws.stage_file_edit(t.assigned_agent, "note.txt", "BAD_ATTEMPT\n")
                await scadg.set_node_statuses({"F_init": NodeStatus.STALE})
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="First try.",
                    delta=GraphDelta(
                        agent_id=t.assigned_agent,
                        task_id=t.task_id,
                        claims=[
                            ClaimNode(
                                id="C_aborted",
                                text="Depends on mutated F_init.",
                                epistemic_tier=EpistemicTier.DERIVED,
                                supported_by=["F_init"],
                                owner_agent=t.assigned_agent,
                            )
                        ],
                    ),
                )
            # Second attempt skips staging any file edit cleanly -> spurious BAD_ATTEMPT patch must be gone!
            return SpecialistResult(
                task_id=t.task_id,
                agent_id=t.assigned_agent,
                draft_text="Retry succeeded without editing file.",
                delta=GraphDelta(agent_id=t.assigned_agent, task_id=t.task_id),
            )

    from chain_of_command.agents.auditors import BlindAuditors
    from chain_of_command.agents.constitution import EPISTEMIC_CONSTITUTION, META_SKILLS
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.messaging.bus import MessageBus
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.scheduler.dag import DAGScheduler
    from chain_of_command.scheduler.loop_control import LoopController
    from chain_of_command.tools.sandbox import PythonSandbox

    try:
        projector = PromptProjector(EPISTEMIC_CONSTITUTION, META_SKILLS)
        budget = BudgetGovernor(cfg.profile)
        sbx = PythonSandbox()
        bus = MessageBus("run_occ_patch", store, scadg=scadg)
        bus.register("spec_1")
        sched = DAGScheduler(
            scadg=scadg,
            store=store,
            bus=bus,
            specialist_runner=_OCCSpecialist(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=DeterministicGate(sbx, workspace=ws),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'), projector, sbx, budget, scadg=scadg
            ),
            loop_controller=LoopController(r_max=2, c_max=2, budget=budget),
            projector=projector,
            budget=budget,
            llm=_RoutingScriptLLM(lambda *_: "{}"),
            sandbox=sbx,
            workspace=ws,
            profile=cfg.profile,
            run_id="run_occ_patch",
        )
        plan = ExecutionPlan(
            run_id="run_occ_patch",
            decomposable=False,
            decomposability_rationale="Single.",
            tasks=[task],
            prompt_facts=[p1],
        )
        await sched.run(plan, "[STATIC PREFIX]")
        assert attempts == 2
        assert ws.staged_patches == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_synthesizer_retries_thinking_off_on_empty_reasoning_reply() -> None:
    from chain_of_command.agents.constitution import EPISTEMIC_CONSTITUTION, META_SKILLS
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.graph.models import ClaimNode, EpistemicTier, GraphSnapshot
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox

    seen_modes: list[str] = []

    class _EmptyThenProseLLM(_RoutingScriptLLM):
        async def complete(
            self,
            messages: list[dict[str, str]],
            *,
            temperature: float = 0.2,
            max_tokens: int = 1536,
            expect_logprobs: bool = False,
            thinking_mode: str = "default",
            thinking_budget: int | None = None,
        ) -> LLMResponse:
            seen_modes.append(thinking_mode)
            return LLMResponse(
                text="Final concise answer: net profit margin cannot be computed without cost data.",
                output_tokens=24,
            )

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    projector = PromptProjector(EPISTEMIC_CONSTITUTION, META_SKILLS)
    snap = GraphSnapshot(
        run_id="run_synth_retry",
        claims=[
            ClaimNode(
                id="C1_gap",
                text="[KNOWLEDGE_GAP] Missing cost data.",
                epistemic_tier=EpistemicTier.KNOWLEDGE_GAP,
                owner_agent="spec_1",
            )
        ],
    )
    outline = projector.compile_synthesis_outline(snap)
    assert "[KNOWLEDGE_GAP] [KNOWLEDGE_GAP]" not in outline

    synth = Synthesizer(
        _EmptyThenProseLLM(lambda *_: ""),
        projector,
        DeterministicGate(PythonSandbox()),
        BudgetGovernor(cfg.profile),
        cfg.profile,
    )
    answer, tickets = await synth.compile_final_answer("[STATIC PREFIX]", snap)
    assert seen_modes == ["off"]
    assert "APPROVED SCADG SYNTHESIS OUTLINE" not in answer
    assert "net profit margin" in answer
    assert tickets == []


@pytest.mark.asyncio
async def test_lane1_lead_expr_specialist_float_synth_redaction_and_dag_guards(
    tmp_path: Path,
) -> None:
    from chain_of_command.agents.auditors import BlindAuditors
    from chain_of_command.agents.constitution import EPISTEMIC_CONSTITUTION, META_SKILLS
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.lead import _coerce_plan
    from chain_of_command.agents.specialist import SpecialistResult, _coerce_float
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.graph.models import (
        ClaimNode,
        EpistemicTier,
        ExecutionPlan,
        FigureNode,
        FigureOrigin,
        GraphDelta,
        GraphSnapshot,
        NodeStatus,
        PromptFactNode,
        TaskNode,
    )
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.messaging.bus import MessageBus
    from chain_of_command.numeric import sanitize_python_constraint_expr
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.scheduler.dag import DAGScheduler
    from chain_of_command.scheduler.loop_control import LoopController
    from chain_of_command.tools.sandbox import PythonSandbox

    # 1. Lead sanitize_python_constraint_expr rejects statements; _coerce_plan strips bare leading `assert `.
    assert sanitize_python_constraint_expr("cost <= 100", unwrap_assert=False) == "cost <= 100"
    assert sanitize_python_constraint_expr("cost = 100", unwrap_assert=False) is None
    assert sanitize_python_constraint_expr("import os", unwrap_assert=False) is None
    plan_coerced = _coerce_plan(
        {
            "constraints": [
                {"id": "K1", "description": "stmt", "expression_py": "cost = 100"},
                {"id": "K2", "description": "assert", "expression_py": "assert cost <= 100"},
                {"id": "K3", "description": "tuple", "expression_py": "assert cost <= 100, 'bad'"},
            ]
        },
        prompt="Keep cost <= 100.",
        run_id="run_expr",
        workspace_listing=None,
    )
    assert [(c.id, c.expression_py) for c in plan_coerced.constraints] == [("K2", "cost <= 100")]

    # 2. Specialist _coerce_float parses numbers followed by words containing e/E.
    assert _coerce_float("100 EUR") == 100.0
    assert _coerce_float("50 percent") == 50.0
    assert _coerce_float("$1,250.50") == 1250.5
    assert _coerce_float("-2.5e-1 ms") == -0.25

    # 3. Synthesizer fallback redacts URLs/figures before sentence periods without corrupting percentages.
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    projector = PromptProjector(EPISTEMIC_CONSTITUTION, META_SKILLS)
    synth_snap = GraphSnapshot(
        run_id="run_redact",
        prompt_facts=[PromptFactNode(id="P1", quote="Rate is 10%.")],
        figures=[
            FigureNode(
                id="F_rate",
                entity="plan",
                metric="rate",
                value=10.0,
                raw_text="10%",
                unit="%",
                origin=FigureOrigin.PROMPT,
                source_ids=["P1"],
                owner_agent="spec_1",
                status=NodeStatus.VERIFIED,
            )
        ],
    )
    bad_prose = "Rate is 10%. Extra count is 42. See https://fake.example.com/report."
    synth = Synthesizer(
        _RoutingScriptLLM(lambda *_: bad_prose),
        projector,
        DeterministicGate(PythonSandbox()),
        BudgetGovernor(cfg.profile),
        cfg.profile,
    )
    final_txt, leftover = await synth.compile_final_answer("[STATIC PREFIX]", synth_snap)
    assert leftover == []
    assert "10%" in final_txt
    assert "https://fake.example.com/report" not in final_txt
    assert "42" not in final_txt
    assert "[removed]" not in final_txt

    # 4. DAG: ACCEPT never promotes DISPUTED/REJECTED; REWORK/BACKED_OFF restore staged patches & clean prior drafts;
    #    wave exception cancels unfinished sibling tasks in finally:.
    ws_dir = tmp_path / "ws_guards"
    ws_dir.mkdir()
    (ws_dir / "a.txt").write_text("orig\n", encoding="utf-8")
    store = RunStore(tmp_path / "guards.db")
    try:
        scadg = SCADGEngine("run_bo", store=store)
        p1 = PromptFactNode(id="P1", quote="Keep value at 10.")
        await scadg.commit_delta(GraphDelta(agent_id="lead", task_id="intake", prompt_facts=[p1]))
        ws = WorkspaceTools(ws_dir, scadg, owner_globs={"spec_1": ["a.txt"]}, run_id="run_bo")
        t_bo = TaskNode(
            task_id="T_bo",
            title="Rework then backoff",
            objective="Emit bad claim twice",
            meta_skill="constraint_verifier",
            assigned_agent="spec_1",
            owner_globs=["a.txt"],
        )
        attempt = 0

        class _ReworkBackoffSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> SpecialistResult:
                nonlocal attempt
                attempt += 1
                if attempt == 1:
                    ws.stage_file_edit(t.assigned_agent, "a.txt", "BAD_ATTEMPT_1\n")
                    return SpecialistResult(
                        task_id=t.task_id,
                        agent_id=t.assigned_agent,
                        draft_text="Unsourced 99% plus valid 10.",
                        delta=GraphDelta(
                            agent_id=t.assigned_agent,
                            task_id=t.task_id,
                            figures=[
                                FigureNode(
                                    id="F_keep_draft",
                                    entity="e",
                                    metric="m",
                                    value=10.0,
                                    raw_text="10",
                                    origin=FigureOrigin.PROMPT,
                                    source_ids=["P1"],
                                    owner_agent=t.assigned_agent,
                                )
                            ],
                            claims=[
                                ClaimNode(
                                    id="C_bad1",
                                    text="Unsourced 99%.",
                                    epistemic_tier=EpistemicTier.DERIVED,
                                    supported_by=["P1"],
                                    owner_agent=t.assigned_agent,
                                )
                            ],
                        ),
                    )
                # Attempt 1 patch must have been restored on REWORK.
                assert ws.staged_patches == []
                ws.stage_file_edit(t.assigned_agent, "a.txt", "BAD_ATTEMPT_2\n")
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="Still unsourced 88%.",
                    delta=GraphDelta(
                        agent_id=t.assigned_agent,
                        task_id=t.task_id,
                        claims=[
                            ClaimNode(
                                id="C_bad2",
                                text="Unsourced 88%.",
                                epistemic_tier=EpistemicTier.DERIVED,
                                supported_by=["P1"],
                                owner_agent=t.assigned_agent,
                            )
                        ],
                    ),
                )

        budget = BudgetGovernor(cfg.profile)
        sbx = PythonSandbox()
        bus = MessageBus("run_bo", store, scadg=scadg)
        sched = DAGScheduler(
            scadg=scadg,
            store=store,
            bus=bus,
            specialist_runner=_ReworkBackoffSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=DeterministicGate(sbx, workspace=ws),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'), projector, sbx, budget, scadg=scadg
            ),
            loop_controller=LoopController(r_max=1, c_max=1, budget=budget),
            projector=projector,
            budget=budget,
            llm=_RoutingScriptLLM(lambda *_: '{"actions": []}'),
            sandbox=sbx,
            workspace=ws,
            profile=cfg.profile,
            run_id="run_bo",
        )
        done_tasks = await sched.run(
            ExecutionPlan(
                run_id="run_bo",
                decomposable=False,
                decomposability_rationale="Single.",
                tasks=[t_bo],
                prompt_facts=[p1],
            ),
            "[STATIC PREFIX]",
        )
        assert done_tasks[0].status == TaskStatus.BACKED_OFF
        assert ws.staged_patches == []
        figs_bo = {f.id: f.status for f in scadg.get_snapshot().figures}
        assert figs_bo["F_keep_draft"] == NodeStatus.REJECTED

        # ACCEPT never promotes DISPUTED/REJECTED nodes back to VERIFIED (nor clobbers DISPUTED).
        scadg_acc = SCADGEngine("run_acc_guard", store=store)
        await scadg_acc.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[p1],
                figures=[
                    FigureNode(
                        id="F_existing",
                        entity="x",
                        metric="m",
                        value=10.0,
                        raw_text="10",
                        origin=FigureOrigin.ASSUMPTION,
                        owner_agent="spec_0",
                    )
                ],
            )
        )

        class _DisputedAcceptSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> SpecialistResult:
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="Submitted conflicting estimate.",
                    delta=GraphDelta(
                        agent_id=t.assigned_agent,
                        task_id=t.task_id,
                        figures=[
                            FigureNode(
                                id="F_disp",
                                entity="x",
                                metric="m",
                                value=99.0,
                                raw_text="99",
                                origin=FigureOrigin.ASSUMPTION,
                                owner_agent=t.assigned_agent,
                            )
                        ],
                    ),
                )

        from tests.fakes import FakeDeterministicGate

        sched_acc = DAGScheduler(
            scadg=scadg_acc,
            store=store,
            bus=MessageBus("run_acc_guard", store, scadg=scadg_acc),
            specialist_runner=_DisputedAcceptSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=FakeDeterministicGate(),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'),
                projector,
                sbx,
                budget,
                scadg=scadg_acc,
            ),
            loop_controller=LoopController(r_max=0, c_max=0, budget=budget),
            projector=projector,
            budget=budget,
            llm=_RoutingScriptLLM(lambda *_: "{}"),
            sandbox=sbx,
            workspace=ws,
            profile=cfg.profile,
            run_id="run_acc_guard",
        )
        await sched_acc.run(
            ExecutionPlan(
                run_id="run_acc_guard",
                decomposable=False,
                decomposability_rationale="Single.",
                tasks=[
                    TaskNode(
                        task_id="T_acc",
                        title="Accept guard",
                        objective="Emit colliding figure",
                        meta_skill="constraint_verifier",
                        assigned_agent="spec_1",
                    )
                ],
                prompt_facts=[p1],
            ),
            "[STATIC PREFIX]",
        )
        assert {f.id: f.status for f in scadg_acc.get_snapshot().figures}["F_disp"] == (
            NodeStatus.DISPUTED
        )

        # Wave RuntimeError cancels slow sibling cleanly in finally:.
        sibling_cancelled = False
        scadg_err = SCADGEngine("run_err", store=store)
        bus_err = MessageBus("run_err", store, scadg=scadg_err)

        class _ExplodingWaveSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> SpecialistResult:
                nonlocal sibling_cancelled
                if t.task_id == "T_boom":
                    await asyncio.sleep(0.01)
                    raise RuntimeError("boom in T_boom")
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    sibling_cancelled = True
                    raise
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="",
                    delta=GraphDelta(agent_id=t.assigned_agent, task_id=t.task_id),
                )

        sched_err = DAGScheduler(
            scadg=scadg_err,
            store=store,
            bus=bus_err,
            specialist_runner=_ExplodingWaveSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=DeterministicGate(sbx),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'),
                projector,
                sbx,
                budget,
                scadg=scadg_err,
            ),
            loop_controller=LoopController(r_max=1, c_max=1, budget=budget),
            projector=projector,
            budget=budget,
            llm=_RoutingScriptLLM(lambda *_: "{}"),
            sandbox=sbx,
            workspace=ws,
            profile=cfg.profile,
            run_id="run_err",
        )
        with pytest.raises(RuntimeError, match="boom in T_boom"):
            await sched_err.run(
                ExecutionPlan(
                    run_id="run_err",
                    decomposable=True,
                    decomposability_rationale="Two siblings.",
                    tasks=[
                        TaskNode(
                            task_id="T_boom",
                            title="Boom",
                            objective="Fail",
                            meta_skill="constraint_verifier",
                            assigned_agent="spec_1",
                        ),
                        TaskNode(
                            task_id="T_slow",
                            title="Slow",
                            objective="Wait",
                            meta_skill="constraint_verifier",
                            assigned_agent="spec_2",
                        ),
                    ],
                    prompt_facts=[p1],
                ),
                "[STATIC PREFIX]",
            )
        assert sibling_cancelled is True
    finally:
        store.close()

    # 5. Orchestrator discards patches from non-VERIFIED tasks before apply_run_patches.
    ws_orch = tmp_path / "ws_orch_unverified"
    ws_orch.mkdir()
    (ws_orch / "good.txt").write_text("OLD_GOOD\n", encoding="utf-8")
    (ws_orch / "bad.txt").write_text("OLD_BAD\n", encoding="utf-8")
    store_orch = RunStore(tmp_path / "orch_unv.db")
    cfg_orch = cfg.model_copy(update={"r_max": 0})

    def _orch_resp(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "rationale": "Two independent files.",
                    "prompt_facts": [{"id": "P1", "quote": "Edit good.txt and bad.txt."}],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Good edit",
                            "objective": "Update good.txt",
                            "owner_globs": ["good.txt"],
                        },
                        {
                            "task_id": "T2",
                            "title": "Bad edit",
                            "objective": "Update bad.txt",
                            "owner_globs": ["bad.txt"],
                        },
                    ],
                }
            )
        if "context-blind" in sys_txt or "Cross-Step Contradiction Auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "Conformal Back-Off" in sys_txt:
            return json.dumps({"actions": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Updated good.txt only."
        if "TASK T1:" in user_txt:
            if "TOOL_RESULT" not in user_txt:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "good.txt", "new_content": "NEW_GOOD\n"},
                    }
                )
            return json.dumps({"draft_text": "Updated good.txt (@P1).", "delta": {}})
        if "TASK T2:" in user_txt:
            if "TOOL_RESULT" not in user_txt:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "bad.txt", "new_content": "NEW_BAD\n"},
                    }
                )
            # Hallucinated figure forces T2 to BACKED_OFF with r_max=0.
            return json.dumps({"draft_text": "Unsourced 77% improvement.", "delta": {}})
        return json.dumps({"draft_text": "ok", "delta": {}})

    orch = RunOrchestrator(cfg_orch, store_orch, llm_client=_RoutingScriptLLM(_orch_resp))
    try:
        res_orch = await orch.run(
            "Edit good.txt and bad.txt.",
            run_id="run_unv_patch",
            workspace_path=ws_orch,
            apply_patches=True,
        )
        assert res_orch.applied_patches == ["good.txt"]
        assert (ws_orch / "good.txt").read_text(encoding="utf-8") == "NEW_GOOD\n"
        assert (ws_orch / "bad.txt").read_text(encoding="utf-8") == "OLD_BAD\n"
    finally:
        store_orch.close()


@pytest.mark.asyncio
async def test_empty_delta_not_rubber_stamped_task_failed_reason_and_large_repair_budget(
    tmp_path: Path,
) -> None:
    import httpx

    from chain_of_command.config import ModelEndpointConfig
    from chain_of_command.llm.client import LLMClient

    # 1. Large max_tokens repair gets >=2048 tokens instead of truncating at 512.
    seen_max_tokens: list[int] = []

    def _repair_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_max_tokens.append(int(body["max_tokens"]))
        if len(seen_max_tokens) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "demo",
                    "choices": [{"message": {"role": "assistant", "content": "{truncated"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 50},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "demo",
                "choices": [{"message": {"role": "assistant", "content": '{"draft_text": "ok"}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    client = LLMClient(
        ModelEndpointConfig(provider="openai", model="demo", base_url="http://demo.local/v1"),
        transport=httpx.MockTransport(_repair_handler),
        retry_delay=0.0,
    )
    try:
        _, parsed = await client.complete_json_with_repair(
            [{"role": "user", "content": "emit delta"}],
            max_tokens=2560,
        )
        assert parsed.payload == {"draft_text": "ok"}
        assert seen_max_tokens[1] == 2560
    finally:
        await client.aclose()

    # 2. Empty GraphDelta triggers SCHEMA_VIOLATION (not VERIFIED), and exhausted Wave 1 emits task_failed reason.
    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    tight_profile = cfg.profile.model_copy(update={"max_llm_calls": 3})
    cfg = cfg.model_copy(update={"profile": tight_profile, "r_max": 0})
    store = RunStore(tmp_path / "empty_and_fail_reason.db")

    def _resp(messages: list[dict[str, str]], _thinking: str, _call_idx: int) -> str:
        sys_txt = " ".join(m["content"] for m in messages if m["role"] == "system")
        user_txt = " ".join(m["content"] for m in messages if m["role"] == "user")
        if "Lead Architect" in sys_txt or "Decomposability" in user_txt:
            return json.dumps(
                {
                    "decomposable": True,
                    "decomposability_rationale": "Two-wave DAG",
                    "prompt_facts": [{"id": "P1", "quote": "Check item."}],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Wave 0",
                            "objective": "Emit empty",
                            "depends_on": [],
                        },
                        {
                            "task_id": "T2",
                            "title": "Wave 1",
                            "objective": "Depends on T1",
                            "depends_on": ["T1"],
                        },
                    ],
                }
            )
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Final fallback."
        if "TASK T1:" in user_txt:
            return "{}"
        return json.dumps({"tickets": [], "actions": []})

    try:
        orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_resp))
        res = await orch.run("Check item.", run_id="run_empty_and_fail")
        snap = store.load_graph_snapshot(res.run_id)
        assert snap is not None
        status_by_task = {t.task_id: t.status for t in snap.tasks}
        assert status_by_task["T1"] == TaskStatus.BACKED_OFF
        assert status_by_task["T2"] == TaskStatus.FAILED
        assert any(
            tk.target_node_id == "T1" and tk.defect_class.value == "UNSUPPORTED_CLAIM"
            for tk in snap.rejections
        )
        events = store.list_events(res.run_id)
        fail_evts = [e for e in events if e["type"] == "task_failed"]
        assert len(fail_evts) == 1
        assert fail_evts[0]["payload"]["task_id"] == "T2"
        assert "budget exhausted" in fail_evts[0]["payload"]["reason"].lower()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_direct_python_compute_auto_grounding_mismatch_qualitative_and_parallel_tools(
    tmp_path: Path,
) -> None:
    """Verify 1-turn compute hydration, grounded formula auto-eval, mismatch retry, qualitative coercion, and parallel tool dispatch."""
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.specialist import SpecialistRunner
    from chain_of_command.contracts import SCADGProtocol
    from chain_of_command.graph.models import (
        EvidenceNode,
        EvidenceSourceType,
        GraphDelta,
        PromptFactNode,
        TaskNode,
    )
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.messaging.bus import MessageBus
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import WorkspaceTools

    profile = resolve_config(
        env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"}
    ).profile
    assert profile.merged_blind_audit is True

    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    gate = DeterministicGate(sbx)

    try:
        # 1) Single-turn inline `compute` + figure `expr` + `{{var}}` interpolation (1 LLM call, 0 Stage 3A tickets)
        scadg1 = SCADGEngine("run_direct_1")
        await scadg1.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[
                    PromptFactNode(
                        id="P1",
                        quote="360 patients, $9,500 per patient, $620,000 setup, $4,500,000 budget cap.",
                    )
                ],
            )
        )
        task1 = TaskNode(
            task_id="T1",
            title="Budget",
            objective="Compute direct cost and headroom.",
            meta_skill="quantitative_modeler",
            assigned_agent="spec_1",
        )
        direct_reply = json.dumps(
            {
                "compute": {
                    "total_cost": "360 * 9500 + 620000",
                    "headroom": "4500000 - total_cost",
                },
                "draft_text": "Direct cost is ${{total_cost}} USD leaving ${{headroom}} USD headroom.",
                "delta": {
                    "figures": [
                        {
                            "id": "F_T1_1",
                            "entity": "trial",
                            "metric": "total_cost",
                            "expr": "total_cost",
                            "unit": "USD",
                            "source_ids": ["P1"],
                        },
                        {
                            "id": "F_T1_2",
                            "entity": "trial",
                            "metric": "headroom",
                            "expr": "headroom",
                            "unit": "USD",
                            "source_ids": ["P1"],
                        },
                        {
                            "id": "F_T1_qual",
                            "entity": "trial",
                            "metric": "note",
                            "value": 0,
                            "raw_text": "Qualitative protocol note backed by P1.",
                            "unit": "qualitative",
                            "source_ids": ["P1"],
                        },
                    ],
                    "claims": [
                        {
                            "id": "C_T1_1",
                            "text": "Total direct cost is ${{total_cost}} USD with ${{headroom}} USD headroom.",
                            "epistemic_tier": "COMPUTED",
                            "supported_by": ["F_T1_1", "F_T1_2", "P1"],
                        }
                    ],
                },
            }
        )
        store1 = RunStore(tmp_path / "d1.db")
        try:
            ws1 = WorkspaceTools(jail_root=None, scadg=scadg1, run_id="run_direct_1")
            runner1 = SpecialistRunner(
                llm=_RoutingScriptLLM(lambda *_: direct_reply),
                scadg=scadg1,
                bus=MessageBus("run_direct_1", store1, scadg=scadg1),
                workspace=ws1,
                sandbox=sbx,
                web=WebTools(enabled=False),
                budget=BudgetGovernor(profile),
                profile=profile,
                run_id="run_direct_1",
            )
            res1 = await runner1.execute_task(task1, "[STATIC]", "TASK T1")
        finally:
            store1.close()

        assert res1.turns_used == 1
        assert "$4,040,000 USD" in res1.draft_text
        assert "$460,000 USD" in res1.draft_text
        # Qualitative figure was promoted to ClaimNode, not FigureNode(0.0)
        assert [f.id for f in res1.delta.figures] == ["F_T1_1", "F_T1_2"]
        assert res1.delta.figures[0].value == 4_040_000.0
        assert any(c.id == "F_T1_qual" for c in res1.delta.claims)
        await scadg1.commit_delta(res1.delta)
        tickets1 = await gate.audit_submission(
            scadg1.get_snapshot(), res1.delta, res1.draft_text, "spec_1"
        )
        assert tickets1 == []

        # 2) Auto-grounding grounded inline formula + mismatch retry on wrong mental math + blocking ungrounded formula
        scadg2 = SCADGEngine("run_direct_2")
        await scadg2.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[
                    PromptFactNode(
                        id="P1",
                        quote="360 patients, $9,500 per patient, $620,000 setup, $4,500,000 cap.",
                    )
                ],
                evidence=[
                    EvidenceNode(
                        id="E_file_1",
                        source_type=EvidenceSourceType.FILE,
                        locator="stats.txt",
                        quote_or_stdout="payload: 512 bytes, header: 384 bytes",
                        verified=True,
                    )
                ],
            )
        )
        seen_feedback: list[str] = []

        def _mismatch_responder(msgs: list[dict[str, str]], _t: ThinkingMode, idx: int) -> str:
            if idx == 0:
                # Wrong mental arithmetic (4,140,000 instead of 4,040,000) + grounded sum 512 + 384 = 896
                return json.dumps(
                    {
                        "draft_text": "Cost is $4,140,000 USD; poll size is 896 bytes.",
                        "delta": {
                            "figures": [
                                {
                                    "id": "F_T1_1",
                                    "entity": "trial",
                                    "metric": "total_cost",
                                    "value": 4140000,
                                    "raw_text": "360 * 9500 + 620000 = 4,140,000",
                                    "unit": "USD",
                                    "origin": "COMPUTED",
                                    "source_ids": ["P1"],
                                },
                                {
                                    "id": "F_T1_2",
                                    "entity": "poll",
                                    "metric": "bytes_per_poll",
                                    "value": 896,
                                    "raw_text": "512 + 384",
                                    "unit": "bytes",
                                    "origin": "FILE",
                                    "source_ids": ["E_file_1"],
                                },
                            ]
                        },
                    }
                )
            seen_feedback.append(msgs[-1]["content"])
            return json.dumps(
                {
                    "draft_text": "Cost is $4,040,000 USD; poll size is 896 bytes.",
                    "delta": {
                        "figures": [
                            {
                                "id": "F_T1_1",
                                "entity": "trial",
                                "metric": "total_cost",
                                "value": 4040000,
                                "raw_text": "360 * 9500 + 620000 = 4,040,000",
                                "unit": "USD",
                                "origin": "COMPUTED",
                                "source_ids": ["P1"],
                            },
                            {
                                "id": "F_T1_2",
                                "entity": "poll",
                                "metric": "bytes_per_poll",
                                "value": 896,
                                "raw_text": "512 + 384",
                                "unit": "bytes",
                                "origin": "FILE",
                                "source_ids": ["E_file_1"],
                            },
                        ]
                    },
                }
            )

        store2 = RunStore(tmp_path / "d2.db")
        try:
            ws2 = WorkspaceTools(jail_root=None, scadg=scadg2, run_id="run_direct_2")
            runner2 = SpecialistRunner(
                llm=_RoutingScriptLLM(_mismatch_responder),
                scadg=scadg2,
                bus=MessageBus("run_direct_2", store2, scadg=scadg2),
                workspace=ws2,
                sandbox=sbx,
                web=WebTools(enabled=False),
                budget=BudgetGovernor(profile),
                profile=profile,
                run_id="run_direct_2",
            )
            res2 = await runner2.execute_task(task1, "[STATIC]", "TASK T1")
        finally:
            store2.close()

        assert len(seen_feedback) == 1
        assert "PYTHON_COMPUTE_MISMATCH" in seen_feedback[0]
        assert "4,040,000" in seen_feedback[0]
        await scadg2.commit_delta(res2.delta)
        tickets2 = await gate.audit_submission(
            scadg2.get_snapshot(), res2.delta, res2.draft_text, "spec_1"
        )
        assert tickets2 == []

        # 3) Anti-hallucination guard: ungrounded formula "40.0 + 7.3 = 47.3%" MUST NOT be auto-blessed
        hallucinated = json.dumps(
            {
                "draft_text": "Savings reach 47.3%.",
                "delta": {
                    "figures": [
                        {
                            "id": "F_T1_bad",
                            "entity": "trial",
                            "metric": "savings",
                            "value": 47.3,
                            "raw_text": "40.0 + 7.3 = 47.3%",
                            "unit": "%",
                            "origin": "COMPUTED",
                            "source_ids": ["P1"],
                        }
                    ]
                },
            }
        )
        store3 = RunStore(tmp_path / "d3.db")
        try:
            ws3 = WorkspaceTools(jail_root=None, scadg=scadg2, run_id="run_direct_3")
            runner3 = SpecialistRunner(
                llm=_RoutingScriptLLM(lambda *_: hallucinated),
                scadg=scadg2,
                bus=MessageBus("run_direct_3", store3, scadg=scadg2),
                workspace=ws3,
                sandbox=sbx,
                web=WebTools(enabled=False),
                budget=BudgetGovernor(profile),
                profile=profile,
                run_id="run_direct_3",
            )
            res3 = await runner3.execute_task(task1, "[STATIC]", "TASK T1")
        finally:
            store3.close()
        tickets3 = await gate.audit_submission(
            scadg2.get_snapshot(), res3.delta, res3.draft_text, "spec_1"
        )
        assert any(t.target_node_id == "F_T1_bad" for t in tickets3)

        # 4) Parallel batched tool dispatch proves concurrent execution on read-only web_fetch batches
        active_fetches = 0
        peak_fetches = 0

        class _ConcurrentWebTools:
            async def web_search(
                self, query: str, scadg: SCADGProtocol
            ) -> tuple[EvidenceNode, str]:
                ev = EvidenceNode(
                    id=f"E_web_{abs(hash(query)) % 10000}",
                    source_type=EvidenceSourceType.WEB_SEARCH,
                    locator=f"ddg://{query}",
                    quote_or_stdout=f"Result for {query}",
                )
                return ev, ev.quote_or_stdout

            async def web_fetch(self, url: str, scadg: SCADGProtocol) -> tuple[EvidenceNode, str]:
                nonlocal active_fetches, peak_fetches
                active_fetches += 1
                peak_fetches = max(peak_fetches, active_fetches)
                await asyncio.sleep(0.05)
                active_fetches -= 1
                ev = EvidenceNode(
                    id=f"E_fetch_{abs(hash(url)) % 10000}",
                    source_type=EvidenceSourceType.WEB_FETCH,
                    locator=url,
                    url=url,
                    quote_or_stdout=f"Fetched {url}",
                )
                return ev, ev.quote_or_stdout

        def _batch_web_responder(_msgs: list[dict[str, str]], _t: ThinkingMode, idx: int) -> str:
            if idx == 0:
                return json.dumps(
                    {
                        "tool_calls": [
                            {"tool": "web_fetch", "args": {"url": "https://a.example.org"}},
                            {"tool": "web_fetch", "args": {"url": "https://b.example.org"}},
                            {"tool": "web_fetch", "args": {"url": "https://c.example.org"}},
                        ]
                    }
                )
            return json.dumps({"draft_text": "Fetched all three pages.", "delta": {}})

        store4 = RunStore(tmp_path / "d4.db")
        try:
            scadg4 = SCADGEngine("run_direct_4")
            ws4 = WorkspaceTools(jail_root=None, scadg=scadg4, run_id="run_direct_4")
            runner4 = SpecialistRunner(
                llm=_RoutingScriptLLM(_batch_web_responder),
                scadg=scadg4,
                bus=MessageBus("run_direct_4", store4, scadg=scadg4),
                workspace=ws4,
                sandbox=sbx,
                web=_ConcurrentWebTools(),
                budget=BudgetGovernor(profile),
                profile=profile,
                run_id="run_direct_4",
                web_enabled=True,
            )
            await runner4.execute_task(task1, "[STATIC]", "TASK T1")
        finally:
            store4.close()
        assert peak_fetches == 3

        # 5) Single-agent wave skips redundant audit_cross_step (even when len(tasks) > 1)
        cross_calls = 0

        def _serial_dag_responder(msgs: list[dict[str, str]], _t: ThinkingMode, _idx: int) -> str:
            nonlocal cross_calls
            sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
            user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            if "Lead Architect" in user_txt:
                return json.dumps(
                    {
                        "decomposable": True,
                        "rationale": "Two sequential stages.",
                        "prompt_facts": [{"id": "P1", "quote": "Budget is $100."}],
                        "global_invariants": [],
                        "constraints": [],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "title": "Stage 1",
                                "objective": "Record P1.",
                                "meta_skill": "rule_compliance_mapper",
                                "depends_on": [],
                            },
                            {
                                "task_id": "T2",
                                "title": "Stage 2",
                                "objective": "Finalize from T1.",
                                "meta_skill": "tradeoff_architect",
                                "depends_on": ["T1"],
                            },
                        ],
                    }
                )
            if "Cross-Step Contradiction Auditor" in sys_txt:
                cross_calls += 1
                return json.dumps({"tickets": []})
            if "combined verification auditor" in sys_txt:
                return json.dumps({"tickets": []})
            if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
                return "Budget is $100."
            if "TASK T1:" in user_txt:
                return json.dumps(
                    {
                        "draft_text": "Budget is $100.",
                        "delta": {
                            "figures": [
                                {
                                    "id": "F_T1_1",
                                    "entity": "plan",
                                    "metric": "budget",
                                    "value": 100,
                                    "raw_text": "$100",
                                    "unit": "USD",
                                    "origin": "PROMPT",
                                    "source_ids": ["P1"],
                                }
                            ]
                        },
                    }
                )
            return json.dumps(
                {
                    "draft_text": "Confirmed $100 budget.",
                    "delta": {
                        "claims": [
                            {
                                "id": "C_T2_1",
                                "text": "Confirmed $100 budget.",
                                "epistemic_tier": "DERIVED",
                                "supported_by": ["F_T1_1"],
                            }
                        ]
                    },
                }
            )

        store5 = RunStore(tmp_path / "d5.db")
        try:
            cfg5 = resolve_config(
                env={
                    "COC_LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test",
                    "COC_DATA_DIR": str(tmp_path / "c5"),
                }
            )
            await RunOrchestrator(
                cfg5, store5, llm_client=_RoutingScriptLLM(_serial_dag_responder)
            ).run("Check $100 budget.", run_id="run_skip_single_cross")
        finally:
            store5.close()
        # Wave 1 had only spec_1 (skipped cross-step); Wave 2 had spec_1 + spec_2 (ran once).
        assert cross_calls == 1

        # 6) Regression guards: % scalar grounding ("6.5% revenue") & final-turn sentence-ending "4." replacement
        scadg6 = SCADGEngine("run_direct_6")
        await scadg6.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[
                    PromptFactNode(
                        id="P1",
                        quote="Adopted revenue $142,000,000 with 6.5% revenue decline, 4000 clients, 4.5 GB, 14 days.",
                    )
                ],
            )
        )

        def _final_turn_resp(_msgs: list[dict[str, str]], _t: ThinkingMode, idx: int) -> str:
            if idx == 0:
                return json.dumps({"tool": "python_sandbox", "args": {"code": "print(4000)"}})
            return json.dumps(
                {
                    "draft_text": "Drop is $9,230,000; across 4000 clients, 4.5 GB, 14 days, shards is 4.",
                    "delta": {
                        "figures": [
                            {
                                "id": "F_T1_drop",
                                "entity": "city",
                                "metric": "rev_drop",
                                "value": 9230000,
                                "raw_text": "142000000 * 0.065 = 9,230,000",
                                "unit": "USD",
                                "origin": "COMPUTED",
                                "source_ids": ["P1"],
                            },
                            {
                                "id": "F_T1_shards",
                                "entity": "db",
                                "metric": "shards",
                                "value": 4,
                                "raw_text": "2 + 3 = 4",
                                "unit": "",
                                "origin": "COMPUTED",
                                "source_ids": ["P1"],
                            },
                        ]
                    },
                }
            )

        store6 = RunStore(tmp_path / "d6.db")
        try:
            ws6 = WorkspaceTools(jail_root=None, scadg=scadg6, run_id="run_direct_6")
            runner6 = SpecialistRunner(
                llm=_RoutingScriptLLM(_final_turn_resp),
                scadg=scadg6,
                bus=MessageBus("run_direct_6", store6, scadg=scadg6),
                workspace=ws6,
                sandbox=sbx,
                web=WebTools(enabled=False),
                budget=BudgetGovernor(profile),
                profile=profile,
                run_id="run_direct_6",
                max_turns=2,
            )
            res6 = await runner6.execute_task(task1, "[STATIC]", "TASK T1")
        finally:
            store6.close()
        by_id6 = {f.id: f for f in res6.delta.figures}
        assert by_id6["F_T1_drop"].value == 9_230_000.0
        assert any(s.startswith("E_sbx_") for s in by_id6["F_T1_drop"].source_ids)
        assert by_id6["F_T1_shards"].value == 5.0
        assert "4000 clients, 4.5 GB, 14 days, shards is 5." in res6.draft_text
    finally:
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_dag_audit_fixes_budget_entry_multi_cycle_and_cascade_recovery(
    tmp_path: Path,
) -> None:
    """DAG skips specialist when budget exhausted at entry, audits/promotes multi-cycle fixes, and clears cascade state."""
    from chain_of_command.agents.auditors import BlindAuditors
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.graph.models import (
        ClaimNode,
        EpistemicTier,
        ExecutionPlan,
        FigureNode,
        FigureOrigin,
        GraphDelta,
        NodeStatus,
        PromptFactNode,
        TaskNode,
    )
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.messaging.bus import MessageBus
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.scheduler.dag import DAGScheduler
    from chain_of_command.scheduler.loop_control import LoopController
    from chain_of_command.tools.sandbox import PythonSandbox

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    projector = PromptProjector("sys", {})
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    store = RunStore(tmp_path / "dag_fixes.db")
    try:
        # 1) Budget already exhausted on entry inside _sem skips execute_task and marks FAILED
        scadg_ex = SCADGEngine("run_ex", store=store)
        budget_ex = BudgetGovernor(cfg.profile)
        while not budget_ex.exhausted():
            budget_ex.record_call(10, 10)
        called = False

        class _NeverCalledSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> Any:
                nonlocal called
                called = True
                return None

        sched_ex = DAGScheduler(
            scadg=scadg_ex,
            store=store,
            bus=MessageBus("run_ex", store, scadg=scadg_ex),
            specialist_runner=_NeverCalledSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=DeterministicGate(sbx),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'),
                projector,
                sbx,
                budget_ex,
                scadg=scadg_ex,
            ),
            loop_controller=LoopController(r_max=1, c_max=0, budget=budget_ex),
            projector=projector,
            budget=budget_ex,
            llm=_RoutingScriptLLM(lambda *_: "{}"),
            sandbox=sbx,
            workspace=WorkspaceTools(None, scadg_ex),
            profile=cfg.profile,
            run_id="run_ex",
        )
        t_skip = TaskNode(
            task_id="T_skip",
            title="Skip",
            objective="Should not run",
            meta_skill="constraint_verifier",
            assigned_agent="spec_1",
        )
        done_ex = await sched_ex._run_task_lifecycle(t_skip, [t_skip], "[STATIC]")
        assert done_ex == []
        assert called is False
        assert t_skip.status == TaskStatus.FAILED

        # 2) Multi-cycle surgical rework: Cycle 1 F_fix fails -> Cycle 2 fixes F_fix cleanly while C_bad2 fails ->
        #    Cycle 3 submits only C_ok -> ACCEPT promotes BOTH F_fix (audited & cleared of rejected_ever) and C_ok!
        scadg_mc = SCADGEngine("run_mc", store=store)
        p1 = PromptFactNode(id="P1", quote="Budget limit is $50.")
        await scadg_mc.commit_delta(
            GraphDelta(agent_id="lead", task_id="intake", prompt_facts=[p1])
        )
        cycle = 0
        from chain_of_command.agents.specialist import SpecialistResult

        class _MultiCycleSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> SpecialistResult:
                nonlocal cycle
                cycle += 1
                if cycle == 1:
                    return SpecialistResult(
                        task_id=t.task_id,
                        agent_id=t.assigned_agent,
                        draft_text="Claim $99 and claim $88.",
                        delta=GraphDelta(
                            agent_id=t.assigned_agent,
                            task_id=t.task_id,
                            figures=[
                                FigureNode(
                                    id="F_fix",
                                    entity="proj",
                                    metric="cost",
                                    value=99.0,
                                    raw_text="$99",
                                    unit="USD",
                                    origin=FigureOrigin.PROMPT,
                                    source_ids=["P1"],
                                    owner_agent=t.assigned_agent,
                                ),
                                FigureNode(
                                    id="F_extra_bad",
                                    entity="proj",
                                    metric="fee",
                                    value=88.0,
                                    raw_text="$88",
                                    unit="USD",
                                    origin=FigureOrigin.PROMPT,
                                    source_ids=["P1"],
                                    owner_agent=t.assigned_agent,
                                ),
                            ],
                        ),
                    )
                if cycle == 2:
                    return SpecialistResult(
                        task_id=t.task_id,
                        agent_id=t.assigned_agent,
                        draft_text="Fixed $50 (@P1) and added follow-up claim.",
                        delta=GraphDelta(
                            agent_id=t.assigned_agent,
                            task_id=t.task_id,
                            figures=[
                                FigureNode(
                                    id="F_fix",
                                    entity="proj",
                                    metric="cost",
                                    value=50.0,
                                    raw_text="$50",
                                    unit="USD",
                                    origin=FigureOrigin.PROMPT,
                                    source_ids=["P1"],
                                    owner_agent=t.assigned_agent,
                                )
                            ],
                            claims=[
                                ClaimNode(
                                    id="C_bad2",
                                    text="Unverified $77 gain.",
                                    epistemic_tier=EpistemicTier.DERIVED,
                                    supported_by=["P1"],
                                    owner_agent=t.assigned_agent,
                                )
                            ],
                        ),
                    )
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="Budget stays at $50 (@P1).",
                    delta=GraphDelta(
                        agent_id=t.assigned_agent,
                        task_id=t.task_id,
                        claims=[
                            ClaimNode(
                                id="C_ok",
                                text="Budget stays within $50 (@P1).",
                                epistemic_tier=EpistemicTier.DERIVED,
                                supported_by=["P1"],
                                owner_agent=t.assigned_agent,
                            )
                        ],
                    ),
                )

        budget_mc = BudgetGovernor(cfg.profile)
        sched_mc = DAGScheduler(
            scadg=scadg_mc,
            store=store,
            bus=MessageBus("run_mc", store, scadg=scadg_mc),
            specialist_runner=_MultiCycleSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=DeterministicGate(sbx),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'),
                projector,
                sbx,
                budget_mc,
                scadg=scadg_mc,
            ),
            loop_controller=LoopController(r_max=3, c_max=0, budget=budget_mc),
            projector=projector,
            budget=budget_mc,
            llm=_RoutingScriptLLM(lambda *_: "{}"),
            sandbox=sbx,
            workspace=WorkspaceTools(None, scadg_mc),
            profile=cfg.profile,
            run_id="run_mc",
        )
        t_mc = TaskNode(
            task_id="T_mc",
            title="Multi-cycle",
            objective="Fix across 3 cycles",
            meta_skill="constraint_verifier",
            assigned_agent="spec_1",
        )
        done_mc = await sched_mc.run(
            ExecutionPlan(
                run_id="run_mc",
                decomposable=False,
                decomposability_rationale="Single.",
                tasks=[t_mc],
                prompt_facts=[p1],
            ),
            "[STATIC]",
        )
        assert done_mc[0].status == TaskStatus.VERIFIED
        snap_mc = scadg_mc.get_snapshot()
        figs_mc = {f.id: f.status for f in snap_mc.figures}
        claims_mc = {c.id: c.status for c in snap_mc.claims}
        assert figs_mc["F_fix"] == NodeStatus.VERIFIED
        assert claims_mc["C_bad2"] == NodeStatus.REJECTED
        assert claims_mc["C_ok"] == NodeStatus.VERIFIED

        # 3) Provenance loser collision surfaces a CONTRADICTION ticket (never passes Stage 3A)
        scadg_los = SCADGEngine("run_los", store=store)
        await scadg_los.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[p1],
                figures=[
                    FigureNode(
                        id="F_high",
                        entity="srv",
                        metric="latency",
                        value=10.0,
                        raw_text="10 ms",
                        unit="ms",
                        origin=FigureOrigin.PROMPT,
                        source_ids=["P1"],
                        owner_agent="lead",
                    )
                ],
            )
        )

        class _LosingCollisionSpec:
            async def execute_task(self, t: TaskNode, _sp: str, _b: str) -> SpecialistResult:
                return SpecialistResult(
                    task_id=t.task_id,
                    agent_id=t.assigned_agent,
                    draft_text="Latency assumed near 99 ms.",
                    delta=GraphDelta(
                        agent_id=t.assigned_agent,
                        task_id=t.task_id,
                        figures=[
                            FigureNode(
                                id="F_low",
                                entity="srv",
                                metric="latency",
                                value=99.0,
                                raw_text="99 ms",
                                unit="ms",
                                origin=FigureOrigin.ASSUMPTION,
                                owner_agent=t.assigned_agent,
                            )
                        ],
                    ),
                )

        budget_los = BudgetGovernor(cfg.profile)
        from tests.fakes import FakeDeterministicGate

        sched_los = DAGScheduler(
            scadg=scadg_los,
            store=store,
            bus=MessageBus("run_los", store, scadg=scadg_los),
            specialist_runner=_LosingCollisionSpec(),  # type: ignore[arg-type] # reason: focused unit spy
            det_gate=FakeDeterministicGate(),
            auditors=BlindAuditors(
                _RoutingScriptLLM(lambda *_: '{"tickets": []}'),
                projector,
                sbx,
                budget_los,
                scadg=scadg_los,
            ),
            loop_controller=LoopController(r_max=0, c_max=0, budget=budget_los),
            projector=projector,
            budget=budget_los,
            llm=_RoutingScriptLLM(lambda *_: '{"actions": []}'),
            sandbox=sbx,
            workspace=WorkspaceTools(None, scadg_los),
            profile=cfg.profile,
            run_id="run_los",
        )
        t_los = TaskNode(
            task_id="T_los",
            title="Collision",
            objective="Emit losing figure",
            meta_skill="constraint_verifier",
            assigned_agent="spec_1",
        )
        done_los = await sched_los.run(
            ExecutionPlan(
                run_id="run_los",
                decomposable=False,
                decomposability_rationale="Single.",
                tasks=[t_los],
                prompt_facts=[p1],
            ),
            "[STATIC]",
        )
        assert done_los[0].status == TaskStatus.BACKED_OFF

        # 4) RunOrchestrator applies patches AFTER synthesis succeeds & persists telemetry on failure
        ws_fail = tmp_path / "ws_synth_fail"
        ws_fail.mkdir()
        (ws_fail / "target.txt").write_text("ORIGINAL\n", encoding="utf-8")

        def _synth_fail_resp(msgs: list[dict[str, str]], _t: ThinkingMode, _i: int) -> str:
            user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
            if "Lead Architect" in user_txt:
                return json.dumps(
                    {
                        "decomposable": False,
                        "rationale": "Single edit.",
                        "prompt_facts": [{"id": "P1", "quote": "Edit target.txt."}],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "title": "Edit",
                                "objective": "Update target.txt",
                                "owner_globs": ["target.txt"],
                            }
                        ],
                    }
                )
            if "context-blind" in sys_txt:
                return json.dumps({"tickets": []})
            if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
                raise RuntimeError("synthesis exploded")
            if "TASK T1:" in user_txt:
                if "TOOL_RESULT" not in user_txt:
                    return json.dumps(
                        {
                            "tool": "stage_file_edit",
                            "args": {"path": "target.txt", "new_content": "MODIFIED\n"},
                        }
                    )
                return json.dumps({"draft_text": "Edited target.txt (@P1).", "delta": {}})
            return "{}"

        orch_fail = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_synth_fail_resp))
        with pytest.raises(RuntimeError, match="synthesis exploded"):
            await orch_fail.run(
                "Edit target.txt.",
                run_id="run_synth_fail",
                workspace_path=ws_fail,
                apply_patches=True,
            )
        assert (ws_fail / "target.txt").read_text(encoding="utf-8") == "ORIGINAL\n"
        st_fail = store.get_run_status("run_synth_fail")
        assert st_fail is not None
        assert st_fail.state == RunState.FAILED
        assert st_fail.llm_calls > 0
    finally:
        store.close()
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_specialist_stage_file_edit_guards_missing_content_and_accepts_alias(
    tmp_path: Path,
) -> None:
    ws_dir = tmp_path / "ws_spec_guard"
    ws_dir.mkdir()
    target = ws_dir / "target.txt"
    target.write_text("KEEP_ORIGINAL\n", encoding="utf-8")

    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_DATA_DIR": str(tmp_path / "data"),
        }
    )
    store = RunStore(tmp_path / "spec_guard.db")
    seen_tool_results: list[str] = []
    step = 0

    def _resp(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        nonlocal step
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] != "system")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": False,
                    "rationale": "Single file update.",
                    "prompt_facts": [{"id": "P1", "quote": "Safely edit target.txt."}],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Edit Target",
                            "objective": "Update target.txt safely.",
                            "owner_globs": ["target.txt"],
                        }
                    ],
                }
            )
        if "context-blind" in sys_txt or "combined verification auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "Cross-Step Contradiction Auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Updated target.txt safely."
        if "TASK T1:" in user_txt:
            if "TOOL_RESULT" in user_txt:
                seen_tool_results.append(user_txt)
            step += 1
            if step == 1:
                return json.dumps({"tool": "stage_file_edit", "args": {"path": "target.txt"}})
            if step == 2:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "target.txt", "content": "UPDATED_SAFELY\n"},
                    }
                )
            return json.dumps({"draft_text": "Edited target.txt (@P1).", "delta": {}})
        return "{}"

    orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_resp))
    try:
        res = await orch.run(
            "Safely edit target.txt.",
            run_id="run_spec_guard",
            workspace_path=ws_dir,
            apply_patches=True,
        )
        assert res.applied_patches == ["target.txt"]
        assert target.read_text(encoding="utf-8") == "UPDATED_SAFELY\n"
        assert any("missing required 'new_content' argument" in tr for tr in seen_tool_results)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_specialist_drops_non_python_constraints_and_prompts_stage_file_edit(
    tmp_path: Path,
) -> None:
    """Stress 6 regressions: invalid English ConstraintNode.expression_py is dropped & unapplied edits flagged."""
    from chain_of_command.agents.specialist import _coerce_delta
    from chain_of_command.graph.models import TaskNode

    task = TaskNode(
        task_id="T1",
        title="Fix division",
        objective="Update math_ops.py",
        meta_skill="quantitative_modeler",
        assigned_agent="spec_1",
        owner_globs=["math_ops.py"],
    )
    delta, _ = _coerce_delta(
        {
            "draft_text": "Checked division.",
            "delta": {
                "constraints": [
                    {
                        "id": "K_T1_bad",
                        "description": "English rule",
                        "expression_py": "b == 0 implies raises ZeroDivisionError",
                    },
                    {
                        "id": "K_T1_ok",
                        "description": "Assert unwrap",
                        "expression_py": "assert ratio > 0",
                    },
                ]
            },
        },
        task,
    )
    assert [c.id for c in delta.constraints] == ["K_T1_ok"]
    assert delta.constraints[0].expression_py == "ratio > 0"

    ws_dir = tmp_path / "ws_s6"
    ws_dir.mkdir()
    math_py = ws_dir / "math_ops.py"
    math_py.write_text("def divide(a, b):\n    return a * b\n", encoding="utf-8")
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_PROFILE": "low_mem",
            "COC_DATA_DIR": str(tmp_path / "coc_s6"),
        }
    )
    store = RunStore(tmp_path / "s6.db")
    seen_spec_prompts: list[str] = []
    spec_turns = 0

    def _resp(msgs: list[dict[str, str]], _tmode: ThinkingMode, _idx: int) -> str:
        nonlocal spec_turns
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] != "system")
        if "Lead Architect" in user_txt:
            return json.dumps(
                {
                    "decomposable": False,
                    "rationale": "Fix math_ops.py.",
                    "prompt_facts": [{"id": "P1", "quote": "Fix divide in math_ops.py."}],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Fix math_ops",
                            "objective": "Fix divide in math_ops.py.",
                            "owner_globs": ["math_ops.py"],
                        }
                    ],
                }
            )
        if "merged combined" in sys_txt or "combined verification auditor" in sys_txt:
            return json.dumps({"tickets": []})
        if "APPROVED SCADG SYNTHESIS OUTLINE" in user_txt:
            return "Updated math_ops.py cleanly."
        if "TASK T1:" in user_txt:
            seen_spec_prompts.append(user_txt)
            spec_turns += 1
            if spec_turns == 1:
                # Simulate model emitting prose code fence instead of stage_file_edit
                return json.dumps(
                    {
                        "draft_text": "```python\ndef divide(a, b):\n    return a / b\n```",
                        "delta": {},
                    }
                )
            if spec_turns == 2:
                return json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {
                            "path": "math_ops.py",
                            "new_content": "def divide(a, b):\n    return a / b\n",
                        },
                    }
                )
            if spec_turns == 3:
                return json.dumps(
                    {
                        "tool": "python_sandbox",
                        "args": {
                            "code": "from math_ops import divide\nassert divide(10, 2) == 5.0\nprint('OK_OVERLAY')"
                        },
                    }
                )
            return json.dumps(
                {
                    "draft_text": "Staged math_ops.py fix (@P1).",
                    "delta": {
                        "constraints": [
                            {
                                "id": "K_T1_bad",
                                "description": "bad",
                                "expression_py": "b == 0 raises",
                            }
                        ]
                    },
                }
            )
        return "{}"

    orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_resp))
    try:
        res = await orch.run(
            "Fix divide in math_ops.py.",
            run_id="run_s6_fix",
            workspace_path=ws_dir,
            apply_patches=True,
        )
        assert res.applied_patches == ["math_ops.py"]
        assert "return a / b" in math_py.read_text(encoding="utf-8")
        assert any("calling `stage_file_edit`" in p for p in seen_spec_prompts)
        assert any("OK_OVERLAY" in p for p in seen_spec_prompts)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_hardening_lead_specialist_synthesizer_and_orchestrator_apply_patches(
    tmp_path: Path,
) -> None:
    """Verify lead voting/glob overlap, specialist shadow hydration/ordinal guard, synthesizer code preservation, and apply_patches=False."""
    from chain_of_command.agents.det_gate import DeterministicGate
    from chain_of_command.agents.lead import LeadArchitect, _break_cycles, _normalize_meta_skill
    from chain_of_command.agents.specialist import SpecialistRunner
    from chain_of_command.agents.synthesizer import Synthesizer
    from chain_of_command.graph.models import (
        FigureNode,
        FigureOrigin,
        GraphDelta,
        GraphSnapshot,
        PromptFactNode,
        TaskNode,
    )
    from chain_of_command.graph.projector import PromptProjector
    from chain_of_command.graph.scadg import SCADGEngine
    from chain_of_command.messaging.bus import MessageBus
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.scheduler.orchestrator import RunOrchestrator
    from chain_of_command.tools.sandbox import PythonSandbox
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import WorkspaceTools
    from tests.fakes import FakeLLMClient, FakeSandbox

    # 1. Lead meta-skill normalization ignores empty/short substrings and glob overlap serializes ./ & **.
    assert _normalize_meta_skill("") == "quantitative_modeler"
    assert _normalize_meta_skill("no") == "quantitative_modeler"
    t1 = TaskNode(
        task_id="T1",
        title="Wildcard",
        objective="Obj1",
        meta_skill="code_auditor",
        assigned_agent="spec_1",
        owner_globs=["./src/**/*.py"],
    )
    t2 = TaskNode(
        task_id="T2",
        title="Leaf",
        objective="Obj2",
        meta_skill="code_auditor",
        assigned_agent="spec_2",
        owner_globs=["src/app.py"],
    )
    cleaned = _break_cycles([t1, t2])
    assert "T1" in cleaned[1].depends_on

    # 2. Lead voting raises when all parallel samples fail instead of swallowing errors.
    cfg_slm = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "COC_PROFILE": "slm",
        }
    )

    class _BoomLLM:
        last_repair_calls = 0

        async def complete_json_with_repair(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("backend down")

    lead = LeadArchitect(
        _BoomLLM(),  # type: ignore[arg-type] # reason: minimal error stub for voting failure check
        PromptProjector("CONST", {"quantitative_modeler": "desc"}),
        BudgetGovernor(cfg_slm.profile),
        cfg_slm.profile,
    )
    with pytest.raises(RuntimeError, match="backend down"):
        await lead.plan_run("Test.", run_id="run_vote_err")

    # 3. Specialist shadow-safe _coc_json/_coc_math hydration and structural label protection ('Phase 4').
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    store = RunStore(tmp_path / "spec_syn.db")
    try:
        scadg = SCADGEngine("run_spec_guard")
        await scadg.commit_delta(
            GraphDelta(
                agent_id="lead",
                task_id="intake",
                prompt_facts=[PromptFactNode(id="P1", quote="Keep Phase 4 under 10 items.")],
            )
        )
        t_hyd = TaskNode(
            task_id="T1",
            title="Hydrate",
            objective="Compute.",
            meta_skill="quantitative_modeler",
            assigned_agent="spec_1",
        )
        hyd_llm = FakeLLMClient(
            [
                json.dumps(
                    {
                        "draft_text": "Phase 4 shards is 4.",
                        "compute": {"json": "9", "math": "3"},
                        "delta": {
                            "figures": [
                                {
                                    "id": "F_s",
                                    "entity": "db",
                                    "metric": "shards",
                                    "value": 4,
                                    "raw_text": "2 + 3 = 4",
                                    "unit": "",
                                    "origin": "COMPUTED",
                                    "source_ids": ["P1"],
                                }
                            ]
                        },
                    }
                )
            ]
        )
        spec = SpecialistRunner(
            llm=hyd_llm,
            scadg=scadg,
            bus=MessageBus("run_spec_guard", store, scadg=scadg),
            workspace=WorkspaceTools(jail_root=None, scadg=scadg, run_id="run_spec_guard"),
            sandbox=sbx,
            web=WebTools(enabled=False),
            budget=BudgetGovernor(cfg_slm.profile),
            profile=cfg_slm.profile,
            run_id="run_spec_guard",
            max_turns=1,
        )
        spec_res = await spec.execute_task(t_hyd, "[STATIC]", "Compute.")
        assert spec_res.draft_text == "Phase 4 shards is 5."

        # 4. Synthesizer fallback preserves fenced code blocks (including '999') while stripping leaked prose tokens cleanly.
        snap_syn = GraphSnapshot(
            run_id="run_syn_fb",
            figures=[
                FigureNode(
                    id="F1",
                    entity="sys",
                    metric="rate",
                    value=10.0,
                    raw_text="10%",
                    unit="%",
                    origin=FigureOrigin.PROMPT,
                    source_ids=["P1"],
                )
            ],
        )
        code_and_leak = "Rate is 10%. Leaked 42 here.\n\n```python\nx = 999\n```"
        syn = Synthesizer(
            FakeLLMClient([code_and_leak, code_and_leak]),
            PromptProjector("CONST", {"quantitative_modeler": "desc"}),
            DeterministicGate(FakeSandbox()),
            BudgetGovernor(cfg_slm.profile),
            cfg_slm.profile,
        )
        final_syn, leftover_syn = await syn.compile_final_answer("[STATIC]", snap_syn)
        assert leftover_syn == []
        assert "x = 999" in final_syn
        assert "42" not in final_syn
        assert "[removed]" not in final_syn

        # 5. Orchestrator apply_patches=False leaves STAGED_FILE_EDITS absent in synthesis prompt.
        ws_dir = tmp_path / "ws_no_apply"
        ws_dir.mkdir()
        (ws_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
        seen_synth_prompts: list[str] = []

        class _OrchNoApplyLLM(FakeLLMClient):
            async def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
                prompt_text = "\n".join(m.get("content", "") for m in messages)
                if "VERIFIED_FIGURES:" in prompt_text:
                    seen_synth_prompts.append(prompt_text)
                return await super().complete(messages, **kwargs)

        cfg_no_apply = cfg_slm.model_copy(
            update={"profile": resolve_config(env={"COC_PROFILE": "low_mem"}).profile}
        )
        orch_llm = _OrchNoApplyLLM(
            [
                json.dumps(
                    {
                        "decomposable": True,
                        "prompt_facts": [],
                        "global_invariants": [],
                        "constraints": [],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "title": "Edit",
                                "objective": "Stage edit.",
                                "meta_skill": "code_auditor",
                                "assigned_agent": "spec_1",
                                "owner_globs": ["app.py"],
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "tool": "stage_file_edit",
                        "args": {"path": "app.py", "new_content": "x = 2\n"},
                    }
                ),
                json.dumps({"draft_text": "Proposed x = 2.", "delta": {"claims": []}}),
                json.dumps({"verdict": "ACCEPT", "tickets": []}),
                "Complete code delivered directly.",
            ]
        )
        orch = RunOrchestrator(cfg_no_apply, store, llm_client=orch_llm)
        orch_res = await orch.run(
            "Update app.py.",
            run_id="run_no_apply",
            workspace_path=ws_dir,
            apply_patches=False,
        )
        assert orch_res.applied_patches == []
        assert (ws_dir / "app.py").read_text(encoding="utf-8") == "x = 1\n"
        assert seen_synth_prompts and "STAGED_FILE_EDITS:" not in seen_synth_prompts[0]
    finally:
        store.close()
        sbx.cleanup_all()


@pytest.mark.asyncio
async def test_orchestrator_build_mode_snake_passthrough_and_env_role_tiering(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """End-to-end build mode: Lead sets build, 150ms [DESIGN_DEFAULT] passes, Synthesizer does 0 calls, env role routing works."""
    cfg = resolve_config(
        env={
            "COC_LLM_PROVIDER": "openai",
            "COC_LLM_MODEL": "heavy-model",
            "OPENAI_API_KEY": "sk-test",
            "COC_PROFILE": "low_mem",
            "COC_DATA_DIR": str(tmp_path / "data"),
        }
    )
    store = RunStore(tmp_path / "build_e2e.db")
    calls_seen: list[str] = []

    def _script(msgs: list[dict[str, str]], _t: ThinkingMode, _idx: int) -> str:
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "Lead Architect" in user_txt:
            calls_seen.append("lead")
            return json.dumps(
                {
                    "decomposable": False,
                    "verification_mode": "build",
                    "rationale": "Single self-contained HTML deliverable.",
                    "prompt_facts": [{"id": "P1", "quote": "Create a Snake game in HTML5 Canvas."}],
                    "global_invariants": [],
                    "constraints": [],
                    "tasks": [
                        {
                            "task_id": "T1",
                            "title": "Build Snake",
                            "objective": "Write playable Snake HTML.",
                            "meta_skill": "tradeoff_architect",
                            "depends_on": [],
                        }
                    ],
                }
            )
        if "combined verification auditor" in sys_txt:
            calls_seen.append("auditor")
            assert "BUILD MODE:" in sys_txt
            return json.dumps({"tickets": []})
        if "Single-Voice Evidence-Locked Synthesizer" in user_txt:
            calls_seen.append("synthesizer")
            return "Should not synthesize again!"
        calls_seen.append("specialist")
        assert "[STATIC PREFIX B]" not in sys_txt
        assert user_txt.startswith("[STATIC PREFIX B]")
        return json.dumps(
            {
                "draft_text": (
                    "Playable Snake with 150ms tick [DESIGN_DEFAULT].\n\n"
                    "```html\n<canvas id='snake'></canvas><script>const speed = 150;</script>\n```"
                ),
                "delta": {
                    "claims": [
                        {
                            "id": "C_snake",
                            "text": "Tick speed is 150ms [DESIGN_DEFAULT].",
                            "epistemic_tier": "PARAMETRIC_PROPOSED",
                        }
                    ]
                },
            }
        )

    try:
        orch = RunOrchestrator(cfg, store, llm_client=_RoutingScriptLLM(_script))
        res = await orch.run("Create a Snake game in HTML5 Canvas.", run_id="run_snake_fast")
        assert res.status.state == RunState.COMPLETED
        assert res.snapshot.tasks[0].status == TaskStatus.VERIFIED
        assert "synthesizer" not in calls_seen
        assert "<canvas id='snake'>" in res.final_answer
        events = {e["type"]: e["payload"] for e in store.list_events("run_snake_fast")}
        assert events["plan_compiled"]["verification_mode"] == "build"

        # Verify opt-in role model routing constructs separate LLMClients & closes them cleanly.
        created_models: list[str] = []
        closed_models: list[str] = []

        class _FakeRoleClient:
            def __init__(self, endpoint: Any) -> None:
                self.model = endpoint.model
                created_models.append(endpoint.model)

            async def complete_json_with_repair(
                self, msgs: list[dict[str, str]], **_kw: Any
            ) -> Any:
                raw = _script(msgs, "off", len(created_models))
                return LLMResponse(text=raw, model=self.model), ParsedOutput(
                    payload=json.loads(raw)
                )

            async def complete(self, msgs: list[dict[str, str]], **_kw: Any) -> LLMResponse:
                return LLMResponse(text=_script(msgs, "off", len(created_models)), model=self.model)

            async def aclose(self) -> None:
                closed_models.append(self.model)

        monkeypatch.setenv("COC_MODEL_BUILD", "fast-builder-20b")
        monkeypatch.setenv("COC_MODEL_AUDITOR", "fast-auditor-20b")
        monkeypatch.setenv("COC_MODEL_SYNTH", "fast-synth-20b")
        from unittest.mock import patch

        with patch("chain_of_command.scheduler.orchestrator.LLMClient", _FakeRoleClient):
            orch_tiered = RunOrchestrator(cfg, store)
            res_tiered = await orch_tiered.run(
                "Create a Snake game in HTML5 Canvas.", run_id="run_tiered_1"
            )
            assert res_tiered.status.state == RunState.COMPLETED
        assert "heavy-model" in created_models
        assert "fast-builder-20b" in created_models
        assert "fast-auditor-20b" in created_models
        assert set(closed_models) == {
            "heavy-model",
            "fast-builder-20b",
            "fast-auditor-20b",
            "fast-synth-20b",
        }
    finally:
        store.close()


@pytest.mark.asyncio
async def test_lead_owner_globs_none_vs_empty_ws_and_hydrate_compute_guards(tmp_path: Path) -> None:
    """Lead clears owner_globs only when workspace_listing is None; Specialist compute skips prose expr & preserves builtins."""
    from chain_of_command.agents.lead import _coerce_plan
    from chain_of_command.agents.specialist import SpecialistRunner
    from chain_of_command.graph.models import EvidenceNode, EvidenceSourceType, GraphDelta, TaskNode
    from chain_of_command.scheduler.budget import BudgetGovernor
    from chain_of_command.tools.sandbox import PythonSandbox
    from chain_of_command.tools.web_search import WebTools
    from chain_of_command.tools.workspace import WorkspaceTools
    from tests.fakes import FakeLLMClient, FakeMessageBus, FakeSCADG

    raw_plan = {
        "decomposable": False,
        "tasks": [
            {
                "task_id": "T1",
                "title": "Build",
                "objective": "Create snake.html",
                "meta_skill": "tradeoff_architect",
                "owner_globs": ["snake.html"],
            }
        ],
    }
    plan_no_ws = _coerce_plan(
        raw_plan, prompt="Create snake.html", run_id="r1", workspace_listing=None
    )
    assert plan_no_ws.tasks[0].owner_globs == []
    plan_empty_ws = _coerce_plan(
        raw_plan, prompt="Create snake.html", run_id="r2", workspace_listing=[]
    )
    assert plan_empty_ws.tasks[0].owner_globs == ["snake.html"]

    cfg = resolve_config(env={"COC_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"})
    scadg = FakeSCADG("run_hyd_guard")
    await scadg.commit_delta(
        GraphDelta(
            agent_id="spec_1",
            task_id="T1",
            evidence=[
                EvidenceNode(
                    id="E_sbx_verified1",
                    source_type=EvidenceSourceType.PYTHON_SANDBOX,
                    locator="sandbox://ok",
                    quote_or_stdout="roots: [40, 60]\nsum: 100\n",
                    verified=True,
                )
            ],
        )
    )
    sbx = PythonSandbox(timeout_sec=10, rss_limit_mb=512, vmem_limit_mb=1536)
    try:
        spec = SpecialistRunner(
            FakeLLMClient([]),
            scadg,
            FakeMessageBus(),
            WorkspaceTools(None, scadg),
            sbx,
            WebTools(),
            BudgetGovernor(cfg.profile),
            cfg.profile,
            run_id="run_hyd_guard",
        )
        task = TaskNode(
            task_id="T1",
            title="Solve",
            objective="Solve quadratic",
            meta_skill="quantitative_modeler",
            assigned_agent="spec_1",
        )
        hydrated, err = await spec._hydrate_computed_payload(
            {
                "compute": {"total": "sum([60, 40])", "roots": "[60, 40]"},
                "delta": {
                    "figures": [
                        {
                            "id": "F_T1_1",
                            "entity": "x",
                            "metric": "sum",
                            "value": 100.0,
                            "expr": "larger root of t^2 - 100*t + 2400",
                            "source_ids": ["E_sbx_verified1"],
                        }
                    ]
                },
            },
            task,
            allow_retry=True,
        )
        assert err is None
        assert hydrated["delta"]["figures"][0]["value"] == 100.0
    finally:
        sbx.cleanup_all()
