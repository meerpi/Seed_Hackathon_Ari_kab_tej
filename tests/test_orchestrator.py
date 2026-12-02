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
        if "[STATIC PREFIX A]" in sys_txt and "[STATIC PREFIX B]" in sys_txt:
            static_prefixes_seen.append(sys_txt)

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
