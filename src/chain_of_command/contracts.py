"""Frozen interface Protocols connecting Lanes 1 (Ari), 2 (Kabir), and 3 (Tejas).

FROZEN SPINE FILE (Lane 1 — Ari): Teammates code strictly against these Protocols
and test using `tests/fakes.py`. Do not modify without a `[CONTRACT]` PR (`contract-change` label).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from chain_of_command.config import ThinkingMode
from chain_of_command.graph.models import (
    AuditVerdict,
    BaselineResult,
    ClaimNode,
    CommitResult,
    ComparisonReport,
    EvidenceNode,
    GraphDelta,
    GraphSnapshot,
    LLMResponse,
    LoopDecision,
    ParsedOutput,
    PatchBackup,
    PeerEnvelope,
    PromptFactNode,
    ProseAuditMetrics,
    RejectionTicket,
    RunResult,
    RunState,
    RunStatus,
    SandboxResult,
    StagedPatch,
    TaskNode,
)

ProgressCallback = Callable[[float, str], Awaitable[None] | None]


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Universal async LLM client contract (Lane 1 -> all lanes)."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1536,
        expect_logprobs: bool = False,
        thinking_mode: ThinkingMode = "default",
        thinking_budget: int | None = None,
    ) -> LLMResponse: ...

    async def complete_json_with_repair(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1536,
        thinking_mode: ThinkingMode = "default",
    ) -> tuple[LLMResponse, ParsedOutput]: ...


@runtime_checkable
class SCADGProtocol(Protocol):
    """Signed Claim-Assumption-Decision Graph engine contract (Lane 1 <-> Lane 2)."""

    async def commit_delta(
        self,
        delta: GraphDelta,
        expected_version: int | None = None,
    ) -> CommitResult: ...

    async def invalidate_dependents(
        self,
        node_ids: list[str],
        reason: str,
    ) -> list[str]: ...

    async def resolve_provenance_collision(
        self,
        node_a: str,
        node_b: str,
    ) -> str | None: ...

    async def lookup_entity_summary(
        self,
        target_agent: str,
        ref_ids: list[str] | None = None,
    ) -> str | None: ...

    def get_snapshot(self) -> GraphSnapshot: ...


@runtime_checkable
class RunStoreProtocol(Protocol):
    """SQLite persistence + SSE event stream contract (Lane 1 -> Lane 3 Observatory/MCP)."""

    def create_run(self, status: RunStatus, prompt: str) -> None: ...

    def update_run_status(self, status: RunStatus) -> None: ...

    def get_run_status(self, run_id: str) -> RunStatus | None: ...

    def list_runs(self, limit: int = 50) -> list[RunStatus]: ...

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None: ...

    def save_graph_snapshot(self, snapshot: GraphSnapshot) -> None: ...

    def load_graph_snapshot(self, run_id: str) -> GraphSnapshot | None: ...

    def save_message(self, envelope: PeerEnvelope) -> None: ...

    def list_messages(self, run_id: str) -> list[PeerEnvelope]: ...

    def save_patch_backups(self, backups: list[PatchBackup]) -> None: ...

    def load_patch_backups(self, run_id: str) -> list[PatchBackup]: ...

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]: ...

    def flush_and_evict(self, run_id: str) -> None: ...


@runtime_checkable
class PromptProjectorProtocol(Protocol):
    """Prefix-cache-ordered prompt and brief builder (Lane 1 <-> Lane 2)."""

    def build_static_prefix(
        self,
        user_prompt: str,
        prompt_facts: list[PromptFactNode],
        invariants: list[str],
    ) -> str: ...

    def compile_worker_brief(
        self,
        snapshot: GraphSnapshot,
        task: TaskNode,
        suffix_budget_tokens: int,
    ) -> str: ...

    def compile_audit_slice(
        self,
        snapshot: GraphSnapshot,
        target_node_ids: list[str],
    ) -> str: ...

    def compile_synthesis_outline(self, snapshot: GraphSnapshot) -> str: ...


@runtime_checkable
class MessageBusProtocol(Protocol):
    """Any-to-any async priority mailbox bus contract (Lane 1 <-> Lane 2)."""

    def register(self, agent_id: str) -> None: ...

    def unregister(self, agent_id: str) -> None: ...

    def mark_exited(self, agent_id: str) -> None: ...

    async def send(self, envelope: PeerEnvelope) -> bool: ...

    async def receive(
        self,
        agent_id: str,
        timeout: float = 0.05,
    ) -> PeerEnvelope | None: ...

    async def query_peer(
        self,
        from_agent: str,
        to_agent: str,
        question: str,
        ref_node_ids: list[str] | None = None,
    ) -> PeerEnvelope | None: ...

    async def reply(self, request: PeerEnvelope, payload: str) -> None: ...


@runtime_checkable
class SandboxProtocol(Protocol):
    """Isolated Python/SymPy/Z3 subprocess runner contract (Lane 2 -> Lanes 1 & 3)."""

    async def execute(
        self,
        code: str,
        scadg: SCADGProtocol,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> tuple[EvidenceNode, SandboxResult]: ...

    async def execute_batch(
        self,
        checks: dict[str, str],
        scadg: SCADGProtocol,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> dict[str, SandboxResult]: ...


@runtime_checkable
class WorkspaceToolsProtocol(Protocol):
    """Path-jailed workspace read & staged-edit contract (Lane 2 -> Lanes 1 & 3)."""

    def list_files(self) -> list[str]: ...

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> tuple[EvidenceNode, str]: ...

    def search_files(self, pattern: str) -> list[str]: ...

    def stage_file_edit(
        self,
        agent_id: str,
        path: str,
        new_content: str,
    ) -> StagedPatch: ...

    async def apply_run_patches(
        self,
        run_id: str,
        store: RunStoreProtocol,
    ) -> list[str]: ...


@runtime_checkable
class WebToolsProtocol(Protocol):
    """Opt-in web search and clean page fetch provenance contract (Lane 2)."""

    async def web_search(self, query: str, scadg: SCADGProtocol) -> tuple[EvidenceNode, str]: ...

    async def web_fetch(self, url: str, scadg: SCADGProtocol) -> tuple[EvidenceNode, str]: ...


@runtime_checkable
class DeterministicGateProtocol(Protocol):
    """Stage 3A deterministic verification contract (Lane 2 -> Lane 1)."""

    async def audit_submission(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        draft_text: str,
        agent_id: str,
        thinking: str | None = None,
        logprobs: list[dict[str, Any]] | None = None,
    ) -> list[RejectionTicket]: ...

    async def audit_synthesis_prose(
        self,
        snapshot: GraphSnapshot,
        final_text: str,
    ) -> list[RejectionTicket]: ...


@runtime_checkable
class BlindAuditorsProtocol(Protocol):
    """Stage 3B context-blind MARCH auditors + prompt-free EVSE contract (Lane 2 -> Lane 1)."""

    async def audit_specialist(
        self,
        snapshot: GraphSnapshot,
        task_id: str,
        node_ids: list[str],
        merged: bool,
    ) -> AuditVerdict: ...

    async def audit_cross_step(self, snapshot: GraphSnapshot) -> list[RejectionTicket]: ...

    async def run_evse_probe(self, claim: ClaimNode) -> bool: ...


@runtime_checkable
class BudgetGovernorProtocol(Protocol):
    """Anytime wall-clock & LLM-call budget governor contract (Lane 2 -> Lane 1)."""

    def record_call(self, tokens_in: int, tokens_out: int) -> None: ...

    def is_degraded_mode(self) -> bool: ...

    def allow_voting(self) -> bool: ...

    def allow_evse(self) -> bool: ...

    def has_time_remaining(self) -> bool: ...

    def exhausted(self) -> bool: ...


@runtime_checkable
class LoopControllerProtocol(Protocol):
    """Monotonic defect latching & Conformal Back-Off contract (Lane 2 -> Lane 1)."""

    def validate_rejection_contract(self, ticket: RejectionTicket) -> bool: ...

    def evaluate_rework(
        self,
        task_id: str,
        new_tickets: list[RejectionTicket],
        snapshot: GraphSnapshot,
    ) -> LoopDecision: ...

    async def apply_conformal_backoff(
        self,
        scadg: SCADGProtocol,
        llm: LLMClientProtocol,
        det_gate: DeterministicGateProtocol,
        sandbox: SandboxProtocol,
        tickets: list[RejectionTicket],
    ) -> list[str]: ...


@runtime_checkable
class OrchestratorProtocol(Protocol):
    """Top-level multi-agent team runner contract (Lane 1 -> Lane 3 MCP/CLI/Eval)."""

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
        blind_output: bool = True,
        progress_cb: ProgressCallback | None = None,
    ) -> RunResult: ...


@runtime_checkable
class BaselineRunnerProtocol(Protocol):
    """Unhandicapped single-agent baseline runner contract (Lane 3)."""

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
    ) -> BaselineResult: ...


@runtime_checkable
class ComparatorProtocol(Protocol):
    """Symmetric post-hoc prose analyzer & blind A/B judge contract (Lane 3)."""

    def analyze_prose(
        self,
        prompt: str,
        output_text: str,
        evidence_texts: list[str],
        *,
        run_id: str,
        llm_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_sec: float = 0.0,
        applied_patches_count: int = 0,
    ) -> ProseAuditMetrics: ...

    def compare_runs(
        self,
        team_run_id: str,
        baseline_run_id: str,
        store: RunStoreProtocol,
    ) -> ComparisonReport: ...

    async def blind_judge(
        self,
        prompt: str,
        text_a: str,
        text_b: str,
        judge_llm: LLMClientProtocol,
        seed: int = 42,
    ) -> tuple[Literal["team", "baseline", "tie"], str]: ...


__all__ = [
    "BaselineRunnerProtocol",
    "BlindAuditorsProtocol",
    "BudgetGovernorProtocol",
    "ComparatorProtocol",
    "DeterministicGateProtocol",
    "LLMClientProtocol",
    "LoopControllerProtocol",
    "MessageBusProtocol",
    "OrchestratorProtocol",
    "ProgressCallback",
    "PromptProjectorProtocol",
    "RunState",
    "RunStoreProtocol",
    "SCADGProtocol",
    "SandboxProtocol",
    "WebToolsProtocol",
    "WorkspaceToolsProtocol",
]
