"""Official shared in-memory fakes for cross-lane development and contract testing.

Lanes 1, 2, and 3 must test against these official fakes (matching `contracts.py`)
rather than inventing ad-hoc incompatible mocks.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from chain_of_command.config import ThinkingMode
from chain_of_command.graph.models import (
    CommitResult,
    EvidenceNode,
    EvidenceSourceType,
    GraphDelta,
    GraphSnapshot,
    LLMResponse,
    ParsedOutput,
    PatchBackup,
    PeerEnvelope,
    RejectionTicket,
    RunState,
    RunStatus,
    SandboxResult,
)


class FakeLLMClient:
    """Deterministic scripted fake implementing `LLMClientProtocol`."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or ['{"ok": true}'])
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
        text = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return LLMResponse(
            text=text,
            input_tokens=sum(len(m.get("content", "")) // 4 for m in messages),
            output_tokens=max(1, len(text) // 4),
            model="fake-model",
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
        try:
            payload = json.loads(resp.text)
            if not isinstance(payload, dict):
                return resp, ParsedOutput(
                    reasoning=resp.text,
                    payload=None,
                    parse_error="JSON root must be an object",
                )
            return resp, ParsedOutput(reasoning=resp.text, payload=payload)
        except json.JSONDecodeError as exc:
            return resp, ParsedOutput(reasoning=resp.text, payload=None, parse_error=str(exc))


class FakeRunStore:
    """In-memory fake implementing `RunStoreProtocol`."""

    def __init__(self) -> None:
        self.runs: dict[str, RunStatus] = {}
        self.prompts: dict[str, str] = {}
        self.events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.snapshots: dict[str, GraphSnapshot] = {}
        self.messages: dict[str, list[PeerEnvelope]] = defaultdict(list)
        self.backups: dict[str, list[PatchBackup]] = defaultdict(list)
        self.subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)

    def create_run(self, status: RunStatus, prompt: str) -> None:
        self.runs[status.run_id] = status
        self.prompts[status.run_id] = prompt

    def update_run_status(self, status: RunStatus) -> None:
        self.runs[status.run_id] = status

    def get_run_status(self, run_id: str) -> RunStatus | None:
        return self.runs.get(run_id)

    def list_runs(self, limit: int = 50) -> list[RunStatus]:
        return list(self.runs.values())[:limit]

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, "payload": payload}
        self.events[run_id].append(event)
        for q in self.subscribers[run_id]:
            q.put_nowait(event)

    def save_graph_snapshot(self, snapshot: GraphSnapshot) -> None:
        self.snapshots[snapshot.run_id] = snapshot

    def load_graph_snapshot(self, run_id: str) -> GraphSnapshot | None:
        return self.snapshots.get(run_id)

    def save_message(self, envelope: PeerEnvelope) -> None:
        self.messages[envelope.run_id].append(envelope)

    def list_messages(self, run_id: str) -> list[PeerEnvelope]:
        return list(self.messages[run_id])

    def save_patch_backups(self, backups: list[PatchBackup]) -> None:
        if backups:
            self.backups[backups[0].run_id].extend(backups)

    def load_patch_backups(self, run_id: str) -> list[PatchBackup]:
        return list(self.backups[run_id])

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.subscribers[run_id].append(q)
        return q

    def flush_and_evict(self, run_id: str) -> None:
        self.subscribers.pop(run_id, None)


class FakeSCADG:
    """In-memory fake implementing `SCADGProtocol`."""

    def __init__(self, run_id: str = "run_fake") -> None:
        self._snapshot = GraphSnapshot(run_id=run_id)

    async def commit_delta(
        self,
        delta: GraphDelta,
        expected_version: int | None = None,
    ) -> CommitResult:
        committed: list[str] = []
        self._snapshot.prompt_facts.extend(delta.prompt_facts)
        committed.extend(n.id for n in delta.prompt_facts)
        self._snapshot.evidence.extend(delta.evidence)
        committed.extend(n.id for n in delta.evidence)
        self._snapshot.figures.extend(delta.figures)
        committed.extend(n.id for n in delta.figures)
        self._snapshot.assumptions.extend(delta.assumptions)
        committed.extend(n.id for n in delta.assumptions)
        self._snapshot.claims.extend(delta.claims)
        committed.extend(n.id for n in delta.claims)
        self._snapshot.decisions.extend(delta.decisions)
        committed.extend(n.id for n in delta.decisions)
        self._snapshot.constraints.extend(delta.constraints)
        committed.extend(n.id for n in delta.constraints)
        self._snapshot.edges.extend(delta.edges)
        self._snapshot.version += 1
        return CommitResult(
            accepted=True,
            new_version=self._snapshot.version,
            committed_node_ids=committed,
        )

    async def invalidate_dependents(
        self,
        node_ids: list[str],
        reason: str,
    ) -> list[str]:
        return []

    async def resolve_provenance_collision(
        self,
        node_a: str,
        node_b: str,
    ) -> str | None:
        return None

    async def lookup_entity_summary(
        self,
        target_agent: str,
        ref_ids: list[str] | None = None,
    ) -> str | None:
        return None

    def get_snapshot(self) -> GraphSnapshot:
        return self._snapshot


class FakeMessageBus:
    """In-memory fake implementing `MessageBusProtocol`."""

    def __init__(self) -> None:
        self.queues: dict[str, asyncio.PriorityQueue[tuple[int, int, PeerEnvelope]]] = {}
        self.exited: set[str] = set()
        self._seq = itertools.count()

    def register(self, agent_id: str) -> None:
        self.queues.setdefault(agent_id, asyncio.PriorityQueue())
        self.exited.discard(agent_id)

    def unregister(self, agent_id: str) -> None:
        self.queues.pop(agent_id, None)

    def mark_exited(self, agent_id: str) -> None:
        self.exited.add(agent_id)

    async def send(self, envelope: PeerEnvelope) -> bool:
        if envelope.hop_count > envelope.max_hops:
            return False
        q = self.queues.setdefault(envelope.to_agent, asyncio.PriorityQueue())
        await q.put((envelope.priority, next(self._seq), envelope))
        return True

    async def receive(
        self,
        agent_id: str,
        timeout: float = 0.05,
    ) -> PeerEnvelope | None:
        q = self.queues.get(agent_id)
        if q is None:
            return None
        try:
            _, _, env = await asyncio.wait_for(q.get(), timeout=timeout)
            return env
        except TimeoutError:
            return None

    async def query_peer(
        self,
        from_agent: str,
        to_agent: str,
        question: str,
        ref_node_ids: list[str] | None = None,
    ) -> PeerEnvelope | None:
        return None

    async def reply(self, request: PeerEnvelope, payload: str) -> None:
        return None


class FakeSandbox:
    """Deterministic fake implementing `SandboxProtocol` without spawning processes."""

    async def execute(
        self,
        code: str,
        scadg: Any,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> tuple[EvidenceNode, SandboxResult]:
        node = EvidenceNode(
            id="E_fake_1",
            source_type=EvidenceSourceType.PYTHON_SANDBOX,
            locator="fake://sandbox",
            quote_or_stdout="ok",
            code=code,
            code_hash="fakehash",
            owner_agent=agent_id,
        )
        return node, SandboxResult(ok=True, stdout="ok", duration_ms=1.0, peak_rss_mb=8.0)

    async def execute_batch(
        self,
        checks: dict[str, str],
        scadg: Any,
        agent_id: str,
        ro_workspace: Path | None = None,
    ) -> dict[str, SandboxResult]:
        return {
            key: SandboxResult(ok=True, stdout="True", duration_ms=1.0, peak_rss_mb=8.0)
            for key in checks
        }


class FakeDeterministicGate:
    """In-memory fake implementing `DeterministicGateProtocol`."""

    async def audit_submission(
        self,
        snapshot: GraphSnapshot,
        delta: GraphDelta,
        draft_text: str,
        agent_id: str,
        thinking: str | None = None,
        logprobs: list[dict[str, Any]] | None = None,
    ) -> list[RejectionTicket]:
        return []

    async def audit_synthesis_prose(
        self,
        snapshot: GraphSnapshot,
        final_text: str,
    ) -> list[RejectionTicket]:
        return []


class FakeOrchestrator:
    """In-memory fake implementing `OrchestratorProtocol`."""

    async def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        workspace_path: Path | None = None,
        apply_patches: bool = True,
        blind_output: bool = True,
        progress_cb: Any = None,
    ) -> Any:
        from chain_of_command.graph.models import RunResult

        rid = run_id or "run_fake"
        if progress_cb is not None:
            res = progress_cb(1.0, "completed")
            if asyncio.iscoroutine(res):
                await res
        return RunResult(
            run_id=rid,
            status=RunStatus(
                run_id=rid,
                run_type="team",
                state=RunState.COMPLETED,
                profile="standard",
                model="fake-model",
                progress=1.0,
                phase="completed",
            ),
            final_answer=f"Verified summary for: {prompt}",
            snapshot=GraphSnapshot(run_id=rid),
            blind_output=blind_output,
        )
