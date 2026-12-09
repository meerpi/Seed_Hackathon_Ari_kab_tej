"""Deadlock-free async actor mailbox bus with priority ordering, caps, and SCADG fast-path."""

from __future__ import annotations

import asyncio
import itertools
import uuid
from collections import defaultdict

from chain_of_command.contracts import RunStoreProtocol, SCADGProtocol
from chain_of_command.graph.models import MessageIntent, PeerEnvelope

INTENT_PRIORITY: dict[MessageIntent, int] = {
    MessageIntent.INVALIDATION: 1,
    MessageIntent.FLAG_CONFLICT: 2,
    MessageIntent.REWORK_TICKET: 3,
    MessageIntent.SHARE_CONSTRAINT: 4,
    MessageIntent.SHARE_EVIDENCE: 4,
    MessageIntent.QUERY_PEER: 5,
    MessageIntent.ANSWER_PEER: 5,
    MessageIntent.ESCALATE_LEAD: 6,
}


class MessageBus:
    """Async P2P priority mailbox bus implementing `MessageBusProtocol`."""

    def __init__(
        self,
        run_id: str,
        store: RunStoreProtocol,
        scadg: SCADGProtocol | None = None,
        *,
        query_timeout_sec: float = 4.0,
        max_hops: int = 2,
        max_pair_exchanges: int = 3,
        enable_query_peer: bool = True,
    ) -> None:
        self.run_id = run_id
        self._store = store
        self._scadg = scadg
        self._query_timeout_sec = max(0.01, query_timeout_sec)
        self._max_hops = max(0, max_hops)
        self._max_pair_exchanges = max(0, max_pair_exchanges)
        self._enable_query_peer = enable_query_peer

        self._queues: dict[str, asyncio.PriorityQueue[tuple[int, int, PeerEnvelope]]] = {}
        self._exited: set[str] = set()
        self._seq = itertools.count()
        self._pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._wait_for: dict[str, dict[str, int]] = defaultdict(dict)
        self._pending: dict[str, tuple[str, asyncio.Future[PeerEnvelope | None]]] = {}
        self._pending_by_target: dict[str, set[str]] = defaultdict(set)

    def register(self, agent_id: str) -> None:
        """Register or re-activate an agent's priority mailbox queue."""
        self._queues.setdefault(agent_id, asyncio.PriorityQueue())
        self._exited.discard(agent_id)

    def unregister(self, agent_id: str) -> None:
        """Remove an agent mailbox and unblock any waiters targeting it."""
        self._queues.pop(agent_id, None)
        self._resolve_target_waiters(agent_id)

    def mark_exited(self, agent_id: str) -> None:
        """Mark an agent exited so future queries skip waits and live waiters unblock immediately."""
        self._exited.add(agent_id)
        self._resolve_target_waiters(agent_id)

    def reset_phase_budgets(self) -> None:
        """Reset per-pair `QUERY_PEER` counts between execution waves/phases."""
        self._pair_counts.clear()

    def would_deadlock(self, from_agent: str, to_agent: str) -> bool:
        """Return True if adding wait edge `from_agent -> to_agent` closes a wait-for cycle."""
        if from_agent == to_agent:
            return True
        stack = [to_agent]
        visited: set[str] = set()
        while stack:
            curr = stack.pop()
            if curr == from_agent:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            stack.extend(self._wait_for.get(curr, ()))
        return False

    def _resolve_target_waiters(self, target_agent: str) -> None:
        for corr_id in list(self._pending_by_target.get(target_agent, ())):
            entry = self._pending.get(corr_id)
            if entry is not None and not entry[1].done():
                entry[1].set_result(None)

    @staticmethod
    def _pair_key(agent_a: str, agent_b: str) -> tuple[str, str]:
        return (agent_a, agent_b) if agent_a <= agent_b else (agent_b, agent_a)

    def _persist_envelope_sync(self, envelope: PeerEnvelope) -> None:
        self._store.save_message(envelope)
        self._store.append_event(
            self.run_id,
            "peer_message",
            {
                "msg_id": envelope.msg_id,
                "from_agent": envelope.from_agent,
                "to_agent": envelope.to_agent,
                "intent": envelope.intent.value,
                "priority": envelope.priority,
            },
        )

    def _persist_pair_sync(self, first: PeerEnvelope, second: PeerEnvelope) -> None:
        self._persist_envelope_sync(first)
        self._persist_envelope_sync(second)

    async def send(self, envelope: PeerEnvelope) -> bool:
        """Enforce hop/pair caps, persist to `RunStore`, and enqueue onto target priority mailbox."""
        if envelope.run_id != self.run_id:
            raise ValueError(
                f"Envelope run_id {envelope.run_id!r} does not match bus run_id {self.run_id!r}."
            )
        if envelope.hop_count < 0 or envelope.hop_count > min(envelope.max_hops, self._max_hops):
            return False
        if envelope.to_agent in self._exited or envelope.to_agent not in self._queues:
            return False

        if envelope.intent == MessageIntent.QUERY_PEER:
            pair = self._pair_key(envelope.from_agent, envelope.to_agent)
            if self._pair_counts[pair] >= self._max_pair_exchanges:
                return False

        await asyncio.to_thread(self._persist_envelope_sync, envelope)
        queue = self._queues.get(envelope.to_agent)
        if queue is None or envelope.to_agent in self._exited:
            return False
        if envelope.intent == MessageIntent.QUERY_PEER:
            pair = self._pair_key(envelope.from_agent, envelope.to_agent)
            self._pair_counts[pair] += 1
        await queue.put((envelope.priority, next(self._seq), envelope))
        return True

    async def receive(
        self,
        agent_id: str,
        timeout: float = 0.05,
    ) -> PeerEnvelope | None:
        """Pop the highest-priority (FIFO-tie-broken) message for `agent_id`, or `None` on timeout."""
        queue = self._queues.get(agent_id)
        if queue is None:
            return None
        if timeout <= 0:
            try:
                _, _, envelope = queue.get_nowait()
                return envelope
            except asyncio.QueueEmpty:
                return None
        try:
            _, _, envelope = await asyncio.wait_for(queue.get(), timeout=timeout)
            return envelope
        except TimeoutError:
            return None

    async def query_peer(
        self,
        from_agent: str,
        to_agent: str,
        question: str,
        ref_node_ids: list[str] | None = None,
    ) -> PeerEnvelope | None:
        """Query `to_agent` via SCADG 0ms fast-path first, then bounded deadlock-safe P2P await."""
        if from_agent == to_agent:
            return None

        refs = list(ref_node_ids or ())
        if self._scadg is not None:
            summary = await self._scadg.lookup_entity_summary(to_agent, refs or None)
            if summary:
                corr_id = f"q_{uuid.uuid4().hex[:12]}"
                req_env = PeerEnvelope(
                    msg_id=corr_id,
                    run_id=self.run_id,
                    from_agent=from_agent,
                    to_agent=to_agent,
                    intent=MessageIntent.QUERY_PEER,
                    priority=INTENT_PRIORITY[MessageIntent.QUERY_PEER],
                    ref_node_ids=refs,
                    payload=question,
                    correlation_id=corr_id,
                )
                ans_env = PeerEnvelope(
                    msg_id=f"scadg_{uuid.uuid4().hex[:10]}",
                    run_id=self.run_id,
                    from_agent=to_agent,
                    to_agent=from_agent,
                    intent=MessageIntent.ANSWER_PEER,
                    priority=INTENT_PRIORITY[MessageIntent.ANSWER_PEER],
                    ref_node_ids=refs,
                    payload=summary,
                    correlation_id=corr_id,
                )
                await asyncio.to_thread(self._persist_pair_sync, req_env, ans_env)
                return ans_env

        if not self._enable_query_peer:
            return None
        if to_agent in self._exited or to_agent not in self._queues:
            return None
        if self.would_deadlock(from_agent, to_agent):
            return None

        pair = self._pair_key(from_agent, to_agent)
        if self._pair_counts[pair] >= self._max_pair_exchanges:
            return None

        corr_id = f"q_{uuid.uuid4().hex[:12]}"
        request = PeerEnvelope(
            msg_id=corr_id,
            run_id=self.run_id,
            from_agent=from_agent,
            to_agent=to_agent,
            intent=MessageIntent.QUERY_PEER,
            priority=INTENT_PRIORITY[MessageIntent.QUERY_PEER],
            ref_node_ids=refs,
            payload=question,
            hop_count=0,
            max_hops=self._max_hops,
            correlation_id=corr_id,
        )

        fut: asyncio.Future[PeerEnvelope | None] = asyncio.get_running_loop().create_future()
        wait_counts = self._wait_for[from_agent]
        wait_counts[to_agent] = wait_counts.get(to_agent, 0) + 1
        self._pending[corr_id] = (to_agent, fut)
        self._pending_by_target[to_agent].add(corr_id)
        try:
            if not await self.send(request):
                return None
            if fut.done():
                return fut.result()
            return await asyncio.wait_for(fut, timeout=self._query_timeout_sec)
        except TimeoutError:
            return None
        finally:
            targets = self._wait_for.get(from_agent)
            if targets is not None:
                rem = targets.get(to_agent, 0) - 1
                if rem <= 0:
                    targets.pop(to_agent, None)
                else:
                    targets[to_agent] = rem
                if not targets:
                    self._wait_for.pop(from_agent, None)
            self._pending.pop(corr_id, None)
            pending_set = self._pending_by_target.get(to_agent)
            if pending_set is not None:
                pending_set.discard(corr_id)
                if not pending_set:
                    self._pending_by_target.pop(to_agent, None)

    async def reply(self, request: PeerEnvelope, payload: str) -> None:
        """Reply to a `QUERY_PEER` request, resolving any blocked waiter or enqueuing directly."""
        corr_id = request.correlation_id or request.msg_id
        answer = PeerEnvelope(
            msg_id=f"msg_{uuid.uuid4().hex[:10]}",
            run_id=self.run_id,
            from_agent=request.to_agent,
            to_agent=request.from_agent,
            intent=MessageIntent.ANSWER_PEER,
            priority=INTENT_PRIORITY[MessageIntent.ANSWER_PEER],
            ref_node_ids=list(request.ref_node_ids),
            payload=payload,
            hop_count=0,
            max_hops=self._max_hops,
            correlation_id=corr_id,
        )
        pending = self._pending.get(corr_id)
        if pending is not None and not pending[1].done():
            await asyncio.to_thread(self._persist_envelope_sync, answer)
            if not pending[1].done():
                pending[1].set_result(answer)
                return
            # Waiter timed out or exited during persistence; deliver to mailbox without re-persisting.
            queue = self._queues.get(answer.to_agent)
            if queue is not None and answer.to_agent not in self._exited:
                await queue.put((answer.priority, next(self._seq), answer))
            return
        await self.send(answer)


__all__ = ["INTENT_PRIORITY", "MessageBus"]
