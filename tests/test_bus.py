"""Tests for Task 5: Deadlock-free async actor MessageBus, priority queues, caps, and SCADG fast-path."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from chain_of_command.contracts import MessageBusProtocol
from chain_of_command.graph.models import (
    FigureNode,
    FigureOrigin,
    GraphDelta,
    MessageIntent,
    PeerEnvelope,
)
from chain_of_command.graph.scadg import SCADGEngine
from chain_of_command.graph.store import RunStore
from chain_of_command.messaging import INTENT_PRIORITY, MessageBus


def _env(
    *,
    msg_id: str,
    run_id: str = "run_bus",
    from_agent: str = "spec_1",
    to_agent: str = "spec_2",
    intent: MessageIntent = MessageIntent.QUERY_PEER,
    priority: int | None = None,
    payload: str = "hello",
    hop_count: int = 0,
    max_hops: int = 2,
) -> PeerEnvelope:
    return PeerEnvelope(
        msg_id=msg_id,
        run_id=run_id,
        from_agent=from_agent,
        to_agent=to_agent,
        intent=intent,
        priority=INTENT_PRIORITY[intent] if priority is None else priority,
        payload=payload,
        hop_count=hop_count,
        max_hops=max_hops,
    )


def test_message_bus_satisfies_protocol() -> None:
    store = RunStore(":memory:")
    try:
        bus = MessageBus("run_proto", store)
        assert isinstance(bus, MessageBusProtocol)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_priority_ordering_fifo_ties_hop_and_pair_caps() -> None:
    store = RunStore(":memory:")
    try:
        bus = MessageBus("run_bus", store, query_timeout_sec=1.0)
        bus.register("spec_1")
        bus.register("spec_2")
        bus.register("spec_3")

        # Enqueue QUERY_PEER (5) x2, then higher-priority INVALIDATION (1) -> INVALIDATION pops first,
        # and equal-priority QUERY_PEER preserves FIFO order.
        assert await bus.send(_env(msg_id="m_q1", payload="q1")) is True
        assert await bus.send(_env(msg_id="m_q2", payload="q2")) is True
        assert (
            await bus.send(
                _env(
                    msg_id="m_inv",
                    intent=MessageIntent.INVALIDATION,
                    priority=1,
                    payload="stale A1",
                )
            )
            is True
        )

        first = await bus.receive("spec_2", timeout=0.1)
        second = await bus.receive("spec_2", timeout=0.1)
        third = await bus.receive("spec_2", timeout=0.1)
        assert first is not None and first.msg_id == "m_inv"
        assert second is not None and second.msg_id == "m_q1"
        assert third is not None and third.msg_id == "m_q2"
        assert await bus.receive("spec_2", timeout=0.02) is None

        # Hop cap > max_hops (2) rejected cleanly
        assert await bus.send(_env(msg_id="m_hop_bad", hop_count=3)) is False

        # Unregistered / exited receiver rejected cleanly
        assert await bus.send(_env(msg_id="m_ghost", to_agent="ghost")) is False

        # Pair exchange cap for QUERY_PEER: max 3 per (spec_1, spec_2) unordered pair per phase;
        # we already sent 2 QUERY_PEER messages above -> 3rd succeeds, 4th fails, urgent INVALIDATION still allowed!
        assert await bus.send(_env(msg_id="m_q3", from_agent="spec_2", to_agent="spec_1")) is True
        assert await bus.send(_env(msg_id="m_q4", from_agent="spec_1", to_agent="spec_2")) is False
        assert (
            await bus.send(
                _env(
                    msg_id="m_urg",
                    from_agent="spec_1",
                    to_agent="spec_2",
                    intent=MessageIntent.INVALIDATION,
                    priority=1,
                )
            )
            is True
        )

        # Unrelated pair (spec_1, spec_3) is unaffected, and phase reset reopens (spec_1, spec_2)
        assert await bus.send(_env(msg_id="m_other", to_agent="spec_3")) is True
        bus.reset_phase_budgets()
        assert await bus.send(_env(msg_id="m_after_reset")) is True

        # Messages and SSE events persisted in SQLite
        persisted = store.list_messages("run_bus")
        assert len(persisted) == 7
        events = store.list_events("run_bus")
        assert len(events) == 7
    finally:
        store.close()


@pytest.mark.asyncio
async def test_deadlock_cycle_detection_staggered_exit_scadg_fastpath_and_low_mem() -> None:
    store = RunStore(":memory:")
    try:
        scadg = SCADGEngine("run_deadlock", store=store)
        await scadg.commit_delta(
            GraphDelta(
                agent_id="spec_done",
                task_id="T_done",
                figures=[
                    FigureNode(
                        id="F1",
                        entity="acme",
                        metric="cap",
                        value=2_000_000.0,
                        raw_text="$2M",
                        unit="USD",
                        origin=FigureOrigin.PROMPT,
                        owner_agent="spec_done",
                    )
                ],
            )
        )

        bus = MessageBus("run_deadlock", store, scadg=scadg, query_timeout_sec=4.0)
        for aid in ("spec_1", "spec_2", "spec_3", "spec_done"):
            bus.register(aid)

        # 1. Exited peer with SCADG data -> 0ms fast-path resolves immediately without blocking!
        bus.mark_exited("spec_done")
        t0 = time.monotonic()
        fast = await bus.query_peer("spec_1", "spec_done", "What is budget?", ref_node_ids=["F1"])
        assert time.monotonic() - t0 < 0.2
        assert fast is not None
        assert fast.intent == MessageIntent.ANSWER_PEER
        assert "$2M" in fast.payload

        # 2. Exited peer with NO SCADG data -> returns None immediately (<0.1s, never 4s)
        bus.register("spec_empty_exit")
        bus.mark_exited("spec_empty_exit")
        t1 = time.monotonic()
        assert await bus.query_peer("spec_1", "spec_empty_exit", "Anything?") is None
        assert time.monotonic() - t1 < 0.1

        # 3. Simultaneous 2-cycle deadlock (spec_1 <-> spec_2): one edge aborts immediately, then exit unblocks other
        async def _abort_on_cycle() -> PeerEnvelope | None:
            res = await bus.query_peer("spec_2", "spec_1", "Question from 2")
            bus.mark_exited("spec_2")
            return res

        t2 = time.monotonic()
        res_1, res_2 = await asyncio.gather(
            bus.query_peer("spec_1", "spec_2", "Question from 1"),
            _abort_on_cycle(),
        )
        assert time.monotonic() - t2 < 0.5
        assert res_2 is None
        assert res_1 is None

        # 4. 3-cycle deadlock (spec_a -> spec_b -> spec_c -> spec_a) + real live reply resolution
        bus_3 = MessageBus("run_3c", store, query_timeout_sec=4.0)
        for aid in ("spec_a", "spec_b", "spec_c"):
            bus_3.register(aid)

        task_ab = asyncio.create_task(bus_3.query_peer("spec_a", "spec_b", "A asks B"))
        await asyncio.sleep(0.01)
        task_bc = asyncio.create_task(bus_3.query_peer("spec_b", "spec_c", "B asks C"))
        await asyncio.sleep(0.01)

        t3 = time.monotonic()
        res_ca = await bus_3.query_peer("spec_c", "spec_a", "C asks A")
        assert time.monotonic() - t3 < 0.2
        assert res_ca is None  # 3-cycle broken immediately!

        # spec_c answers spec_b, then spec_b answers spec_a -> both resolve with live payloads!
        msg_bc = await bus_3.receive("spec_c", timeout=0.1)
        assert msg_bc is not None
        await bus_3.reply(msg_bc, "Answer from C")
        ans_bc = await task_bc
        assert ans_bc is not None and ans_bc.payload == "Answer from C"

        msg_ab = await bus_3.receive("spec_b", timeout=0.1)
        assert msg_ab is not None
        await bus_3.reply(msg_ab, "Answer from B")
        ans_ab = await task_ab
        assert ans_ab is not None and ans_ab.payload == "Answer from B"

        # 5. Mid-wait exit unblocks waiter immediately (<0.1s)
        bus_exit = MessageBus("run_exit", store, query_timeout_sec=4.0)
        bus_exit.register("waiter")
        bus_exit.register("worker")
        wait_task = asyncio.create_task(bus_exit.query_peer("waiter", "worker", "Still alive?"))
        await asyncio.sleep(0.01)
        t4 = time.monotonic()
        bus_exit.mark_exited("worker")
        assert await wait_task is None
        assert time.monotonic() - t4 < 0.1

        # 6. LOW_MEM (enable_query_peer=False): SCADG fast-path works, live wait disabled immediately
        bus_low = MessageBus(
            "run_deadlock", store, scadg=scadg, query_timeout_sec=4.0, enable_query_peer=False
        )
        bus_low.register("spec_1")
        bus_low.register("spec_live")
        assert (
            await bus_low.query_peer("spec_1", "spec_done", "Get cap", ref_node_ids=["F1"])
            is not None
        )
        assert await bus_low.query_peer("spec_1", "spec_live", "Live Q") is None

        # 7. Timeout cleanup + late reply delivers cleanly via mailbox + unregister unblocks waiters
        bus_to = MessageBus("run_to", store, query_timeout_sec=0.05)
        bus_to.register("a1")
        bus_to.register("a2")
        assert await bus_to.query_peer("a1", "a2", "Timeout?") is None
        assert bus_to.would_deadlock("a2", "a1") is False
        req_to = await bus_to.receive("a2", timeout=0.05)
        assert req_to is not None
        await bus_to.reply(req_to, "Late reply")
        late = await bus_to.receive("a1", timeout=0.05)
        assert (
            late is not None
            and late.intent == MessageIntent.ANSWER_PEER
            and late.payload == "Late reply"
        )

        # Unregister mid-query resolves waiter immediately (<0.1s)
        bus_unreg = MessageBus("run_unreg", store, query_timeout_sec=4.0)
        bus_unreg.register("u1")
        bus_unreg.register("u2")
        t_wait = asyncio.create_task(bus_unreg.query_peer("u1", "u2", "Still here?"))
        await asyncio.sleep(0.01)
        t5 = time.monotonic()
        bus_unreg.unregister("u2")
        assert await t_wait is None
        assert time.monotonic() - t5 < 0.1

        # Delayed reply finishing persistence right as waiter times out must deliver to mailbox once
        bus_race = MessageBus("run_race", store, query_timeout_sec=0.03)
        bus_race.register("r1")
        bus_race.register("r2")
        orig_persist = bus_race._persist_envelope_sync

        def _slow_persist(env: PeerEnvelope) -> None:
            if env.intent == MessageIntent.ANSWER_PEER:
                time.sleep(0.10)
            orig_persist(env)

        bus_race._persist_envelope_sync = _slow_persist  # type: ignore[method-assign] # reason: deterministic timeout race simulation
        q_task = asyncio.create_task(bus_race.query_peer("r1", "r2", "Slow race?"))
        req_r = await bus_race.receive("r2", timeout=0.1)
        assert req_r is not None
        await bus_race.reply(req_r, "Recovered late answer")
        assert await q_task is None
        mailbox_msg = await bus_race.receive("r1", timeout=0.05)
        assert mailbox_msg is not None and mailbox_msg.payload == "Recovered late answer"
        persisted_answers = [
            m for m in store.list_messages("run_race") if m.intent == MessageIntent.ANSWER_PEER
        ]
        assert len(persisted_answers) == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_receive_zero_timeout_drains_queued_messages_immediately() -> None:
    from tests.fakes import FakeMessageBus

    store = RunStore(":memory:")
    try:
        for bus in (MessageBus("run_bus", store), FakeMessageBus()):
            bus.register("spec_1")
            bus.register("spec_2")
            assert await bus.receive("spec_2", timeout=0.0) is None
            assert await bus.send(_env(msg_id="m_zero", payload="instant")) is True
            got = await bus.receive("spec_2", timeout=0.0)
            assert got is not None and got.msg_id == "m_zero"
            assert await bus.receive("spec_2", timeout=0.0) is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audit_hardening_bus_refcount_wait_and_pair_count_precheck(tmp_path: Path) -> None:
    """Verify wait-for edge refcounts survive partial waiter exit and rejected sends do not burn pair quota."""
    store = RunStore(tmp_path / "bus_ref.db")
    try:
        scadg = SCADGEngine("run_bus_ref", store=store)
        bus = MessageBus("run_bus_ref", store, scadg=scadg, max_pair_exchanges=2)
        bus.register("spec_1")
        bus.register("spec_2")
        bus.register("spec_3")

        # 1. Valid send increments pair count; exited/unregistered send returns False without burning quota.
        assert await bus.send(_env(msg_id="m1", run_id="run_bus_ref", payload="first")) is True
        bus.mark_exited("spec_2")
        assert await bus.send(_env(msg_id="m2", run_id="run_bus_ref", payload="second")) is False
        assert bus._pair_counts[("spec_1", "spec_2")] == 1

        # 2. Wait-for edge refcount stays positive until all concurrent waiters release.
        bus._wait_for["spec_1"]["spec_3"] = 2
        assert bus.would_deadlock("spec_3", "spec_1")
        bus._wait_for["spec_1"]["spec_3"] -= 1
        assert bus.would_deadlock("spec_3", "spec_1")
        bus._wait_for["spec_1"].pop("spec_3", None)
        assert not bus.would_deadlock("spec_3", "spec_1")
    finally:
        store.close()
