"""SCADG engine: OCC delta merge, unit/rate collision index, provenance priority, and ATMS."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chain_of_command.contracts import RunStoreProtocol
from chain_of_command.graph.models import (
    AssumptionNode,
    ClaimNode,
    CollisionRecord,
    CommitResult,
    ConstraintNode,
    DecisionNode,
    EdgeType,
    EpistemicTier,
    EvidenceNode,
    FigureNode,
    FigureOrigin,
    GraphDelta,
    GraphEdge,
    GraphSnapshot,
    NodeStatus,
    PromptFactNode,
    RejectionTicket,
    StagedPatch,
    TaskNode,
)

_ORIGIN_PRIORITY: dict[FigureOrigin, int] = {
    FigureOrigin.PROMPT: 6,
    FigureOrigin.STANDARD_CONSTANT: 5,
    FigureOrigin.FILE: 4,
    FigureOrigin.COMPUTED: 4,
    FigureOrigin.WEB: 3,
    FigureOrigin.ASSUMPTION: 1,
}

_TIER_PRIORITY: dict[EpistemicTier, int] = {
    EpistemicTier.PROMPT_FACT: 6,
    EpistemicTier.SOURCE_VERIFIED: 4,
    EpistemicTier.COMPUTED: 4,
    EpistemicTier.DERIVED: 4,
    EpistemicTier.PARAMETRIC_VERIFIED: 2,
    EpistemicTier.PARAMETRIC_PROPOSED: 1,
    EpistemicTier.EXPLICIT_ASSUMPTION: 1,
    EpistemicTier.KNOWLEDGE_GAP: 1,
}

_UNIT_TABLE: dict[str, tuple[str, float]] = {
    "usd": ("USD", 1.0),
    "$": ("USD", 1.0),
    "dollar": ("USD", 1.0),
    "dollars": ("USD", 1.0),
    "usd_k": ("USD", 1e3),
    "$k": ("USD", 1e3),
    "usd_m": ("USD", 1e6),
    "usd_mm": ("USD", 1e6),
    "$m": ("USD", 1e6),
    "$mm": ("USD", 1e6),
    "usd_b": ("USD", 1e9),
    "$b": ("USD", 1e9),
    "eur": ("EUR", 1.0),
    "€": ("EUR", 1.0),
    "eur_k": ("EUR", 1e3),
    "€k": ("EUR", 1e3),
    "eur_m": ("EUR", 1e6),
    "€m": ("EUR", 1e6),
    "eur_b": ("EUR", 1e9),
    "€b": ("EUR", 1e9),
    "gbp": ("GBP", 1.0),
    "£": ("GBP", 1.0),
    "gbp_k": ("GBP", 1e3),
    "£k": ("GBP", 1e3),
    "gbp_m": ("GBP", 1e6),
    "£m": ("GBP", 1e6),
    "gbp_b": ("GBP", 1e9),
    "£b": ("GBP", 1e9),
    "k": ("scalar", 1e3),
    "thousand": ("scalar", 1e3),
    "mm": ("scalar", 1e6),
    "million": ("scalar", 1e6),
    "b": ("scalar", 1e9),
    "bn": ("scalar", 1e9),
    "billion": ("scalar", 1e9),
    "%": ("ratio", 1e-2),
    "percent": ("ratio", 1e-2),
    "pct": ("ratio", 1e-2),
    "bps": ("ratio", 1e-4),
    "bp": ("ratio", 1e-4),
    "basis_points": ("ratio", 1e-4),
    "ratio": ("ratio", 1.0),
    "fraction": ("ratio", 1.0),
    "ns": ("s", 1e-9),
    "us": ("s", 1e-6),
    "µs": ("s", 1e-6),
    "ms": ("s", 1e-3),
    "s": ("s", 1.0),
    "sec": ("s", 1.0),
    "secs": ("s", 1.0),
    "second": ("s", 1.0),
    "seconds": ("s", 1.0),
    "min": ("s", 60.0),
    "mins": ("s", 60.0),
    "minute": ("s", 60.0),
    "minutes": ("s", 60.0),
    "h": ("s", 3600.0),
    "hr": ("s", 3600.0),
    "hrs": ("s", 3600.0),
    "hour": ("s", 3600.0),
    "hours": ("s", 3600.0),
    "d": ("s", 86400.0),
    "day": ("s", 86400.0),
    "days": ("s", 86400.0),
    "byte": ("bytes", 1.0),
    "bytes": ("bytes", 1.0),
    "kb": ("bytes", 1e3),
    "kib": ("bytes", 1024.0),
    "mb": ("bytes", 1e6),
    "mib": ("bytes", 1048576.0),
    "gb": ("bytes", 1e9),
    "gib": ("bytes", 1073741824.0),
    "tb": ("bytes", 1e12),
    "mg": ("kg", 1e-6),
    "g": ("kg", 1e-3),
    "kg": ("kg", 1.0),
    "tonne": ("kg", 1e3),
    "tonnes": ("kg", 1e3),
    "cm": ("m", 1e-2),
    "m": ("m", 1.0),
    "meter": ("m", 1.0),
    "meters": ("m", 1.0),
    "km": ("m", 1e3),
}

_MONTHLY_SCOPE = frozenset({"monthly", "per_month", "month", "mo"})
_ANNUAL_SCOPE = frozenset({"annual", "annually", "yearly", "per_year", "year", "yr"})
_DECIMAL_RE = re.compile(r"\.(\d+)")
_RATE_SUFFIX_RE = re.compile(r"(/|\s+per\s+)(mo|month|yr|year)$", re.IGNORECASE)


def iter_snapshot_nodes(container: GraphSnapshot | GraphDelta) -> list[Any]:
    """Return all nodes across the 7 SCADG collections of a snapshot or delta."""
    nodes: list[Any] = []
    for coll in (
        container.prompt_facts,
        container.evidence,
        container.figures,
        container.assumptions,
        container.claims,
        container.decisions,
        container.constraints,
    ):
        nodes.extend(coll)
    return nodes


def _is_benign_promotion(old_item: Any, new_item: Any) -> bool:
    """Return True when an update only promotes verification status/tier without altering content."""
    if type(old_item) is not type(new_item):
        return False
    old_status = getattr(old_item, "status", None)
    new_status = getattr(new_item, "status", None)
    if new_status == NodeStatus.VERIFIED:
        allowed_from = {NodeStatus.PROPOSED, NodeStatus.DISPUTED, NodeStatus.VERIFIED}
    elif new_status == NodeStatus.BACKED_OFF:
        allowed_from = {NodeStatus.PROPOSED, NodeStatus.DISPUTED}
    else:
        return False
    if old_status not in allowed_from:
        return False
    if isinstance(old_item, ClaimNode) and isinstance(new_item, ClaimNode):
        if old_item.epistemic_tier != new_item.epistemic_tier:
            if not (
                old_item.epistemic_tier == EpistemicTier.PARAMETRIC_PROPOSED
                and new_item.epistemic_tier == EpistemicTier.PARAMETRIC_VERIFIED
            ):
                return False
        return old_item.model_dump(exclude={"status", "epistemic_tier"}) == new_item.model_dump(
            exclude={"status", "epistemic_tier"}
        )
    return old_item.model_dump(exclude={"status"}) == new_item.model_dump(exclude={"status"})


def _slug(text: str) -> str:
    return "_".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _normalize_unit(unit: str, raw_text: str) -> tuple[str, float, float]:
    raw_u = unit.strip()
    rate_mult = 1.0
    rate_match = _RATE_SUFFIX_RE.search(raw_u)
    if rate_match:
        if rate_match.group(2).lower() in {"mo", "month"}:
            rate_mult = 12.0
        raw_u = raw_u[: rate_match.start()].strip()

    if raw_u == "M":
        if "$" in raw_text:
            return "USD", 1e6, rate_mult
        if "€" in raw_text:
            return "EUR", 1e6, rate_mult
        if "£" in raw_text:
            return "GBP", 1e6, rate_mult
        return "scalar", 1e6, rate_mult
    if raw_u == "B":
        if "$" in raw_text:
            return "USD", 1e9, rate_mult
        if "€" in raw_text:
            return "EUR", 1e9, rate_mult
        if "£" in raw_text:
            return "GBP", 1e9, rate_mult
        return "scalar", 1e9, rate_mult
    if raw_u == "m":
        if "$" in raw_text:
            return "USD", 1e6, rate_mult
        if "€" in raw_text:
            return "EUR", 1e6, rate_mult
        if "£" in raw_text:
            return "GBP", 1e6, rate_mult
    if raw_u == "mm":
        # Treat 'mm' with '$' raw_text as million USD, otherwise millimeters.
        return ("USD", 1e6, rate_mult) if "$" in raw_text else ("m", 1e-3, rate_mult)

    # Match currency-symbol scale forms ($k/$m/$b, €m, £m) before _slug strips symbols.
    compact_lower = raw_u.replace(" ", "").lower()
    if compact_lower in _UNIT_TABLE:
        base_unit, scale = _UNIT_TABLE[compact_lower]
        return base_unit, scale, rate_mult

    lowered = _slug(raw_u) if raw_u not in {"$", "€", "£", "%"} else raw_u
    if lowered in _UNIT_TABLE:
        base_unit, scale = _UNIT_TABLE[lowered]
        return base_unit, scale, rate_mult

    if not lowered and "$" in raw_text:
        return "USD", 1.0, rate_mult
    return lowered, 1.0, rate_mult


def normalize_figure(fig: FigureNode) -> tuple[tuple[str, str, str], str, str, float, float]:
    """Normalize `(entity, metric, time_scope)`, unit scale, annual rate, and half-ULP tolerance."""
    canon_entity = _slug(fig.entity)
    canon_metric = _slug(fig.metric)
    canon_scope = _slug(fig.time_scope)
    canon_denom = _slug(fig.denominator) or "total"

    base_unit, scale, rate_mult = _normalize_unit(fig.unit, fig.raw_text)
    if canon_scope in _MONTHLY_SCOPE:
        rate_mult = 12.0
        canon_scope = "annual"
    elif canon_scope in _ANNUAL_SCOPE or (
        canon_scope == "unspecified" and _RATE_SUFFIX_RE.search(fig.unit.strip())
    ):
        canon_scope = "annual"

    if canon_metric.startswith("monthly_"):
        if rate_mult == 1.0:
            rate_mult = 12.0
        canon_metric = canon_metric[len("monthly_") :]
        canon_scope = "annual"
    elif canon_metric.startswith("annual_"):
        canon_metric = canon_metric[len("annual_") :]
        canon_scope = "annual"

    dec_match = _DECIMAL_RE.search(fig.raw_text)
    dec_places = len(dec_match.group(1)) if dec_match else 0
    if dec_places > 0:
        half_ulp = 0.5 * (10.0 ** (-dec_places)) * scale * rate_mult
    elif base_unit == "ratio" and "%" in fig.raw_text:
        half_ulp = 0.5 * scale * rate_mult
    else:
        half_ulp = 0.0
    norm_val = fig.value * scale * rate_mult
    return (canon_entity, canon_metric, canon_scope), base_unit, canon_denom, norm_val, half_ulp


def _units_compatible(unit_a: str, unit_b: str) -> bool:
    if unit_a == unit_b:
        return True
    if not unit_a or not unit_b:
        return True
    if "scalar" in {unit_a, unit_b} and not ({unit_a, unit_b} & {"s", "bytes", "kg", "m", "ratio"}):
        return True
    return False


class SCADGEngine:
    """In-memory SCADG coordinator with OCC delta merging, collision index, and ATMS."""

    def __init__(
        self,
        run_id: str,
        store: RunStoreProtocol | None = None,
        snapshot: GraphSnapshot | None = None,
    ) -> None:
        self.run_id = run_id
        self._store = store
        self._lock = asyncio.Lock()
        self._snapshot = (
            snapshot.model_copy(deep=True) if snapshot is not None else GraphSnapshot(run_id=run_id)
        )
        self._node_versions: dict[str, int] = {
            nid: self._snapshot.version for nid in self._snapshot.all_node_ids()
        }
        self._nodes_by_id: dict[str, Any] = {}
        self._figures_by_key: dict[tuple[str, str, str], list[FigureNode]] = defaultdict(list)
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        self._nodes_by_id.clear()
        self._figures_by_key.clear()
        for item in iter_snapshot_nodes(self._snapshot):
            self._nodes_by_id[item.id] = item
        for fig in self._snapshot.figures:
            key, *_ = normalize_figure(fig)
            self._figures_by_key[key].append(fig)

    def get_snapshot(self) -> GraphSnapshot:
        """Return a deep copy of the current `GraphSnapshot`."""
        return self._snapshot.model_copy(deep=True)

    async def _persist_snapshot(self) -> None:
        if self._store is not None:
            snap_copy = self._snapshot.model_copy(deep=True)
            await asyncio.to_thread(self._store.save_graph_snapshot, snap_copy)

    async def sync_tasks(self, tasks: list[TaskNode]) -> None:
        """Update DAG task statuses in the active snapshot and persist."""
        async with self._lock:
            self._snapshot.tasks = [t.model_copy(deep=True) for t in tasks]
            await self._persist_snapshot()

    async def record_rejections(self, tickets: list[RejectionTicket]) -> None:
        """Append unique rejection tickets to snapshot audit history and persist."""
        if not tickets:
            return
        async with self._lock:
            seen = {t.ticket_id for t in self._snapshot.rejections}
            added = False
            for t in tickets:
                if t.ticket_id not in seen:
                    self._snapshot.rejections.append(t.model_copy(deep=True))
                    seen.add(t.ticket_id)
                    added = True
            if added:
                await self._persist_snapshot()

    async def sync_patches(self, patches: list[StagedPatch]) -> None:
        """Synchronize staged/applied workspace patches into snapshot and persist."""
        async with self._lock:
            self._snapshot.patches = [p.model_copy(deep=True) for p in patches]
            await self._persist_snapshot()

    async def set_node_statuses(
        self,
        updates: dict[str, NodeStatus],
        *,
        parametric_verified_ids: set[str] | None = None,
    ) -> list[str]:
        """Update statuses (and optional EVSE tier promotions) cleanly with ATMS semantics."""
        if not updates and not parametric_verified_ids:
            return []
        async with self._lock:
            pv_ids = parametric_verified_ids or set()
            next_version = self._snapshot.version + 1
            mutated_roots: list[str] = []
            changed_any = False

            for node in iter_snapshot_nodes(self._snapshot):
                nid = getattr(node, "id", None)
                if not isinstance(nid, str):
                    continue
                old_snap = node.model_copy(deep=True) if hasattr(node, "model_copy") else None
                target_status = updates.get(nid)
                if (
                    target_status is not None
                    and hasattr(node, "status")
                    and node.status != target_status
                    and not (
                        target_status == NodeStatus.VERIFIED
                        and node.status in {NodeStatus.REJECTED, NodeStatus.SUPERSEDED}
                    )
                ):
                    node.status = target_status
                    changed_any = True
                if (
                    nid in pv_ids
                    and isinstance(node, ClaimNode)
                    and node.epistemic_tier == EpistemicTier.PARAMETRIC_PROPOSED
                    and node.status not in {NodeStatus.REJECTED, NodeStatus.SUPERSEDED}
                ):
                    node.epistemic_tier = EpistemicTier.PARAMETRIC_VERIFIED
                    changed_any = True
                if old_snap is not None and old_snap != node:
                    if not _is_benign_promotion(old_snap, node):
                        mutated_roots.append(nid)
                        self._node_versions[nid] = next_version

            stale_ids: list[str] = []
            if changed_any:
                self._snapshot.version = next_version
                if mutated_roots:
                    stale_ids = self._invalidate_bfs(
                        mutated_roots,
                        reason="Upstream node rejected or downgraded",
                        bump_version=False,
                    )
                await self._persist_snapshot()
            return stale_ids

    async def commit_delta(
        self,
        delta: GraphDelta,
        expected_version: int | None = None,
    ) -> CommitResult:
        """Commit a flat `GraphDelta` using disjoint OCC auto-merge and figure collision checks."""
        async with self._lock:
            curr_version = self._snapshot.version
            incoming_ids = self._collect_delta_ids(delta)

            if expected_version is not None and expected_version < curr_version:
                for nid in incoming_ids:
                    existing_node = self._find_node(nid)
                    if existing_node is None or isinstance(
                        existing_node, PromptFactNode | EvidenceNode
                    ):
                        continue
                    node_ver = self._node_versions.get(nid, 0)
                    if node_ver > expected_version:
                        return CommitResult(
                            accepted=False,
                            new_version=curr_version,
                            conflict_reason=(
                                f"Target node {nid} mutated (v{node_ver}) "
                                f"since expected_version={expected_version}"
                            ),
                        )
                for dep_id in self._collect_external_dependencies(delta, incoming_ids):
                    node = self._find_node(dep_id)
                    if isinstance(node, EvidenceNode):
                        # EvidenceNodes are append-only (`allow_update=False`, status=None); citing newly
                        # executed tool evidence created during this specialist turn is monotonic, not a conflict.
                        continue
                    dep_ver = self._node_versions.get(dep_id, 0)
                    status = getattr(node, "status", None) if node is not None else None
                    if dep_ver > expected_version or status in {
                        NodeStatus.STALE,
                        NodeStatus.REJECTED,
                        NodeStatus.SUPERSEDED,
                    }:
                        return CommitResult(
                            accepted=False,
                            new_version=curr_version,
                            conflict_reason=(
                                f"Dependency {dep_id} mutated (v{dep_ver}, status={status}) "
                                f"since expected_version={expected_version}"
                            ),
                        )

            new_version = curr_version + 1
            self._snapshot.version = new_version
            committed: list[str] = []
            mutated_roots: list[str] = []

            self._merge_nodes(
                self._snapshot.prompt_facts,
                delta.prompt_facts,
                new_version,
                committed,
                allow_update=False,
            )
            self._merge_nodes(
                self._snapshot.evidence, delta.evidence, new_version, committed, allow_update=False
            )
            changed_figs = self._merge_nodes(
                self._snapshot.figures, delta.figures, new_version, committed, is_figure=True
            )
            changed_assumptions = self._merge_nodes(
                self._snapshot.assumptions, delta.assumptions, new_version, committed
            )
            changed_claims = self._merge_nodes(
                self._snapshot.claims, delta.claims, new_version, committed
            )
            changed_decisions = self._merge_nodes(
                self._snapshot.decisions, delta.decisions, new_version, committed
            )
            changed_constraints = self._merge_nodes(
                self._snapshot.constraints, delta.constraints, new_version, committed
            )
            existing_edges = {(e.source_id, e.target_id, e.edge_type) for e in self._snapshot.edges}
            for edge in delta.edges:
                edge_key = (edge.source_id, edge.target_id, edge.edge_type)
                if edge_key not in existing_edges:
                    self._snapshot.edges.append(edge)
                    existing_edges.add(edge_key)
                if edge.edge_type == EdgeType.SUPERSEDES:
                    superseded = self._find_node(edge.target_id)
                    if isinstance(
                        superseded,
                        FigureNode | AssumptionNode | ClaimNode | DecisionNode | ConstraintNode,
                    ):
                        superseded.status = NodeStatus.SUPERSEDED
                        self._node_versions[edge.target_id] = new_version
                        mutated_roots.append(edge.target_id)
            mutated_roots.extend(
                changed_figs
                + changed_assumptions
                + changed_claims
                + changed_decisions
                + changed_constraints
            )

            collisions: list[CollisionRecord] = []
            seen_collision_pairs: set[tuple[str, str]] = set()
            for fig in delta.figures:
                fig_obj = self._find_figure(fig.id)
                if fig_obj is None or fig_obj.status in {
                    NodeStatus.REJECTED,
                    NodeStatus.SUPERSEDED,
                    NodeStatus.STALE,
                }:
                    continue
                key, *_ = normalize_figure(fig_obj)
                for existing in self._figures_by_key.get(key, ()):
                    if existing.id == fig_obj.id or existing.status in {
                        NodeStatus.REJECTED,
                        NodeStatus.SUPERSEDED,
                        NodeStatus.STALE,
                    }:
                        continue
                    pair_key = (min(existing.id, fig_obj.id), max(existing.id, fig_obj.id))
                    if pair_key in seen_collision_pairs:
                        continue
                    record = self._check_figure_pair(existing, fig_obj, new_version, mutated_roots)
                    if record is not None:
                        seen_collision_pairs.add(pair_key)
                        collisions.append(record)
                        if fig_obj.status == NodeStatus.REJECTED:
                            break

            stale_ids = self._invalidate_bfs(
                mutated_roots,
                reason="Upstream dependency rejected or superseded",
                bump_version=False,
            )
            await self._persist_snapshot()

            return CommitResult(
                accepted=True,
                new_version=self._snapshot.version,
                committed_node_ids=committed,
                collisions=collisions,
                stale_node_ids=stale_ids,
            )

    async def invalidate_dependents(
        self,
        node_ids: list[str],
        reason: str,
    ) -> list[str]:
        """Transitively mark all downstream dependents of `node_ids` as `STALE`."""
        async with self._lock:
            stale = self._invalidate_bfs(node_ids, reason=reason, bump_version=True)
            if stale:
                if self._store is not None:
                    await asyncio.to_thread(
                        self._store.append_event,
                        self.run_id,
                        "atms_invalidation",
                        {"roots": node_ids, "stale_ids": stale, "reason": reason},
                    )
                await self._persist_snapshot()
            return stale

    async def resolve_provenance_collision(
        self,
        node_a: str,
        node_b: str,
    ) -> str | None:
        """Compare provenance priority of two nodes; persist status and cascade ATMS if rejected."""
        async with self._lock:
            if self._find_node(node_a) is None or self._find_node(node_b) is None:
                return None
            next_version = self._snapshot.version + 1
            winner = self._resolve_pair(node_a, node_b, next_version)
            self._snapshot.version = next_version
            if winner is not None:
                loser = node_b if winner == node_a else node_a
                self._invalidate_bfs(
                    [loser],
                    reason=f"Lost provenance collision against {winner}",
                    bump_version=False,
                )
            await self._persist_snapshot()
            return winner

    async def lookup_entity_summary(
        self,
        target_agent: str,
        ref_ids: list[str] | None = None,
    ) -> str | None:
        """Return compact SCADG summary for `ref_ids` or `target_agent` (0ms bus fast-path)."""
        async with self._lock:
            inactive = {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE}
            wanted_ids = set(ref_ids or ())
            lines: list[str] = []

            collections: tuple[tuple[list[Any], Any], ...] = (
                (
                    self._snapshot.figures,
                    lambda f: f"@{f.id} {f.entity}.{f.metric}={f.raw_text} [{f.status}]",
                ),
                (self._snapshot.claims, lambda c: f"@{c.id} {c.text} [{c.status}]"),
                (
                    self._snapshot.assumptions,
                    lambda a: f"@{a.id} {a.parameter_name}={a.assumed_value_or_range} [{a.status}]",
                ),
                (self._snapshot.decisions, lambda d: f"@{d.id} {d.action} [{d.status}]"),
            )
            for coll, fmt in collections:
                for node in coll:
                    if node.status in inactive:
                        continue
                    if wanted_ids and node.id not in wanted_ids:
                        continue
                    if not wanted_ids and node.owner_agent != target_agent:
                        continue
                    lines.append(fmt(node))

            return "\n".join(lines) if lines else None

    def _collect_delta_ids(self, delta: GraphDelta) -> set[str]:
        return {item.id for item in iter_snapshot_nodes(delta)}

    def _collect_external_dependencies(self, delta: GraphDelta, incoming_ids: set[str]) -> set[str]:
        deps: set[str] = set()
        for fig in delta.figures:
            deps.update(fig.source_ids)
        for claim in delta.claims:
            deps.update(claim.supported_by)
        for dec in delta.decisions:
            deps.update(dec.rationale_ids)
            deps.update(dec.depends_on)
            deps.update(dec.conditional_on)
        for edge in delta.edges:
            if edge.edge_type == EdgeType.DEPENDS_ON:
                deps.add(edge.target_id)
            elif edge.edge_type == EdgeType.CONDITIONAL_ON:
                deps.add(edge.target_id)
                if edge.source_id not in incoming_ids:
                    deps.add(edge.source_id)
            elif edge.edge_type == EdgeType.SUPPORTS:
                deps.add(edge.source_id)
        return deps - incoming_ids

    def _merge_nodes(
        self,
        target_list: list[Any],
        incoming: list[Any],
        new_version: int,
        committed: list[str],
        *,
        allow_update: bool = True,
        is_figure: bool = False,
    ) -> list[str]:
        idx_by_id = {item.id: i for i, item in enumerate(target_list)}
        updated_ids: list[str] = []
        for item in incoming:
            if item.id in idx_by_id:
                if not allow_update:
                    continue
                pos = idx_by_id[item.id]
                old_item = target_list[pos]
                if old_item != item:
                    benign = _is_benign_promotion(old_item, item)
                    target_list[pos] = item
                    self._nodes_by_id[item.id] = item
                    if is_figure:
                        old_key, *_ = normalize_figure(old_item)
                        new_key, *_ = normalize_figure(item)
                        if old_key == new_key:
                            self._figures_by_key[old_key] = [
                                item if f.id == item.id else f
                                for f in self._figures_by_key[old_key]
                            ]
                        else:
                            self._figures_by_key[old_key] = [
                                f for f in self._figures_by_key[old_key] if f.id != item.id
                            ]
                            self._figures_by_key[new_key].append(item)
                    if not benign:
                        updated_ids.append(item.id)
                        self._node_versions[item.id] = new_version
                committed.append(item.id)
            else:
                target_list.append(item)
                idx_by_id[item.id] = len(target_list) - 1
                self._nodes_by_id[item.id] = item
                if is_figure:
                    key, *_ = normalize_figure(item)
                    self._figures_by_key[key].append(item)
                self._node_versions[item.id] = new_version
                committed.append(item.id)
        return updated_ids

    def _find_figure(self, node_id: str) -> FigureNode | None:
        node = self._nodes_by_id.get(node_id)
        return node if isinstance(node, FigureNode) else None

    def _find_node(
        self, node_id: str
    ) -> (
        PromptFactNode
        | EvidenceNode
        | FigureNode
        | AssumptionNode
        | ClaimNode
        | DecisionNode
        | ConstraintNode
        | None
    ):
        return self._nodes_by_id.get(node_id)

    def _node_priority(self, node_id: str) -> int:
        node = self._find_node(node_id)
        if isinstance(node, PromptFactNode):
            return 6
        if isinstance(node, EvidenceNode):
            return 4
        if isinstance(node, FigureNode):
            return _ORIGIN_PRIORITY[node.origin]
        if isinstance(node, ClaimNode):
            return _TIER_PRIORITY[node.epistemic_tier]
        if isinstance(node, AssumptionNode):
            return 1
        return 2

    def _resolve_pair(self, node_a: str, node_b: str, version: int) -> str | None:
        rank_a = self._node_priority(node_a)
        rank_b = self._node_priority(node_b)
        obj_a = self._find_node(node_a)
        obj_b = self._find_node(node_b)
        status_nodes = (
            FigureNode,
            AssumptionNode,
            ClaimNode,
            DecisionNode,
            ConstraintNode,
        )

        if rank_a > rank_b:
            if isinstance(obj_b, status_nodes):
                obj_b.status = NodeStatus.REJECTED
                self._node_versions[node_b] = version
            return node_a
        if rank_b > rank_a:
            if isinstance(obj_a, status_nodes):
                obj_a.status = NodeStatus.REJECTED
                self._node_versions[node_a] = version
            return node_b

        for nid, obj in ((node_a, obj_a), (node_b, obj_b)):
            if isinstance(obj, status_nodes):
                obj.status = NodeStatus.DISPUTED
                self._node_versions[nid] = version
        return None

    def _check_figure_pair(
        self,
        existing: FigureNode,
        incoming: FigureNode,
        version: int,
        mutated_roots: list[str],
    ) -> CollisionRecord | None:
        key_a, unit_a, denom_a, val_a, ulp_a = normalize_figure(existing)
        key_b, unit_b, denom_b, val_b, ulp_b = normalize_figure(incoming)
        if key_a != key_b:
            return None

        tol = max(0.005 * max(abs(val_a), abs(val_b), 1e-12), ulp_a, ulp_b)
        if denom_a == denom_b and _units_compatible(unit_a, unit_b) and abs(val_a - val_b) <= tol:
            return None

        reason = (
            f"Normalized mismatch on {key_a}: "
            f"{existing.id}={existing.raw_text} ({val_a:g} {unit_a}/{denom_a}) vs "
            f"{incoming.id}={incoming.raw_text} ({val_b:g} {unit_b}/{denom_b})"
        )
        edge_exists = any(
            e.edge_type == EdgeType.CONTRADICTS
            and {e.source_id, e.target_id} == {existing.id, incoming.id}
            for e in self._snapshot.edges
        )
        if not edge_exists:
            self._snapshot.edges.append(
                GraphEdge(
                    source_id=existing.id,
                    target_id=incoming.id,
                    edge_type=EdgeType.CONTRADICTS,
                    reason=reason,
                )
            )

        winner = self._resolve_pair(existing.id, incoming.id, version)
        loser: str | None = None
        if winner == existing.id:
            loser = incoming.id
            mutated_roots.append(incoming.id)
        elif winner == incoming.id:
            loser = existing.id
            mutated_roots.append(existing.id)
        else:
            mutated_roots.extend((existing.id, incoming.id))

        return CollisionRecord(
            node_a=existing.id,
            node_b=incoming.id,
            entity=existing.entity,
            metric=existing.metric,
            time_scope=existing.time_scope,
            winning_node_id=winner,
            losing_node_id=loser,
            equal_tier=winner is None,
            reason=reason,
        )

    def _build_dependents_map(self) -> dict[str, list[str]]:
        deps: dict[str, list[str]] = defaultdict(list)

        def _link(upstream: str, downstream: str) -> None:
            if downstream not in deps[upstream]:
                deps[upstream].append(downstream)

        for edge in self._snapshot.edges:
            if edge.edge_type == EdgeType.CONDITIONAL_ON:
                src_node = self._find_node(edge.source_id)
                dst_node = self._find_node(edge.target_id)
                if isinstance(src_node, AssumptionNode) and not isinstance(
                    dst_node, AssumptionNode
                ):
                    _link(edge.source_id, edge.target_id)
                else:
                    _link(edge.target_id, edge.source_id)
            elif edge.edge_type == EdgeType.DEPENDS_ON:
                _link(edge.target_id, edge.source_id)
            elif edge.edge_type == EdgeType.SUPPORTS:
                _link(edge.source_id, edge.target_id)

        for fig in self._snapshot.figures:
            for src in fig.source_ids:
                _link(src, fig.id)
        for claim in self._snapshot.claims:
            for sup in claim.supported_by:
                _link(sup, claim.id)
        for dec in self._snapshot.decisions:
            for upstream in (*dec.rationale_ids, *dec.depends_on, *dec.conditional_on):
                _link(upstream, dec.id)
        return deps

    def _invalidate_bfs(
        self,
        root_ids: list[str],
        *,
        reason: str,
        bump_version: bool,
    ) -> list[str]:
        if not root_ids:
            return []
        dependents = self._build_dependents_map()
        visited: set[str] = set(root_ids)
        queue: deque[str] = deque(root_ids)
        stale_ids: list[str] = []
        next_version = self._snapshot.version + (1 if bump_version else 0)

        while queue:
            curr = queue.popleft()
            for child_id in dependents.get(curr, ()):
                if child_id in visited:
                    continue
                visited.add(child_id)
                child = self._find_node(child_id)
                if not isinstance(
                    child,
                    FigureNode | AssumptionNode | ClaimNode | DecisionNode | ConstraintNode,
                ):
                    continue
                if child.status in {NodeStatus.REJECTED, NodeStatus.SUPERSEDED, NodeStatus.STALE}:
                    continue
                child.status = NodeStatus.STALE
                self._node_versions[child_id] = next_version
                stale_ids.append(child_id)
                queue.append(child_id)

        if bump_version and stale_ids:
            self._snapshot.version = next_version
        return stale_ids
