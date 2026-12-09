"""Topic-free Lead Architect: prompt/workspace intake, decomposability gate, and 3-layer DAG planner."""

from __future__ import annotations

import asyncio
import fnmatch
import json
from typing import Any, Literal

from chain_of_command.agents.constitution import EPISTEMIC_CONSTITUTION, META_SKILLS
from chain_of_command.config import ProfileSettings
from chain_of_command.contracts import BudgetGovernorProtocol, LLMClientProtocol
from chain_of_command.graph.models import (
    ConstraintNode,
    ExecutionPlan,
    LLMResponse,
    ParsedOutput,
    PromptFactNode,
    TaskNode,
)
from chain_of_command.graph.projector import PromptProjector
from chain_of_command.llm.voting import first_to_ahead_by_k, is_red_flagged
from chain_of_command.numeric import sanitize_python_constraint_expr

_MAX_TASKS = 8
_VALID_META_SKILLS = tuple(META_SKILLS.keys())
_DEFAULT_META_SKILL = "quantitative_modeler"


def _normalize_meta_skill(raw: Any) -> str:
    candidate = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not candidate:
        return _DEFAULT_META_SKILL
    if candidate in META_SKILLS:
        return candidate
    for skill in _VALID_META_SKILLS:
        if skill in candidate or (len(candidate) >= 4 and candidate in skill):
            return skill
    return _DEFAULT_META_SKILL


def _normalize_glob(glob: str) -> str:
    g = glob.strip().replace("\\", "/")
    while g.startswith("./"):
        g = g[2:]
    return g.strip("/")


def _glob_variants(pattern: str) -> tuple[str, ...]:
    variants = [pattern]
    collapsed = pattern.replace("**/", "")
    if collapsed != pattern:
        variants.append(collapsed)
    return tuple(variants)


def _literal_dir_prefix(pattern: str) -> str:
    prefix_parts: list[str] = []
    for part in pattern.split("/"):
        if any(ch in part for ch in "*?["):
            break
        if part:
            prefix_parts.append(part)
    return "/".join(prefix_parts)


def _literal_suffix(pattern: str) -> str:
    tail = pattern.rsplit("/", 1)[-1]
    if "." in tail:
        ext = tail.rsplit(".", 1)[-1]
        if ext and not any(ch in ext for ch in "*?["):
            return f".{ext}"
    return ""


def _globs_overlap(glob_a: str, glob_b: str) -> bool:
    na, nb = _normalize_glob(glob_a), _normalize_glob(glob_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    for va in _glob_variants(na):
        for vb in _glob_variants(nb):
            if fnmatch.fnmatchcase(va, vb) or fnmatch.fnmatchcase(vb, va):
                return True
    for pat_rec, pat_other in ((na, nb), (nb, na)):
        if "**" not in pat_rec:
            continue
        pref = _literal_dir_prefix(pat_rec)
        if not pref or pat_other == pref or pat_other.startswith(f"{pref}/"):
            ext_rec, ext_other = _literal_suffix(pat_rec), _literal_suffix(pat_other)
            if not ext_rec or not ext_other or ext_rec == ext_other:
                return True
    return False


def _break_cycles(tasks: list[TaskNode]) -> list[TaskNode]:
    """Ensure DAG dependencies form an acyclic graph using Kahn's topological order."""
    valid_ids = {t.task_id for t in tasks}
    deps_by_id: dict[str, list[str]] = {
        t.task_id: [d for d in dict.fromkeys(t.depends_on) if d in valid_ids and d != t.task_id]
        for t in tasks
    }
    ordered: list[str] = []
    remaining = [t.task_id for t in tasks]
    while remaining:
        progressed = False
        next_remaining: list[str] = []
        done_set = set(ordered)
        for tid in remaining:
            if all(d in done_set for d in deps_by_id[tid]):
                ordered.append(tid)
                progressed = True
            else:
                next_remaining.append(tid)
        if not progressed:
            # Break cycle deterministically on the earliest remaining task.
            victim = next_remaining.pop(0)
            deps_by_id[victim] = []
            ordered.append(victim)
        remaining = next_remaining

    rank = {tid: idx for idx, tid in enumerate(ordered)}
    cleaned: list[TaskNode] = []
    seen_globs: list[tuple[str, str]] = []
    task_map = {t.task_id: t for t in tasks}
    for tid in ordered:
        task = task_map[tid]
        deps = [d for d in deps_by_id[tid] if rank[d] < rank[tid]]
        # Serialize overlapping file-ownership globs across parallel siblings.
        for glob in task.owner_globs:
            for prior_glob, prior in seen_globs:
                if (
                    prior != tid
                    and prior not in deps
                    and rank[prior] < rank[tid]
                    and _globs_overlap(glob, prior_glob)
                ):
                    deps.append(prior)
            seen_globs.append((glob, tid))
        cleaned.append(task.model_copy(update={"depends_on": deps}))
    return cleaned


def _coerce_plan(
    raw: dict[str, Any] | None,
    *,
    prompt: str,
    run_id: str,
    workspace_listing: list[str] | None,
) -> ExecutionPlan:
    data = raw if isinstance(raw, dict) else {}

    prompt_facts: list[PromptFactNode] = []
    raw_pfs = data.get("prompt_facts")
    if isinstance(raw_pfs, list):
        for idx, item in enumerate(raw_pfs[:16], start=1):
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote") or item.get("text") or "").strip()
            if not quote:
                continue
            start = prompt.find(quote)
            end = start + len(quote) if start >= 0 else 0
            prompt_facts.append(
                PromptFactNode(
                    id=str(item.get("id") or f"P{idx}").strip(),
                    quote=quote,
                    key=str(item.get("key") or "").strip(),
                    value=str(item.get("value") or "").strip(),
                    span_start=max(0, start),
                    span_end=end,
                    line_ref=str(item.get("line_ref") or "").strip(),
                )
            )
    if not prompt_facts:
        prompt_facts.append(
            PromptFactNode(
                id="P1",
                quote=prompt.strip()[:400],
                span_start=0,
                span_end=min(len(prompt.strip()), 400),
            )
        )

    raw_invariants = data.get("global_invariants")
    inv_list = raw_invariants if isinstance(raw_invariants, list) else []
    global_invariants = [str(inv).strip() for inv in inv_list if str(inv).strip()]

    constraints: list[ConstraintNode] = []
    raw_cons = data.get("constraints")
    if isinstance(raw_cons, list):
        for idx, item in enumerate(raw_cons[:12], start=1):
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description") or "").strip()
            expr = sanitize_python_constraint_expr(item.get("expression_py"))
            if not desc or expr is None:
                continue
            raw_bound = item.get("bound_keys")
            bound_list = raw_bound if isinstance(raw_bound, list) else []
            bound = [str(k).strip() for k in bound_list if str(k).strip()]
            constraints.append(
                ConstraintNode(
                    id=str(item.get("id") or f"K{idx}").strip(),
                    description=desc,
                    expression_py=expr,
                    bound_keys=bound,
                    owner_agent="lead",
                )
            )

    decomposable = bool(data.get("decomposable", False))
    rationale = str(
        data.get("decomposability_rationale")
        or data.get("rationale")
        or "Adaptive decomposability routing."
    ).strip()

    tasks: list[TaskNode] = []
    raw_tasks = data.get("tasks")
    if isinstance(raw_tasks, list):
        seen_tids: set[str] = set()
        limit = _MAX_TASKS if decomposable else 1
        for idx, item in enumerate(raw_tasks[:limit], start=1):
            if not isinstance(item, dict):
                continue
            tid = str(item.get("task_id") or f"T{idx}").strip() or f"T{idx}"
            if tid in seen_tids:
                tid = f"T{idx}_{len(seen_tids) + 1}"
            seen_tids.add(tid)

            obj = str(item.get("objective") or prompt).strip()
            title = str(item.get("title") or obj[:48] or f"Task {idx}").strip()
            depends = (
                [str(d).strip() for d in item.get("depends_on", []) if str(d).strip()]
                if decomposable and isinstance(item.get("depends_on"), list)
                else []
            )
            globs = (
                [str(g).strip() for g in item.get("owner_globs", []) if str(g).strip()]
                if isinstance(item.get("owner_globs"), list)
                else []
            )
            if workspace_listing is None:
                globs = []
            elif workspace_listing:
                known = set(workspace_listing)
                globs = [
                    g for g in globs if g in known or any(c in g for c in ("*", "?", "/", "."))
                ]
            tasks.append(
                TaskNode(
                    task_id=tid,
                    title=title,
                    objective=obj,
                    meta_skill=_normalize_meta_skill(item.get("meta_skill")),
                    depends_on=depends,
                    forbidden_overlap=(
                        [
                            str(f).strip()
                            for f in item.get("forbidden_overlap", [])
                            if str(f).strip()
                        ]
                        if isinstance(item.get("forbidden_overlap"), list)
                        else []
                    ),
                    verification_checklist=(
                        [
                            str(c).strip()
                            for c in item.get("verification_checklist", [])
                            if str(c).strip()
                        ]
                        if isinstance(item.get("verification_checklist"), list)
                        else []
                    ),
                    owner_globs=globs,
                    assigned_agent=f"spec_{idx}",
                )
            )

    if not tasks:
        tasks = [
            TaskNode(
                task_id="T1",
                title="Unified Verification & Analysis",
                objective=prompt.strip(),
                meta_skill="quantitative_modeler",
                assigned_agent="spec_1",
                verification_checklist=[
                    "Ground every empirical figure in @P#, @E#, or @A#.",
                    "Run arithmetic and constraint assertions in python_sandbox.",
                ],
            )
        ]
        decomposable = False

    ordered_tasks = _break_cycles(tasks)
    if len(ordered_tasks) <= 1:
        decomposable = False

    return ExecutionPlan(
        run_id=run_id,
        decomposable=decomposable,
        decomposability_rationale=rationale,
        global_invariants=global_invariants,
        tasks=ordered_tasks,
        constraints=constraints,
        prompt_facts=prompt_facts,
    )


def _plan_vote_signature(plan: ExecutionPlan) -> str:
    shape = {
        "decomposable": plan.decomposable,
        "tasks": [
            {"id": t.task_id, "deps": sorted(t.depends_on), "skill": t.meta_skill}
            for t in plan.tasks
        ],
    }
    return json.dumps(shape, sort_keys=True, separators=(",", ":"))


def _normalize_verification_mode(raw: Any) -> Literal["epistemic", "build"]:
    mode = str(raw or "").strip().lower()
    return "build" if mode == "build" else "epistemic"


class LeadArchitect:
    """Adaptive Lead planner implementing decomposability gating & 3-layer compilation."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        projector: PromptProjector,
        budget: BudgetGovernorProtocol,
        profile: ProfileSettings,
    ) -> None:
        self._llm = llm
        self._projector = projector
        self._budget = budget
        self._profile = profile
        self.last_verification_mode: Literal["epistemic", "build"] = "epistemic"

    def _build_plan_messages(
        self,
        prompt: str,
        workspace_listing: list[str] | None,
    ) -> list[dict[str, str]]:
        ws_section = (
            "WORKSPACE_FILES:\n" + "\n".join(f"- {p}" for p in workspace_listing[:120])
            if workspace_listing
            else "WORKSPACE_FILES: (none / workspace tools disabled)"
        )
        skill_list = ", ".join(sorted(META_SKILLS))
        user_content = (
            "You are the Lead Architect designing an execution plan.\n"
            "Rules:\n"
            "1. Extract atomic factual requirements from USER_PROMPT into `prompt_facts` (P1..Pn).\n"
            "2. Lock hard numerical/policy bounds into `global_invariants` and optional valid Python "
            "`constraints` expressions (for percentage figures like 99.95%, divide by 100.0 in `expression_py`, "
            "and only reference unambiguous metric names in `bound_keys`).\n"
            "3. Decomposability Gate: set `decomposable=false` with 1 unified task if reasoning is "
            "tightly sequential; set `decomposable=true` with 2..8 disjoint DAG `tasks` ONLY when "
            "independent facets or non-overlapping workspace files benefit from parallelism. "
            "Independent parallel workstreams MUST set `depends_on: []` (only add dependencies for real dataflow). "
            "Do NOT add a trailing prose-synthesis or summary task that merely combines earlier tasks "
            "(a dedicated Synthesizer handles final compilation); add dependent downstream tasks ONLY "
            "when they write a workspace file or perform dependent calculations. When USER_PROMPT asks "
            "to create, build, implement, or write software, UI, or code—and no workspace is attached—assign "
            "a unified deliverable task whose objective produces verified specifications AND complete runnable "
            "source code rather than merely a planning or design outline.\n"
            f"4. Each task chooses `meta_skill` from: {skill_list}. Keep `owner_globs` disjoint "
            "(use `owner_globs: []` for non-file tasks). Whenever a task modifies or creates workspace files, "
            "list the target filenames in `owner_globs` and require `stage_file_edit` in `verification_checklist`.\n"
            '5. Set `verification_mode` to `"epistemic"` (default: audits, compliance, math, research, multi-file analysis '
            'where every figure must cite @P#/@E#) OR `"build"` (greenfield coding, UI, games, or prototypes where design '
            "timings, sizes, colors, and dimensions are chosen by the engineer).\n"
            "6. Keep `rationale` <= 2 sentences, `prompt_facts` concise, and `verification_checklist` <= 3 short items.\n"
            "Return ONLY a valid JSON object matching:\n"
            '{"decomposable": bool, "verification_mode": "epistemic"|"build", "rationale": str, '
            '"prompt_facts": [{"id": "P1", "quote": str, "key": str, "value": str}], '
            '"global_invariants": [str], '
            '"constraints": [{"id": "K1", "description": str, "expression_py": str, "bound_keys": [str]}], '
            '"tasks": [{"task_id": "T1", "title": str, "objective": str, "meta_skill": str, '
            '"depends_on": [str], "forbidden_overlap": [str], "verification_checklist": [str], '
            '"owner_globs": [str]}]}\n\n'
            f"USER_PROMPT:\n{prompt.strip()}\n\n{ws_section}"
        )
        return [
            {"role": "system", "content": f"[STATIC PREFIX A]\n{EPISTEMIC_CONSTITUTION}"},
            {"role": "user", "content": user_content},
        ]

    async def _sample_plan(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[LLMResponse, ParsedOutput]:
        resp, parsed = await self._llm.complete_json_with_repair(
            messages,
            max_tokens=self._profile.max_output_tokens_reasoning,
            thinking_mode="off" if self._budget.is_degraded_mode() else "low",
        )
        self._budget.record_call(resp.input_tokens, resp.output_tokens)
        repair_calls = max(0, int(getattr(self._llm, "last_repair_calls", 0)))
        for _ in range(repair_calls):
            self._budget.record_call(0, 0)
        return resp, parsed

    async def plan_run(
        self,
        prompt: str,
        *,
        run_id: str,
        workspace_listing: list[str] | None = None,
    ) -> tuple[ExecutionPlan, str]:
        """Compile prompt & workspace into an `ExecutionPlan` plus byte-frozen `[STATIC PREFIX A + B]`."""
        messages = self._build_plan_messages(prompt, workspace_listing)
        chosen_payload: dict[str, Any] | None = None

        if self._budget.allow_voting():
            results = await asyncio.gather(
                self._sample_plan(messages),
                self._sample_plan(messages),
                self._sample_plan(messages),
                return_exceptions=True,
            )
            valid_plans: list[tuple[str, ExecutionPlan, dict[str, Any]]] = []
            sig_ballots: list[str] = []
            first_exc: BaseException | None = None
            for item in results:
                if isinstance(item, (asyncio.CancelledError, KeyboardInterrupt)):
                    raise item
                if isinstance(item, BaseException):
                    if first_exc is None:
                        first_exc = item
                    continue
                resp, parsed = item
                flagged, _ = is_red_flagged(
                    resp,
                    max_expected_tokens=self._profile.max_output_tokens_reasoning,
                    require_valid_payload=True,
                )
                if flagged or not isinstance(parsed.payload, dict):
                    continue
                candidate = _coerce_plan(
                    parsed.payload,
                    prompt=prompt,
                    run_id=run_id,
                    workspace_listing=workspace_listing,
                )
                sig = _plan_vote_signature(candidate)
                valid_plans.append((sig, candidate, parsed.payload))
                sig_ballots.append(sig)

            if (
                not valid_plans
                and all(isinstance(r, BaseException) for r in results)
                and first_exc is not None
            ):
                raise first_exc

            if valid_plans:
                winner_sig = first_to_ahead_by_k(sig_ballots, k=2)
                if winner_sig is not None:
                    chosen_payload = next(p for s, _, p in valid_plans if s == winner_sig)
                else:
                    # Pick richest non-red-flagged plan when ballots tie
                    chosen_payload = max(valid_plans, key=lambda x: len(x[1].tasks))[2]
        else:
            _resp, parsed = await self._sample_plan(messages)
            if isinstance(parsed.payload, dict):
                chosen_payload = parsed.payload

        self.last_verification_mode = _normalize_verification_mode(
            chosen_payload.get("verification_mode") if isinstance(chosen_payload, dict) else None
        )
        plan = _coerce_plan(
            chosen_payload,
            prompt=prompt,
            run_id=run_id,
            workspace_listing=workspace_listing,
        )
        static_prefix = self._projector.build_static_prefix(
            prompt,
            plan.prompt_facts,
            plan.global_invariants,
        )
        return plan, static_prefix


__all__ = ["LeadArchitect"]
