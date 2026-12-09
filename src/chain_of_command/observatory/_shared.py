"""Agents-free shared store, blind-output scrubbing, and symmetric quantity helpers.

Owned by Lane 3 (Tejas). Lives inside `chain_of_command.observatory` with zero
imports from `agents`, `scheduler`, `tools`, or `llm` so `import-linter` keeps
the Observatory read-only isolation contract intact while sharing identical logic
with `eval/metrics.py`, `eval/runner.py`, and `mcp_server/server.py`.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
from typing import Any

from chain_of_command.contracts import RunStoreProtocol
from chain_of_command.graph.models import (
    EvidenceSourceType,
    GraphSnapshot,
    PatchBackup,
    RunStatus,
    StagedPatch,
)
from chain_of_command.numeric import (
    _FENCED_CODE_BLOCK_RE,
    NumericMatcher,
)
from chain_of_command.numeric import (
    CURRENCY_CODES as _CURRENCY_CODES,
)
from chain_of_command.numeric import (
    ExtractedQuantity as LightweightQuantity,
)
from chain_of_command.numeric import (
    is_universal_unit_constant as _is_universal_unit_constant,
)
from chain_of_command.numeric import (
    normalize_value_and_unit as _normalize_value_and_unit,
)

AGENT_LEAK_SCRUB_RE = re.compile(
    r"\b(?:(?:spec|specialist|worker|agent)[_\-\s]+(?:[A-F]\b|\d+\b)|"
    r"(?:spec|specialist|worker|agent|workstream)[_\-\s]?\d+\b)|\[REDACTED_OWNER\]",
    re.IGNORECASE,
)
_SCADG_REF_SCRUB_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\[\s*)?@[PEFACDKT](?:_[A-Za-z0-9_]+|[0-9][A-Za-z0-9_\-]*)(?:\s*\])?",
)
_SCADG_BARE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\[\s*)?(?:E_(?:sbx|file|web|fetch)_[A-Za-z0-9_]+|"
    r"[FCADK]_(?:T\d+_[A-Za-z0-9_]+|backoff_[A-Za-z0-9_]+|[a-z][a-z0-9_]{2,})|"
    r"[CADK]_\d+|F_(?:\d{2,})|T\d+_gap|T_\d+)(?:\s*\])?(?![A-Za-z0-9_])",
)
_INTERNAL_STAGE_TAG_RE = re.compile(
    r"(?:#\s*)?\[(?:COMPUTED|PROMPT_FACT|EVIDENCE|DERIVED|SCADG|"
    r"SOURCE_VERIFIED|PARAMETRIC_VERIFIED|PARAMETRIC_PROPOSED|"
    r"CONDITIONAL_BRANCH|CONDITIONAL_ON(?:\s+[^\]]*|\s*)?)\]",
    re.IGNORECASE,
)

ASSUMPTION_MARKER_RE = re.compile(
    r"(?:\[(?:EXPLICIT_)?ASSUMPTION\]|\[CONDITIONAL(?:_BRANCH)?\]|"
    r"\b(?:explicit\s+assumption|assumed|assuming|assumption\s*:|"
    r"sensitivity\s+threshold|decision\s+flips?\s+(?:at|above|below|if)|"
    r"conditional\s+on)\b)",
    re.IGNORECASE,
)

GAP_MARKER_RE = re.compile(
    r"(?:\[KNOWLEDGE_GAP\]|"
    r"\b(?:knowledge\s+gaps?|missing\s+(?:fact|data|information)|"
    r"cannot\s+(?:be\s+)?verif(?:y|ied)|insufficient\s+(?:data|evidence|information)|"
    r"requires\s+(?:primary[- ]source\s+)?verification|"
    r"not\s+(?:provided|specified)\s+in\s+(?:the\s+)?(?:prompt|files|evidence)|"
    r"unverifiable|open\s+questions?)\b)",
    re.IGNORECASE,
)


_INTERNAL_LEAK_EXTRA_RE = re.compile(
    r"\bGLOBAL_INVARIANTS?\b|@?A_backoff_[A-Za-z0-9_]+\b|\bE_(?:sbx|file|web|fetch|prompt)_[A-Za-z0-9_]+\b|"
    r"\bpeer[- ]specialist(?:\s+tools?)?\b(?:\s*\([^)]*\))?|\b(?:share_evidence|query_peer|SCADG|ATMS)\b",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$")
_EMPTY_COL_HEADER_RE = re.compile(
    r"\b(?:source|sources|ref|refs|reference|references|citation|citations|"
    r"evidence|scadg|node|nodes|id|ids|provenance)\b",
    re.IGNORECASE,
)


def _split_md_row(line: str) -> list[str]:
    trimmed = line.strip()
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|"):
        trimmed = trimmed[:-1]
    return [cell.strip() for cell in trimmed.split("|")]


def _drop_empty_markdown_table_columns(text: str) -> str:
    """Remove Markdown table columns left completely empty after citation scrubbing."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if i + 1 < n and "|" in lines[i] and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            header = _split_md_row(lines[i])
            sep = _split_md_row(lines[i + 1])
            ncol = len(header)
            if ncol >= 2 and len(sep) == ncol:
                j = i + 2
                body: list[list[str]] = []
                valid = True
                while j < n and "|" in lines[j] and lines[j].strip():
                    row = _split_md_row(lines[j])
                    if len(row) != ncol:
                        valid = False
                        break
                    body.append(row)
                    j += 1
                if valid and body:
                    empty_cols = {
                        c
                        for c in range(ncol)
                        if all(re.fullmatch(r"[\s,;:]*", row[c]) for row in body)
                    }
                    kept = [
                        c
                        for c in range(ncol)
                        if c not in empty_cols
                        or (
                            len(empty_cols) >= ncol - 1
                            and not _EMPTY_COL_HEADER_RE.search(header[c])
                        )
                    ]
                    if 1 <= len(kept) < ncol:
                        out.append("| " + " | ".join(header[c] for c in kept) + " |")
                        out.append("| " + " | ".join(sep[c] for c in kept) + " |")
                        for row in body:
                            out.append("| " + " | ".join(row[c] for c in kept) + " |")
                        i = j
                        continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


_LEGACY_TOOL_WRAPPER_RE = re.compile(
    r'\{\s*"tool"\s*:\s*"(?:final_answer|final_response|answer)"',
    re.IGNORECASE,
)
_LEGACY_CONTENT_FIELD_RE = re.compile(
    r'"(?:content|final_answer|answer|response|text)"\s*:\s*"',
    re.IGNORECASE,
)


def _unwrap_legacy_final_answer(text: str) -> str:
    """Unwrap complete or truncated pseudo-tool `final_answer` JSON wrappers in baseline runs."""
    stripped = text.strip()
    fenced_spans = [
        (fm.start(), fm.end()) for fm in _FENCED_CODE_BLOCK_RE.finditer(stripped) if fm.start() > 0
    ]
    m: re.Match[str] | None = None
    for cand in _LEGACY_TOOL_WRAPPER_RE.finditer(stripped):
        pos = cand.start()
        if any(s <= pos < e for s, e in fenced_spans):
            continue
        m = cand
        break
    if m is None:
        return text
    tail = stripped[m.start() :]
    try:
        loaded = json.loads(tail)
        if isinstance(loaded, dict):
            raw_args = loaded.get("args") or loaded.get("arguments") or {}
            if isinstance(raw_args, dict):
                for key in ("content", "final_answer", "answer", "response", "text"):
                    if raw_args.get(key):
                        return str(raw_args[key]).strip()
    except Exception:
        pass
    field_m = _LEGACY_CONTENT_FIELD_RE.search(tail)
    if field_m is None:
        return text
    raw_body = tail[field_m.end() :]
    raw_body = re.sub(r'"\s*\}\s*\}\s*$', "", raw_body)
    # Strip odd trailing backslash escape before decoding JSON string escapes.
    if (len(raw_body) - len(raw_body.rstrip("\\"))) % 2 == 1:
        raw_body = raw_body[:-1]
    try:
        decoded = json.loads(f'"{raw_body}"')
        if isinstance(decoded, str) and decoded.strip():
            return decoded.strip()
    except Exception:
        pass
    return (
        raw_body.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace('\\"', '"')
        .replace("\\t", "\t")
        .replace("\\\\", "\\")
        .strip()
    )


def scrub_blind_output(text: str) -> str:
    """Strip internal worker/specialist identifiers & SCADG citations without altering prose numbers."""
    unwrapped = _unwrap_legacy_final_answer(text)

    def _scrub_prose(segment: str) -> str:
        s = AGENT_LEAK_SCRUB_RE.sub("", segment)
        s = _INTERNAL_STAGE_TAG_RE.sub("", s)
        s = _SCADG_REF_SCRUB_RE.sub("", s)
        s = _SCADG_BARE_ID_RE.sub("", s)
        s = _INTERNAL_LEAK_EXTRA_RE.sub("", s)
        # Remove empty inline code, parenthetical/bracket remnants, dangling labels, and orphaned punctuation.
        s = re.sub(r"`\s*`", "", s)
        s = re.sub(
            r"\(\s*(?:(?:via|per|from|see|citing|based\s+on|satisfying|grounded\s+in|ref\.?|"
            r"evidence(?:\s+ids?)?|sources?|nodes?|refs?|ids?)\b[ \t,:;\.\-]*)*\s*\)",
            "",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\[\s*(?:(?:evidence(?:\s+ids?)?|sources?|nodes?|refs?|ids?)\b[ \t,:;\.\-]*)*\s*\]",
            "",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\([ \t]*[,;]+[ \t]*", "(", s)
        s = re.sub(r"[ \t]*[,;]+[ \t]*\)", ")", s)
        s = re.sub(r"(?<=\|)[ \t]*[,;:]+[ \t]*(?=\|)", "", s)
        s = re.sub(r"[ \t]{2,}", " ", s)
        s = re.sub(r"[ \t]+([,.;:!?])", r"\1", s)
        s = re.sub(r"([,;])(?:[ \t]*[,;])+", r"\1", s)
        s = re.sub(r"[,;]+[ \t]*([.;:!?])", r"\1", s)
        return s

    parts: list[str] = []
    pos = 0
    for m in _FENCED_CODE_BLOCK_RE.finditer(unwrapped):
        parts.append(_scrub_prose(unwrapped[pos : m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(_scrub_prose(unwrapped[pos:]))
    cleaned = _drop_empty_markdown_table_columns("".join(parts))
    return cleaned.strip()


def extract_prompt_preview(prompt: str, max_len: int = 128) -> str:
    """Return a clean single-line preview of a run's user prompt."""
    collapsed = " ".join(prompt.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1].rstrip() + "…"


def compute_prompt_hash(prompt: str) -> str:
    """Return a stable normalized short hash for matching Team/Baseline prompt pairs."""
    normalized = " ".join(prompt.lower().split())
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def build_patch_diffs(
    patches: list[StagedPatch],
    backups: list[PatchBackup],
) -> dict[str, dict[str, Any]]:
    """Build structured line-numbered unified diffs comparing staged patches to backups."""
    backup_by_path: dict[str, PatchBackup] = {}
    for backup in backups:
        # Earliest backup represents pre-run baseline state for that file.
        backup_by_path.setdefault(backup.relative_path, backup)

    diffs: dict[str, dict[str, Any]] = {}
    for patch in patches:
        backup = backup_by_path.get(patch.relative_path)
        old_text = (
            backup.previous_content
            if backup is not None and backup.existed_before and backup.previous_content is not None
            else ""
        )
        old_lines = old_text.splitlines()
        new_lines = patch.new_content.splitlines()
        raw_diff = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{patch.relative_path}",
                tofile=f"b/{patch.relative_path}",
                lineterm="",
                n=3,
            )
        )
        structured_lines: list[dict[str, Any]] = []
        additions = 0
        deletions = 0
        old_ln = 0
        new_ln = 0
        for line in raw_diff:
            if line.startswith("---") or line.startswith("+++"):
                continue
            if line.startswith("@@"):
                hunk_match = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
                if hunk_match:
                    old_ln = int(hunk_match.group(1))
                    new_ln = int(hunk_match.group(2))
                structured_lines.append(
                    {"type": "hunk", "old_ln": None, "new_ln": None, "text": line}
                )
            elif line.startswith("+"):
                additions += 1
                structured_lines.append(
                    {"type": "add", "old_ln": None, "new_ln": new_ln, "text": line[1:]}
                )
                new_ln += 1
            elif line.startswith("-"):
                deletions += 1
                structured_lines.append(
                    {"type": "del", "old_ln": old_ln, "new_ln": None, "text": line[1:]}
                )
                old_ln += 1
            else:
                text_val = line[1:] if line.startswith(" ") else line
                structured_lines.append(
                    {"type": "context", "old_ln": old_ln, "new_ln": new_ln, "text": text_val}
                )
                old_ln += 1
                new_ln += 1

        diffs[patch.patch_id] = {
            "patch_id": patch.patch_id,
            "relative_path": patch.relative_path,
            "existed_before": bool(backup.existed_before) if backup is not None else False,
            "has_backup": backup is not None,
            "applied": patch.applied,
            "additions": additions,
            "deletions": deletions,
            "lines": structured_lines,
        }
    return diffs


def read_store_events(store: RunStoreProtocol, run_id: str) -> list[dict[str, Any]]:
    """Read immutable event records from `RunStoreProtocol` or in-memory test fakes."""
    list_events_fn = getattr(store, "list_events", None)
    if callable(list_events_fn):
        raw = list_events_fn(run_id)
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
    events_map = getattr(store, "events", None)
    if isinstance(events_map, dict):
        raw = events_map.get(run_id, [])
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
    return []


def read_store_prompt(
    store: RunStoreProtocol,
    run_id: str,
    events: list[dict[str, Any]] | None = None,
    snapshot: GraphSnapshot | None = None,
) -> str:
    """Resolve user prompt from RunStore metadata, events, or prompt-fact fallback."""
    get_prompt_fn = getattr(store, "get_run_prompt", None)
    if callable(get_prompt_fn):
        res = get_prompt_fn(run_id)
        if isinstance(res, str) and res:
            return res
    prompts_map = getattr(store, "prompts", None)
    if isinstance(prompts_map, dict):
        res = prompts_map.get(run_id)
        if isinstance(res, str) and res:
            return res
    for evt in events or ():
        payload = evt.get("payload")
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("prompt"), str)
            and payload["prompt"]
        ):
            return payload["prompt"]
    if snapshot is not None and snapshot.prompt_facts:
        return "\n".join(pf.quote for pf in snapshot.prompt_facts if pf.quote)
    return ""


def read_final_answer(events: list[dict[str, Any]]) -> str:
    """Extract the latest emitted `final_answer` from run events."""
    final_answer = ""
    for evt in events:
        etype = str(evt.get("type", ""))
        payload = evt.get("payload")
        if not isinstance(payload, dict):
            continue
        if etype in {"run_completed", "synthesis_completed", "final_answer"} and isinstance(
            payload.get("final_answer"), str
        ):
            final_answer = payload["final_answer"]
    return final_answer


def extract_verified_evidence_texts(
    snapshot: GraphSnapshot | None,
    *,
    include_sandbox: bool = True,
) -> list[str]:
    """Collect stdout/quote snippets and URLs from verified `EvidenceNode`s."""
    evidence_texts: list[str] = []
    if snapshot is None:
        return evidence_texts
    sandbox_types = {EvidenceSourceType.PYTHON_SANDBOX, EvidenceSourceType.Z3_SOLVER}
    for ev in snapshot.evidence:
        if not ev.verified:
            continue
        if not include_sandbox and ev.source_type in sandbox_types:
            continue
        if ev.quote_or_stdout:
            evidence_texts.append(ev.quote_or_stdout)
        if ev.url:
            evidence_texts.append(ev.url)
    return evidence_texts


def ensure_run_persisted(
    store: RunStoreProtocol,
    run_id: str,
    status: RunStatus,
    prompt: str,
    final_answer: str,
    *,
    run_type: str,
    applied_patches: list[str] | None = None,
    snapshot: GraphSnapshot | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    """Ensure run status, optional snapshot, and `run_completed` event exist in `store`."""
    if store.get_run_status(run_id) is None:
        store.create_run(status, prompt)
    else:
        store.update_run_status(status)
    if snapshot is not None:
        store.save_graph_snapshot(snapshot)
    existing_types = {str(e.get("type", "")) for e in read_store_events(store, run_id)}
    if "run_completed" not in existing_types:
        payload: dict[str, Any] = {
            "run_type": run_type,
            "prompt": prompt,
            "final_answer": final_answer,
            "applied_patches": list(applied_patches or ()),
        }
        if extra_payload:
            payload.update(extra_payload)
        store.append_event(run_id, "run_completed", payload)


def compute_prose_stats(
    matcher: NumericMatcher,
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
    url_evidence_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Compute symmetric unbacked figure/URL stats shared across `eval` and `observatory`."""
    backed_qtys: list[LightweightQuantity] = []
    allowed_urls: set[str] = set()
    for src in (prompt, *evidence_texts):
        if not src:
            continue
        backed_qtys.extend(matcher.extract_quantities(src))
        if url_evidence_texts is None:
            allowed_urls.update(matcher.extract_urls(src))
    if url_evidence_texts is not None:
        for src in (prompt, *url_evidence_texts):
            if src:
                allowed_urls.update(matcher.extract_urls(src))

    out_qtys = matcher.extract_quantities(output_text, mask_code_blocks=True)
    unbacked_figures: list[str] = []
    for qty in out_qtys:
        if _is_universal_unit_constant(qty.value, qty.unit, qty.raw_text):
            continue
        if any(
            matcher.values_match(qty, bq.normalized_value, bq.normalized_unit, bq.raw_text)
            or (
                bool(bq.unit)
                and bq.normalized_unit not in _CURRENCY_CODES
                and bq.value != bq.normalized_value
                and matcher.values_match(qty, bq.value, bq.unit, bq.raw_text)
            )
            for bq in backed_qtys
        ):
            continue
        unbacked_figures.append(qty.raw_text)

    out_urls = matcher.extract_urls(output_text)
    unverified_urls_count = sum(1 for url in out_urls if url not in allowed_urls)
    return {
        "run_id": run_id,
        "extracted_figures_count": len(out_qtys),
        "unbacked_figures_count": len(unbacked_figures),
        "unbacked_figures": unbacked_figures,
        "unverified_urls_count": unverified_urls_count,
        "llm_calls": llm_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_sec": latency_sec,
        "applied_patches_count": applied_patches_count,
    }


class LightweightProseMatcher(NumericMatcher):
    """Symmetric post-hoc prose analyzer sharing `chain_of_command.numeric.NumericMatcher`."""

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
        url_evidence_texts: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute symmetric unbacked figure/URL stats identically to `SymmetricComparator`."""
        return compute_prose_stats(
            self,
            prompt,
            output_text,
            evidence_texts,
            run_id=run_id,
            llm_calls=llm_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_sec=latency_sec,
            applied_patches_count=applied_patches_count,
            url_evidence_texts=url_evidence_texts,
        )


def build_anonymized_pair(
    team_text: str,
    baseline_text: str,
    *,
    seed: int = 42,
) -> tuple[dict[str, str], str, str]:
    """Randomly assign `(team_text, baseline_text)` to anonymized `(Response A, Response B)`."""
    rng = random.Random(seed)
    team_clean = scrub_blind_output(team_text)
    base_clean = scrub_blind_output(baseline_text)
    if rng.random() < 0.5:
        return {"A": "team", "B": "baseline"}, team_clean, base_clean
    return {"A": "baseline", "B": "team"}, base_clean, team_clean


__all__ = [
    "AGENT_LEAK_SCRUB_RE",
    "ASSUMPTION_MARKER_RE",
    "GAP_MARKER_RE",
    "LightweightProseMatcher",
    "LightweightQuantity",
    "_normalize_value_and_unit",
    "build_anonymized_pair",
    "build_patch_diffs",
    "compute_prose_stats",
    "compute_prompt_hash",
    "ensure_run_persisted",
    "extract_prompt_preview",
    "extract_verified_evidence_texts",
    "read_final_answer",
    "read_store_events",
    "read_store_prompt",
    "scrub_blind_output",
]
