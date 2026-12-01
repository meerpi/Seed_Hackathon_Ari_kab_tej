"""Automated PR guardrail script preventing multi-AI drift, test tampering, and lane collisions."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

FROZEN_PREFIXES = (
    "src/chain_of_command/config.py",
    "src/chain_of_command/contracts.py",
    "src/chain_of_command/graph/models.py",
    ".github/",
    "AGENTS.md",
    "CLAUDE.md",
    ".cursor/rules/",
    "tests/contracts/",
)

DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")

LANE_OWNERSHIP: dict[str, tuple[str, ...]] = {
    "lane1": (
        "src/chain_of_command/config.py",
        "src/chain_of_command/contracts.py",
        "src/chain_of_command/llm/",
        "src/chain_of_command/graph/",
        "src/chain_of_command/messaging/",
        "src/chain_of_command/agents/lead.py",
        "src/chain_of_command/agents/specialist.py",
        "src/chain_of_command/agents/synthesizer.py",
        "src/chain_of_command/scheduler/dag.py",
        "src/chain_of_command/scheduler/orchestrator.py",
        "tests/fakes.py",
    ),
    "lane2": (
        "src/chain_of_command/tools/",
        "src/chain_of_command/agents/constitution.py",
        "src/chain_of_command/agents/det_gate.py",
        "src/chain_of_command/agents/auditors.py",
        "src/chain_of_command/scheduler/loop_control.py",
        "src/chain_of_command/scheduler/budget.py",
    ),
    "lane3": (
        "src/chain_of_command/agents/baseline.py",
        "src/chain_of_command/eval/",
        "src/chain_of_command/mcp_server/",
        "src/chain_of_command/cli.py",
        "src/chain_of_command/observatory/",
        "eval/",
        "notebooks/",
    ),
}

_SKIP_OR_XFAIL_RE = re.compile(r"@pytest\.mark\.(skip|xfail)\b|pytest\.skip\(")
_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore\b")


def _matches_prefix(path: str, prefix: str) -> bool:
    if prefix.endswith("/"):
        return path.startswith(prefix)
    return path == prefix


def _owner_lane(path: str) -> str | None:
    for lane, prefixes in LANE_OWNERSHIP.items():
        if any(_matches_prefix(path, p) for p in prefixes):
            return lane
    return None


def evaluate_pr_changes(
    *,
    changed_files: list[str],
    deleted_files: list[str],
    added_lines_by_file: dict[str, list[str]],
    labels: set[str],
    head_ref: str,
) -> list[str]:
    """Return list of human-readable guardrail violations (empty list means pass)."""
    errors: list[str] = []

    frozen_hits = [f for f in changed_files if any(_matches_prefix(f, p) for p in FROZEN_PREFIXES)]
    if frozen_hits and "contract-change" not in labels:
        errors.append(
            "Frozen contract/guardrail files modified without `contract-change` label: "
            + ", ".join(sorted(frozen_hits))
        )

    dep_hits = [f for f in changed_files if f in DEPENDENCY_FILES]
    if dep_hits and "deps-approved" not in labels:
        errors.append(
            "Dependency files modified without `deps-approved` label: "
            + ", ".join(sorted(dep_hits))
        )

    deleted_contracts = [f for f in deleted_files if f.startswith("tests/contracts/")]
    if deleted_contracts:
        errors.append(
            "Deleting frozen contract tests is forbidden: " + ", ".join(sorted(deleted_contracts))
        )

    for path, added_lines in added_lines_by_file.items():
        if path.startswith("tests/") and path != "tests/contracts/test_pr_guard.py":
            for line in added_lines:
                if _SKIP_OR_XFAIL_RE.search(line):
                    errors.append(
                        f"Test tampering (`skip`/`xfail`) detected in {path}: {line.strip()}"
                    )
        if path.startswith("src/"):
            for line in added_lines:
                if _TYPE_IGNORE_RE.search(line) and "# reason:" not in line:
                    errors.append(
                        f"Unexplained `# type: ignore` in {path} (append `# reason: ...`): {line.strip()}"
                    )

    branch_lane = head_ref.split("/", 1)[0] if "/" in head_ref else ""
    if branch_lane in LANE_OWNERSHIP and "cross-lane-approved" not in labels:
        for path in changed_files:
            owner = _owner_lane(path)
            if owner is not None and owner != branch_lane:
                # Allow frozen files already handled by `contract-change` label
                if (
                    any(_matches_prefix(path, p) for p in FROZEN_PREFIXES)
                    and "contract-change" in labels
                ):
                    continue
                errors.append(
                    f"Branch `{head_ref}` ({branch_lane}) modified `{path}` owned by `{owner}` "
                    "without `cross-lane-approved` label."
                )
    elif branch_lane not in LANE_OWNERSHIP and "cross-lane-approved" not in labels:
        unprefixed_lane_files = [
            path
            for path in changed_files
            if _owner_lane(path) is not None
            and not (
                any(_matches_prefix(path, p) for p in FROZEN_PREFIXES)
                and "contract-change" in labels
            )
        ]
        if unprefixed_lane_files:
            errors.append(
                f"Branch `{head_ref}` modifies exclusive lane files without a "
                "`lane1/`, `lane2/`, or `lane3/` branch prefix (or `cross-lane-approved` label): "
                + ", ".join(sorted(set(unprefixed_lane_files)))
            )

    return errors


def _git_output(*args: str) -> str:
    proc = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return proc.stdout


def parse_name_status(status_out: str) -> tuple[list[str], list[str]]:
    """Parse `git diff --name-status` handling modifications, deletions, renames, and copies."""
    changed_files: list[str] = []
    deleted_files: list[str] = []
    seen_changed: set[str] = set()
    for raw_line in status_out.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        status = parts[0]
        if status.startswith(("R", "C")) and len(parts) >= 3:
            src_path, dst_path = parts[1], parts[2]
            for p in (src_path, dst_path):
                if p not in seen_changed:
                    changed_files.append(p)
                    seen_changed.add(p)
            if status.startswith("R"):
                deleted_files.append(src_path)
        else:
            path = parts[-1]
            if path not in seen_changed:
                changed_files.append(path)
                seen_changed.add(path)
            if status.startswith("D"):
                deleted_files.append(path)
    return changed_files, deleted_files


def _collect_git_diff(base_sha: str) -> tuple[list[str], list[str], dict[str, list[str]]]:
    status_out = _git_output("diff", "--name-status", f"{base_sha}...HEAD")
    changed_files, deleted_files = parse_name_status(status_out)

    added_lines_by_file: dict[str, list[str]] = {}
    diff_out = _git_output("diff", "--unified=0", f"{base_sha}...HEAD")
    current_file: str | None = None
    for line in diff_out.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
            added_lines_by_file.setdefault(current_file, [])
        elif line.startswith("+") and not line.startswith("+++") and current_file is not None:
            added_lines_by_file[current_file].append(line[1:])

    return changed_files, deleted_files, added_lines_by_file


def main() -> int:
    base_sha = os.environ.get("BASE_SHA", "").strip()
    if not base_sha:
        print("BASE_SHA not set; skipping git diff guard.")
        return 0

    head_ref = os.environ.get("PR_HEAD_REF", "").strip()
    labels_raw = os.environ.get("PR_LABELS", "[]").strip() or "[]"
    labels = {str(x) for x in json.loads(labels_raw)}

    changed_files, deleted_files, added_lines_by_file = _collect_git_diff(base_sha)
    errors = evaluate_pr_changes(
        changed_files=changed_files,
        deleted_files=deleted_files,
        added_lines_by_file=added_lines_by_file,
        labels=labels,
        head_ref=head_ref,
    )
    if errors:
        print("PR GUARDRAIL CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f" - {err}", file=sys.stderr)
        return 1
    print(f"PR guard passed ({len(changed_files)} changed files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
