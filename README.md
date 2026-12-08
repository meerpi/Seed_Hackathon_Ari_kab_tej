<div align="center">

<img src="docs/assets/coc-hero-banner.svg" alt="Chain of Command — Offline-First Multi-Agent Verification Runtime over MCP" width="100%" />

<br />
<br />

[![Demo Video](https://img.shields.io/badge/YouTube-Full%20Demo%20(4m%2041s)-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/tQHObaLX4-4)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![MCP 2.x](https://img.shields.io/badge/MCP-stdio%20%2B%20Streamable%20HTTP-7C3AED?style=for-the-badge)](src/chain_of_command/mcp_server/server.py)
[![Fault Traps Caught](https://img.shields.io/badge/Fault%20Injection-4%2F4%20Caught%20%7C%200%20Leaks-10B981?style=for-the-badge)](eval/fault_injection/suite.py)
[![Automated Tests](https://img.shields.io/badge/Pytest-178%20Tests-0EA5E9?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Architecture Contracts](https://img.shields.io/badge/Import--Linter-4%2F4%20Kept-6366F1?style=for-the-badge)](pyproject.toml)
[![Offline-First](https://img.shields.io/badge/Mode-100%25%20Offline--First-0F172A?style=for-the-badge)](src/chain_of_command/config.py)
[![Zero Hardcoding](https://img.shields.io/badge/Domains-Zero%20Topic%20Hardcoding-D97706?style=for-the-badge)](src/chain_of_command/agents/constitution.py)

<h3>
  Coordinated Multi-Agent Teams with Shared Verified State (<code>SCADG</code>),<br />
  Deterministic Python/SymPy/Z3 Code Gates, Context-Blind Auditors &amp; Live Observatory UI over MCP
</h3>

<p>
  <em>SEED Hackathon 2026 — The Age of Autonomy (Brief 02: Chain of Command) · <b>The Warriors (TEAM 30)</b></em>
</p>

<p>
  <a href="#live-demo-video">Demo Video</a> &nbsp;·&nbsp;
  <a href="#live-observatory-product-tour">Product Tour</a> &nbsp;·&nbsp;
  <a href="#system-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#core-innovations">Innovations</a> &nbsp;·&nbsp;
  <a href="#60-second-quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#mcp-server--4-layer-universal-byok">MCP &amp; BYOK</a> &nbsp;·&nbsp;
  <a href="#verification-fault-injection--5-world-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#team--3-lane-ownership--the-warriors-team-30">Team</a>
</p>

</div>

---

> **New teammates (Kabir & Tejas):** Start with [TEAMMATES_README.md](TEAMMATES_README.md) for setup steps, branch conventions, lane ownership, and coding guardrails.

---

## At-a-Glance Verified Engineering Scorecard

<table>
  <tr>
    <td align="center" width="16.6%">
      <h3><code>4 / 4</code></h3>
      <sub><b>Fault-Injection Traps</b><br />0 leaked · 0 loops</sub>
    </td>
    <td align="center" width="16.6%">
      <h3><code>9</code> / <code>6</code></h3>
      <sub><b>MCP Surface</b><br />9 Tools · 6 Resources</sub>
    </td>
    <td align="center" width="16.6%">
      <h3><code>0 LLM</code></h3>
      <sub><b>Stage 3A Code Gate</b><br />Python · SymPy · Z3</sub>
    </td>
    <td align="center" width="16.6%">
      <h3><code>3×</code></h3>
      <sub><b>Blind MARCH Auditors</b><br />Identity-stripped review</sub>
    </td>
    <td align="center" width="16.6%">
      <h3><code>70–85%</code></h3>
      <sub><b>KV Prefix Reuse</b><br />700–1,200 tok briefs</sub>
    </td>
    <td align="center" width="16.6%">
      <h3><code>178</code></h3>
      <sub><b>Automated Tests</b><br />4/4 import contracts</sub>
    </td>
  </tr>
</table>

**Chain of Command (`coc`)** is an **offline-first, topic-free, model-agnostic multi-agent runtime** exposed over the **Model Context Protocol (MCP)**. Instead of passing bloated chat histories between agents, a **Lead Architect** dynamically compiles prompt-specific specialists around a shared SQLite **Signed Claim-Assumption-Decision Graph (`SCADG`)**, forces every number, unit, URL, and constraint through a **pure-Python deterministic code gate (`Stage 3A`)** and **three context-blind AI auditors (`Stage 3B`)** with bounded **ATMS** rework and **Conformal Back-Off**, and synthesizes one clean, evidence-locked answer — paired with a real-time **Studio Observatory Web UI** and **symmetric Blind A/B Evaluation**.

---

## Why Chain of Command?

A single LLM working through a multi-sided task operates inside one attention window — dropping earlier constraints, silently contradicting itself across sections, and inventing missing facts in the same confident tone used for verified evidence. Meanwhile, naive multi-agent chat frameworks fail **41%–86.7%** of the time *(Cemri et al., 2025)* by repeating context decay over transcripts and letting peers rubber-stamp each other's errors.

| Failure Mode | Why Single Agents & Naive Swarms Fail | How Chain of Command Solves It |
|---|---|---|
| **Decision Drift** | One attention window drops earlier constraints; forwarding full chat transcripts between agents compounds decay. | Shared typed **SQLite `SCADG`** locks verbatim `@P#` prompt facts and executable `@K#` rules upfront; each specialist receives a tight **700–1,200 token** scoped brief. |
| **Negative Multi-Agent Scaling** | Splitting tightly sequential reasoning hurts quality by up to **−70%** *(Kim et al., 2025/2026)*. | **Adaptive Decomposability Gate** parallelizes only independent DAG branches (**+80.8%** scaling regime) while keeping tightly coupled chains unified. |
| **Math Slips & Rubber-Stamping** | Verbal self-review fails without external feedback *(Kamoi et al., 2024)* and peers accept persuasive wrong drafts. | **Stage 3A** deterministic Python/SymPy/Z3 code gate (**0 LLM calls**) + **Stage 3B** 3 persuasion-stripped blind auditors cut error amplification (**17.2× → 4.4×** regime). |
| **Unmarked Hallucinations** | Missing external facts are silently fabricated in authoritative prose. | **Conformal Back-Off** strips unbacked precision, converts needed inputs into explicit `@A#` assumptions with Python flip thresholds, or opens explicit `KNOWLEDGE_GAP` nodes. |
| **Small-Model Collapse** | Rigid nested JSON schemas and huge transcripts break 7B–30B open-weight models. | Flat worker deltas, **Think-Free → Parse-Strict** decoupling, mandatory Python math offloading, **70–85% KV prefix caching**, and selective **MAKER** micro-voting. |
| **Unsafe File Edits** | Unaudited agents overwrite repository files mid-run or corrupt shared codebases. | Non-overlapping file ownership globs, staged diffs audited before commit, per-workspace mutex atomic apply, and instant `rollback_patches(run_id)`. |

---

## Live Demo Video

<div align="center">
  <a href="https://youtu.be/tQHObaLX4-4" target="_blank">
    <img src="https://img.youtube.com/vi/tQHObaLX4-4/hqdefault.jpg" alt="Watch the Chain of Command 4m 41s End-to-End Demo Video on YouTube" width="760" />
  </a>
  <br />
  <br />
  <a href="https://youtu.be/tQHObaLX4-4">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20Full%20Working%20Demo%20(4m%2041s)-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch Full Demo on YouTube" />
  </a>
  <p><sub><b>Direct link:</b> <a href="https://youtu.be/tQHObaLX4-4">https://youtu.be/tQHObaLX4-4</a> · Also embedded directly in the Observatory's <b>Demo</b> tab with clickable chapter jumps.</sub></p>
</div>

| Timestamp | Walkthrough Chapter |
|---|---|
| **[0:00](https://youtu.be/tQHObaLX4-4?t=0)** | Introduction, Single-LLM Drift & 6-Stage System Architecture |
| **[0:42](https://youtu.be/tQHObaLX4-4?t=42)** | Live CLI Verification — `4/4` Offline Fault-Injection Traps, `4/4` Import Contracts & `178` Tests |
| **[1:25](https://youtu.be/tQHObaLX4-4?t=85)** | Studio Observatory Overview, 4-Layer BYOK MCP Docs & Multi-Provider Workbench |
| **[2:14](https://youtu.be/tQHObaLX4-4?t=134)** | Live Audit (`T01`), Clickable `@F_total` Proof Plate, Zoomable SCADG, P2P & Stage 3A `'28%'` Rework |
| **[3:35](https://youtu.be/tQHObaLX4-4?t=215)** | Fair Blind A/B Gate (`0` vs `4` Unbacked Figures), Analytics, 9 MCP Tools & 5-World Hardware Scaling |

---

## Live Observatory Product Tour

Served zero-build via `uv run coc ui --port 8765` or alongside MCP via `uv run coc serve --transport http --port 8000 --ui-port 8765` (Starlette + SSE `/api/runs/{id}/stream` + offline bundled typography):

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/01-landing-hero.png" alt="Chain of Command Public Overview and Architecture Hero" width="100%" />
      <p align="center"><b>1. Public Overview &amp; Interactive Architecture</b><br /><sub>Clear 5-stage lifecycle (Plan → Execute → Verify → Rework → Deliver), standalone Docs with copy-paste MCP snippets, and zero-login instant access.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/02-workbench.png" alt="Chain of Command Workbench Prompt Command Center" width="100%" />
      <p align="center"><b>2. Workbench Command Center</b><br /><sub>Launch Multi-Agent Team, Single-Agent Baseline, or Head-to-Head A/B Race runs with collapsible provider/model/profile controls and live SSE progress.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/03-runs-overview.png" alt="Runs Overview Stepper and Execution DAG" width="100%" />
      <p align="center"><b>3. Runs Overview &amp; Live Execution DAG</b><br /><sub>4-stage verification stepper, parallel specialist task DAG, live event stream, and model/token telemetry cards.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/04-runs-proofs.png" alt="Synthesized Verdict with Clickable Proof Plate Citations" width="100%" />
      <p align="center"><b>4. Verdict &amp; Clickable Proof Plate Inspector</b><br /><sub>Every number links to its exact SCADG record (e.g., <code>@F_total</code> → <code>$16,250 COMPUTED</code> → upstream Python sandbox script &amp; SHA-256 hash).</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/05-observatory-scadg.png" alt="Forensic Observatory Interactive Zoomable SCADG Provenance Graph" width="100%" />
      <p align="center"><b>5. Forensic SCADG Provenance Graph</b><br /><sub>Zoomable SVG lineage graph tracing prompt facts, sandbox outputs, figures, assumptions, claims, and decisions with a searchable 7-lane ledger.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/06-observatory-rework.png" alt="Stage 3A Rejection Tickets and Unified Workspace Patch Diff" width="100%" />
      <p align="center"><b>6. Stage 3A Rejection Tickets &amp; Safe Patch Diffs</b><br /><sub>Deterministic code gate catches unsourced figures (<code>28%</code>) before output, while verified edits (<code>deployment.yaml</code>) apply atomically with rollback backup.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/07-blind-ab-gate.png" alt="Blind A/B Evaluation Gate comparing Team vs Single-Agent Baseline" width="100%" />
      <p align="center"><b>7. Randomized Blind A/B Gate</b><br /><sub>Withholds identities for unbiased grading, then reveals symmetric prose audits (e.g., Team <b>0 unbacked</b> vs. Single-Agent Baseline <b>4 unbacked</b>).</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/08-analytics.png" alt="Verification Analytics Dashboard" width="100%" />
      <p align="center"><b>8. Verification Analytics &amp; MCP Integrations</b><br /><sub>Run verification rate KPIs, SVG outcomes donut, runtime trends, per-run breakdown table, and one-click MCP client configurations.</sub></p>
    </td>
  </tr>
</table>

---

## System Architecture

<p align="center">
  <img src="docs/assets/coc-architecture.svg" alt="Chain of Command 6-Stage System Architecture Diagram" width="100%" />
</p>

<details>
<summary><b>View Interactive Mermaid Pipeline Flowchart</b></summary>

```mermaid
flowchart TD
    Client["External MCP Assistant (Judge / User)<br/>4-Layer BYOK: Headers · Args · configure_model · Env"]
    MCP["MCP Server (FastMCP)<br/>stdio + Streamable HTTP (/mcp) · Progress · Async Tasks · Resources"]
    Orch["Run Orchestrator<br/>run_id Isolation · Budget Governor"]
    Lead["Lead Architect<br/>Decomposability Gate · Contract Planner · 3-Layer Specialist Compiler"]
    SCADG[("Typed SQLite SCADG + Live ATMS + OCC Store<br/>Prompt Facts · Evidence · Figures · Assumptions · Claims · Decisions · Constraints")]
    UI["Live Observatory Web UI (Optional)<br/>Starlette + SSE (/api/runs/{id}/stream) · Workbench · Runs · Observatory · A/B · Analytics"]
    DAG["Event-Driven Async DAG Scheduler<br/>Per-Node Verification Barrier (No Unverified Downstream Reads)"]
    Specs["Parallel Context-Quarantined Specialists (1..N)<br/>Typed P2P Actor Mailboxes (Hop TTL ≤ 2, Pair Caps)"]
    Tools["Offline-First Tool Plane<br/>Path-Jailed Workspace Read/Staged-Edit · Python/SymPy/Z3 Sandbox · Opt-In Web"]
    S3A["Stage 3A: Deterministic Gate (0 LLM Calls)<br/>numeric.py Normalization · Sandbox Replay · Constraint Eval · Collision Index"]
    S3B["Stage 3B: 3 Context-Blind MARCH Auditors<br/>Source Entailment · Cross-Step Contradiction/Z3 · Epistemic Falsifier / EVSE"]
    Rework["Control Bus: Surgical Rework + Conformal Back-Off<br/>Concrete Defect Tickets · R_max=2 · C_max=2 ATMS Cascade Cap · Rollback"]
    Synth["Single-Voice Evidence-Locked Synthesizer<br/>Approved Nodes Only → Post-Synthesis Stage 3A Delta Gate"]
    Patch["Atomic Workspace Patch Apply<br/>Per-Workspace Mutex + Pre-Edit Backup + rollback_patches"]

    Client <--> MCP
    MCP --> Orch
    Orch --> Lead
    Lead -->|Locks Invariants + DAG| SCADG
    Orch --> DAG
    SCADG -.->|SSE + Read-Only SQLite| UI
    SCADG -->|Prefix-Cached Scoped Briefs| Specs
    DAG --> Specs
    Specs <--> Tools
    Specs -->|Flat OCC Deltas| SCADG
    SCADG --> S3A
    S3A -->|Pass| S3B
    S3A -->|Hard Reject| Rework
    S3B -->|Falsification Ticket| Rework
    Rework -->|Targeted Re-run / ATMS Stale Wave| DAG
    S3B -->|Verified / Backed-Off| Patch
    S3B -->|Approved SCADG Only| Synth
    Synth -->|Clean Single-Voice Prose| MCP
```

</details>

---

## Core Innovations

### 1. Adaptive Lead Planning & Zero-Topic-Hardcoding Specialists
- **Decomposability Gate (`agents/lead.py`):** Splits loosely coupled tracks into parallel DAG waves while keeping tightly sequential chains unified to prevent coordination degradation.
- **3-Layer Specialist Compilation (`agents/constitution.py`, `agents/lead.py`):**
  1. **Layer 1:** Byte-identical ~200-token **Epistemic Constitution** across every run.
  2. **Layer 2:** Five domain-agnostic cognitive **Meta-Skills** (`quantitative_modeler`, `constraint_verifier`, `causal_risk_analyst`, `rule_compliance_mapper`, `tradeoff_architect`).
  3. **Layer 3:** Dynamically compiled per-prompt contract (owned sub-questions, forbidden-overlap list, prompt-derived verification checklist, non-overlapping file-edit globs).

### 2. Typed SQLite `SCADG`, `OCC`, & `ATMS` Dependency Lineage
- **7 Typed Proof Records (`graph/models.py`, `graph/scadg.py`):**
  - `@P#` `PROMPT_FACT` — Immutable verbatim facts locked from the user prompt
  - `@E#` `EVIDENCE` — Cryptographically SHA-256 hashed file reads, sandbox scripts/outputs, or opt-in web evidence
  - `@F#` `FIGURE` — Normalized numeric quantities (`entity`, `metric`, `unit`, `denominator`, `time_scope`) + `STANDARD_CONSTANT` whitelist
  - `@A#` `ASSUMPTION` — Explicit declared assumptions with Python-computed sensitivity flip thresholds
  - `@C#` `CLAIM` — Grounded analytical claims (`VERIFIED`, `DISPUTED`, `REJECTED`, `BACKED_OFF`, `STALE`)
  - `@D#` `DECISION` — Recommendations explicitly linked to `rationale_ids` and `conditional_on` assumptions
  - `@K#` `CONSTRAINT` — Executable Python/SymPy/Z3 hard rules verified directly in the sandbox
- **Per-Node Verification Barrier (`scheduler/dag.py`):** Downstream tasks wait until parents pass Stage 3A + 3B (`VERIFIED` or `BACKED_OFF`), stopping bad premises from propagating across waves.
- **Provenance Priority:** Collisions resolve deterministically via `PROMPT_FACT > FILE_VERIFIED / COMPUTED > WEB_VERIFIED > PARAMETRIC_VERIFIED > ASSUMPTION`.
- **Prefix-Cache Prompt Ordering (`graph/projector.py`):** Locks `[STATIC PREFIX A: Constitution]` → `[STATIC PREFIX B: Prompt + Locked Facts/Invariants]` → `[DYNAMIC SUFFIX: Role + Scoped SCADG Brief]`, sustaining **~70%–85% KV-cache reuse** across waves.

### 3. Two-Stage Verification, Hardened Numeric Matcher & Bounded Rework
- **Dedicated Numeric Normalizer (`numeric.py`, 876 lines) + Stage 3A Deterministic Gate (`agents/det_gate.py`):** **Zero LLM calls.** Extracts and normalizes numbers, currencies, units, scale suffixes (`1.2M` ↔ `1,200,000`, `14%` ↔ `0.14`), word-numbers, and URLs; replays `COMPUTED` sandbox scripts and evaluates `@K#` constraints via batched isolated execution; checks entity-metric collisions and `<think>` hesitation traces while safely exempting structural IDs (`Phase 1`, `HTTP 503`, `ISO 27001`), small noun counts (`<= 12`), and half-ULP display rounding.
- **Stage 3B — Three Context-Blind MARCH Auditors (`agents/auditors.py`):** Strip author identity and persuasive narrative framing before auditing:
  1. **Source & Numeric Auditor:** Verifies strict entailment against cited `@P#` / `@E#` spans.
  2. **Cross-Step Contradiction Auditor (Python/Z3-Backed):** Detects cross-specialist numeric/policy conflicts and proves infeasibility (`unsat`) in the sandbox.
  3. **Epistemic Falsifier:** Runs trace inversion + prompt-free 3-sample closed-book consistency probing (**EVSE**) on top-K `PARAMETRIC_PROPOSED` claims.
- **Bounded Convergence (`scheduler/loop_control.py`):** Concrete defect tickets citing node IDs + required fixes; monotonic defect latch with best-so-far rollback; `R_max = 2` retries per node; separate ATMS cascade cap `C_max = 2`; **Conformal Back-Off** safety net guaranteeing zero infinite loops.

### 4. Offline-First Hardened Tool Plane (`tools/`)
- **Path-Jailed Workspace Tools (`tools/workspace.py`):** Strict `Path.resolve()` containment under `--workspace-root` or per-call `workspace_path`, SHA-256 read hashes, non-overlapping file ownership globs, staged edits audited before disk write, per-workspace mutex atomic apply (with CAS/UTF-8 guards), and `rollback_patches(run_id)`.
- **Isolated Python / SymPy / Z3 Sandbox (`tools/sandbox.py`):** Short-lived `sys.executable -I` subprocess with empty `env={}` (zero API-key exposure), lazy `sympy`/`z3` imports (never loaded in the host MCP process), blocked networking/subprocess/ctypes primitives, `15s` timeout, RSS/VMem caps, read-only workspace mounts, and `execute_batch(...)`.
- **Opt-In Web Search (`tools/web_search.py`):** Disabled by default (`COC_ENABLE_WEB_SEARCH=false`); supports `duckduckgo`, `searxng`, `tavily`, and `brave` with DNS pinning and SHA-256 hashed quote records.

---

## 60-Second Quickstart

### Prerequisites
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **Python 3.11–3.13** (pinned to `3.12` via `.python-version`; `uv` provisions automatically)

### 1. Clone & Sync Environment
```bash
git clone https://github.com/meerpi/Seed_Hackathon_Ari_kab_tej.git
cd Seed_Hackathon_Ari_kab_tej
uv sync --frozen
```

### 2. Verify Everything Offline (Zero API Keys Required)
```bash
# Run the deterministic 4-case adversarial fault-injection suite (100% offline)
uv run python -m chain_of_command.cli eval --fault-injection

# Run architectural boundary contracts, static type checking, lint, and tests
uv run lint-imports
uv run basedpyright
uv run ruff check .
uv run pytest -v
```

### 3. Launch the Live Observatory Web UI & MCP Server
```bash
# Unified daemon: Streamable HTTP MCP (:8000/mcp) + Live Observatory UI (:8765)
uv run coc serve --transport http --host 127.0.0.1 --port 8000 --ui-port 8765

# Or launch standalone Observatory UI only
uv run coc ui --host 127.0.0.1 --port 8765
```
Open **`http://127.0.0.1:8765`** in your browser to explore the Landing Overview, Workbench, Runs, Forensic SCADG Graph, Blind A/B Gate, Analytics, and Docs.

### 4. Run Your First Live Multi-Agent Task
```bash
# Frontier cloud example (Gemini / OpenAI / Anthropic / OpenRouter / NVIDIA NIM)
export GEMINI_API_KEY="your-key-here"
uv run coc run "Plan a phased migration of a 3-service app under a $50,000 budget cap..."

# Local 100% offline Ollama example (auto-detects low_mem profile)
export OLLAMA_HOST="http://127.0.0.1:11434"
uv run coc run --provider ollama --model qwen2.5:7b-instruct "Analyze this architecture tradeoff..."
```

### 5. One-Command Docker Deployment
```bash
docker compose up --build
```
- **Streamable HTTP MCP endpoint:** `http://localhost:8000/mcp`
- **Live Observatory Web UI:** `http://localhost:8765`

---

## CLI Reference (`coc`)

All subcommands accept shared runtime flags: `--provider`, `--model`, `--base-url`, `--profile {low_mem,slm,standard}`, `--web-search`, `--workspace-root <dir>`, and `--data-dir <dir>` (default `.coc`).

| Command | Purpose & Key Flags | Example |
|---|---|---|
| **`coc serve`** | Start MCP server over `stdio` or `http`/`streamable-http` (`--host`, `--port 8000`, `--ui-port 8765`, `--stateless`/`--no-stateless`, `--allowed-host`, `--auth-token`) | `uv run coc serve --transport http --port 8000 --ui-port 8765` |
| **`coc ui`** | Start the Live Observatory Web UI (`--host 127.0.0.1`, `--port 8765`, `--allowed-host`) with live launch/cancel controls | `uv run coc ui --port 8765` |
| **`coc run "<prompt>"`** | Run a task directly (`--baseline` for fair single-agent baseline, `--apply-patches`/`--no-apply-patches`, `--json`) | `uv run coc run --json --profile standard "Compare..."` |
| **`coc eval`** | Run `--fault-injection` (offline 4-trap suite) and/or `--worlds` (5-world benchmark; `--world <id>`, `--goliath-model`, `--judge-model`, `--output-dir`, `--json`) | `uv run python -m chain_of_command.cli eval --worlds --world world3_outage` |

---

## MCP Server & 4-Layer Universal BYOK

Chain of Command implements **MCP 2.x** (`stdio` and stateless `Streamable HTTP` at `/mcp`) compatible across protocol versions `2025-03-26`, `2025-11-25`, and `2026-07-28`, with live progress heartbeats and zero reliance on deprecated callbacks.

### Exposed MCP Tools (9) & Resources (6)

<table>
  <tr>
    <td width="56%" valign="top">
      <b>9 MCP Tools</b>
      <ul>
        <li><code>solve_task</code> — Full verified multi-agent run with progress heartbeats (<code>blind_output=true</code> for single-voice prose)</li>
        <li><code>start_task</code> — Launch async SQLite-backed run &amp; return <code>run_id</code></li>
        <li><code>get_task_status</code> — Poll state, progress (<code>0.0–1.0</code>), phase &amp; token telemetry</li>
        <li><code>get_task_result</code> — Await completion &amp; fetch final verified answer</li>
        <li><code>cancel_task</code> — Cooperatively cancel an active run</li>
        <li><code>rollback_patches</code> — Atomically restore pre-edit workspace backups</li>
        <li><code>configure_model</code> — Zero-restart runtime BYOK provider/model switch</li>
        <li><code>run_baseline</code> — Fair unhandicapped same-model <code>SingleAgentBaseline</code></li>
        <li><code>compare_runs</code> — Identical deterministic prose audit + blind A/B judge</li>
      </ul>
    </td>
    <td width="44%" valign="top">
      <b>6 MCP Resources</b>
      <ul>
        <li><code>chain://runs</code> — Recorded team &amp; baseline runs index</li>
        <li><code>chain://runs/{run_id}/summary</code> — Status, counts &amp; final verdict</li>
        <li><code>chain://runs/{run_id}/graph</code> — Full <code>SCADG</code> GraphSnapshot JSON</li>
        <li><code>chain://runs/{run_id}/messages</code> — Chronological P2P mailbox envelopes</li>
        <li><code>chain://runs/{run_id}/audit</code> — Stage 3A/3B rejection tickets &amp; back-off events</li>
        <li><code>chain://runs/{run_id}/patches</code> — Staged/applied diffs &amp; rollback backups</li>
      </ul>
    </td>
  </tr>
</table>

### 4-Layer Universal BYOK Precedence (`src/chain_of_command/config.py`)

1. **Per-request HTTP Headers / MCP `_meta`:** `X-LLM-Provider`, `X-LLM-Model`, `X-LLM-API-Key`, `X-LLM-Base-URL`, `X-LLM-Profile`, `X-COC-Web-Search`, `X-COC-Workspace-Root`
2. **Per-call tool arguments:** `provider`, `model_override`, `base_url`, `profile`, `enable_web_search`, `workspace_path`, `apply_patches`
3. **Runtime stored overrides:** dynamic switching via `configure_model(...)` without restarting
4. **Environment / `.env` defaults:** `COC_LLM_*`, `COC_PROFILE`, `COC_HTTP_AUTH_TOKEN`, plus `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`

<details>
<summary><b>Copy-Paste MCP Client Configurations (Streamable HTTP &amp; Local Stdio)</b></summary>

#### Streamable HTTP (`/mcp`) with Per-Request BYOK Headers
```json
{
  "mcpServers": {
    "chain-of-command": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer OPTIONAL_COC_HTTP_AUTH_TOKEN",
        "X-LLM-Provider": "openai",
        "X-LLM-Model": "gpt-4.1-mini",
        "X-LLM-API-Key": "YOUR_API_KEY"
      }
    }
  }
}
```

#### Local Stdio (Claude Desktop / Cursor / Windsurf / IDE)
```json
{
  "mcpServers": {
    "chain-of-command": {
      "command": "uv",
      "args": [
        "--directory", "/path/to/Seed_Hackathon_Ari_kab_tej",
        "run", "coc", "serve",
        "--transport", "stdio",
        "--ui-port", "8765"
      ],
      "env": {
        "GEMINI_API_KEY": "your-api-key"
      }
    }
  }
}
```

</details>

---

## Hardware-Adaptive Profiles & David vs. Goliath

`detect_profile()` automatically adapts concurrency, token budgets, audit batching, and sandbox memory limits based on the active endpoint and model (supports OpenAI, Anthropic, Gemini 3.x/4 `thinkingLevel`, OpenRouter, NVIDIA NIM, Ollama, vLLM, and SGLang):

| Parameter | `low_mem` (4–6 GB Localhost) | `slm` (`DAVID_SLM` — Colab / Open Weights) | `standard` (Frontier Cloud APIs) |
|---|---|---|---|
| **Auto-Detect Trigger** | Localhost (`127.0.0.1`, `localhost`, `:11434`, `ollama`) | `trycloudflare.com`, `vllm`/`sglang`, or open-weight models (`qwen`, `llama`, `phi`, `gemma`, `mistral`, `deepseek`, `gpt-oss`) | Frontier cloud APIs (`gpt-4/5`, `claude-*`, `gemini-*`, `o1/o3/o4`) |
| **LLM Concurrency** | `1` (zero VRAM KV multiplication) | `6` (continuous batching + APC) | `6` |
| **Dynamic Suffix Budget** | `700` tokens | `900` tokens | `1,200` tokens |
| **Stage 3A Deterministic Gate** | 100% Full | 100% Full | 100% Full |
| **Stage 3B Blind Audit** | Merged 1-call audit per specialist | 3 separate orthogonal auditors | 3 separate orthogonal auditors |
| **MAKER Micro-Voting** | Off | **On** (high-leverage gates) | Off |
| **Budget Governor Cap** | `28` calls / `180s` | `80` calls / `300s` | `80` calls / `300s` |
| **Sandbox RSS / VMem Cap** | `256 MB` / `1,536 MB` | `512 MB` / `2,048 MB` | `512 MB` / `2,048 MB` |

> **One-Click Colab Pro Server:** Open [`notebooks/colab_vllm_server.ipynb`](notebooks/colab_vllm_server.ipynb) (L4 / A100 / H100) to serve `qwen3-8b`, `qwen3-14b`, `qwen2.5-7b`, `phi-4`, `gemma-3-12b`, or `gpt-oss-20b` via `vllm` + `--enable-prefix-caching` behind a `cloudflared` tunnel, and paste the printed `/v1` URL into `configure_model(...)` or `--base-url`.

---

## Verification, Fault-Injection & 5-World Benchmarks

### Offline Adversarial Fault-Injection Suite (`4/4` Traps Caught)
Run `uv run python -m chain_of_command.cli eval --fault-injection` to verify deterministic detection and bounded convergence with zero API keys:
```text
Fault Injection: 4/4 caught | unsupported_leaked=0 | contradictions_leaked=0 | infinite_loops=0
```
1. **Trap 1 — Unsourced Figures & Fabricated Citations:** Caught deterministically by Stage 3A before prose synthesis.
2. **Trap 2 — Cross-Branch Contradictions:** Caught by entity-metric collision index & Z3 cross-step contradiction checks.
3. **Trap 3 — Silent Arithmetic Errors:** Caught by isolated sandbox script replay & `@K#` constraint verification.
4. **Trap 4 — Unanswerable External Factual Traps:** Resolved cleanly into `KNOWLEDGE_GAP` via Conformal Back-Off with zero infinite rework loops.

### 5-World Blind Evaluation Benchmark (`eval/worlds/prompts.json`)
Each world runs in an isolated temporary clone of its workspace fixtures so Team and Single-Agent Baseline are scored symmetrically with zero shared state:

| World ID | Domain | Isolated Workspace Fixtures |
|---|---|---|
| `world1_clinical` | Biostatistics & Adaptive Phase IIb Clinical Trial Protocol | — |
| `world2_municipal` | Public Finance & Municipal Budget Governance | — |
| `world3_outage` | Distributed Systems Cascade Outage Root-Cause & Remediation | `incident.log`, `cluster_config.json`, `runbook.md` |
| `world4_contract` | Cross-Border Regulatory Compliance & Vendor Audit | `vendor_agreement.md`, `policy_rules.json` |
| `world5_supply_chain` | Operations Research & Multi-Depot Cold-Chain Optimization | — |

### Enforced CI & Architectural Contracts (`.github/workflows/ci.yml`)
Every commit is verified across 5 automated gates — including **4 `import-linter` contracts** across **88 files / 330 dependencies** (forbidding host-process `sympy`/`z3` imports, protecting the frozen spine, isolating the read-only Observatory layer, and isolating the `tools/` sandbox layer):
```bash
uv run ruff check .         # All checks passed
uv run ruff format --check .
uv run basedpyright         # 0 errors, 0 warnings, 0 notes
uv run lint-imports         # Contracts: 4 kept, 0 broken
uv run pytest -v            # 178 unit, integration, MCP & Observatory tests
```

---

## Repository Layout

```text
Seed_Hackathon_Ari_kab_tej/
├── src/chain_of_command/
│   ├── cli.py                 # `coc` CLI: serve, ui, run, eval + Observatory run controller
│   ├── config.py              # Frozen 4-layer BYOK resolver & low_mem/slm/standard profiles
│   ├── contracts.py           # Frozen @runtime_checkable cross-lane Protocols
│   ├── numeric.py             # Dedicated 876-line numeric/unit/scale/half-ULP normalizer & matcher
│   ├── llm/                   # Unified async httpx BYOK client, NVIDIA NIM JSON repair, MAKER voting
│   ├── graph/                 # StrictModel SCADG schemas, SQLite WAL RunStore, OCC/ATMS, prefix projector
│   ├── messaging/             # Priority async actor mailboxes, hop TTL, pair budgets, cycle check
│   ├── tools/                 # Path-jailed workspace + atomic patch/rollback, Python/SymPy/Z3 sandbox, opt-in web
│   ├── agents/                # Constitution, Lead, Specialist, Stage 3A det_gate, Stage 3B blind auditors, Synthesizer, Baseline
│   ├── scheduler/             # Async DAG scheduler, monotonic loop_control + Conformal Back-Off, budget governor, orchestrator
│   ├── mcp_server/            # FastMCP server (9 tools, 6 resources, stdio + Streamable HTTP + BYOK ASGI middleware)
│   ├── observatory/           # Isolated read-only Starlette/SSE backend + Studio Light multi-page Observatory UI
│   └── eval/                  # Symmetric post-hoc prose analyzer & randomized blind A/B comparator
├── eval/                      # 4-case fault-injection suite + 5-world benchmark prompts & isolated fixtures
├── notebooks/                 # One-click Colab Pro vLLM + APC + cloudflared notebook
├── tests/                     # 178 unit, integration, contract, MCP protocol, and Observatory tests
├── docs/                      # Architecture assets, System Design Spec, 13-Task Plan, Team Workflow
└── Dockerfile & docker-compose.yml
```

---

## Team & 3-Lane Ownership — The Warriors (TEAM 30)

| Lane | Owner | Scope |
|---|---|---|
| **Lane 1** | **Aritra Mahanty (`@meerpi`)** | Frozen Spine (`config.py`, `contracts.py`, `graph/models.py`), `llm/`, `graph/`, `messaging/`, `agents/{lead,specialist,synthesizer}.py`, `scheduler/{dag,orchestrator}.py` |
| **Lane 2** | **Kabir Roy (`@Kabirroy12345`)** | `tools/` (workspace, sandbox, opt-in web), `numeric.py`, `agents/{constitution,det_gate,auditors}.py`, `scheduler/{loop_control,budget}.py` |
| **Lane 3** | **Tejas Ranjeet** | `agents/baseline.py`, `eval/`, `src/chain_of_command/{eval,mcp_server,observatory}/`, `cli.py`, `notebooks/` |

### Key Project Documents
- **Submission Abstract:** [abstract.md](abstract.md) ([PDF](abstract.pdf))
- **System Design Specification:** [docs/superpowers/specs/2026-11-24-chain-of-command-design.md](docs/superpowers/specs/2026-11-24-chain-of-command-design.md)
- **Implementation Plan (13 Tasks):** [docs/superpowers/plans/2026-12-01-chain-of-command.md](docs/superpowers/plans/2026-12-01-chain-of-command.md)
- **Product & Design Specs:** [PRODUCT.md](PRODUCT.md) · [DESIGN.md](DESIGN.md)
- **Teammate Workflow & Guardrails:** [TEAMMATES_README.md](TEAMMATES_README.md) · [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) · [AGENTS.md](AGENTS.md)

---

<div align="center">
  <sub>Built with precision for <b>SEED Hackathon 2026 — Brief 02: Chain of Command</b> · Offline-First · Zero Topic Hardcoding · Every Claim Proven</sub>
</div>
