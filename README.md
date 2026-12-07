# Chain of Command (`coc`)

**Coordinated Multi-Agent Teams with Shared State, Deterministic + Blind Verification Loops, and Live Observatory UI over MCP**

*SEED Hackathon 2026 — The Age of Autonomy (Brief 02: Chain of Command)*

[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![MCP 2.x](https://img.shields.io/badge/MCP-stdio%20%2B%20Streamable%20HTTP-0f766e.svg)](src/chain_of_command/mcp_server/server.py)
[![Offline-First](https://img.shields.io/badge/mode-offline--first-1e293b.svg)](src/chain_of_command/config.py)
[![Zero Topic Hardcoding](https://img.shields.io/badge/domains-zero%20topic%20hardcoding-7c3aed.svg)](src/chain_of_command/agents/constitution.py)

> **New teammates (Kabir and Tejas):** Read [TEAMMATES_README.md](TEAMMATES_README.md) first for setup steps, branch rules, lane ownership, and AI coding guardrails.

Chain of Command (`chain-of-command` / `coc`) is an **offline-first, topic-free, model-agnostic multi-agent runtime** exposed over the **Model Context Protocol (MCP)**. Instead of passing long chat transcripts between agents, a **Lead Architect** dynamically compiles prompt-specific specialists around a shared SQLite **Signed Claim-Assumption-Decision Graph (`SCADG`)**, forces every number and claim through a **pure-Python deterministic code gate (`Stage 3A`)** and **three context-blind AI auditors (`Stage 3B`)** with bounded rework (`ATMS` + `Conformal Back-Off`), and synthesizes a single-voice verified answer — paired with a real-time **Observatory Web UI** and **symmetric blind A/B evaluation**.

---

## Table of Contents

- [Why Chain of Command?](#why-chain-of-command)
- [System Architecture](#system-architecture)
- [Core Subsystems](#core-subsystems)
- [Quickstart](#quickstart)
- [CLI Reference (`coc`)](#cli-reference-coc)
- [MCP Server & 4-Layer Universal BYOK](#mcp-server--4-layer-universal-byok)
- [Hardware-Adaptive Execution Profiles](#hardware-adaptive-execution-profiles)
- [David vs. Goliath on Google Colab Pro](#david-vs-goliath-on-google-colab-pro)
- [Live Observatory Web UI](#live-observatory-web-ui)
- [Verification, Fault-Injection & 5-World Benchmarks](#verification-fault-injection--5-world-benchmarks)
- [Repository Layout & Architecture Guardrails](#repository-layout--architecture-guardrails)
- [Key Documents & Team Ownership](#key-documents--team-ownership)

---

## Why Chain of Command?

A single LLM working through a large, multi-sided task operates inside one attention window — dropping earlier constraints, silently contradicting itself across sections, and inventing missing facts in the same confident tone used for verified evidence. Naive multi-agent frameworks fail 41%–86.7% of the time (Cemri et al., 2025) by repeating that context decay over chat logs and letting peers rubber-stamp each other's errors.

| Failure Mode | Why Single Agents & Naive Swarms Fail | How Chain of Command Solves It |
|---|---|---|
| **Decision Drift** | One context window forgets earlier constraints; passing full chat histories between agents repeats decay. | Shared typed **SQLite `SCADG`** locks immutable prompt facts and constraints upfront; each specialist receives only a tight **700–1,200 token** scoped brief. |
| **Negative Multi-Agent Scaling** | Splitting tightly sequential reasoning hurts quality by up to **-70%** (Kim et al., 2025/2026). | **Adaptive Decomposability Gate** parallelizes only loosely coupled DAG branches (+80.8% regime) while keeping sequential chains unified. |
| **Math Slips & Rubber-Stamping** | Verbal self-review fails without external feedback (Kamoi et al., 2024) and peers accept persuasive wrong drafts. | **Stage 3A** deterministic Python/SymPy/Z3 code gate (0 LLM calls) + **Stage 3B** 3 context-blind auditors stripped of author identity and persuasive prose. |
| **Unmarked Hallucinations** | Missing external facts get filled silently in confident prose. | **Conformal Back-Off** strips unbacked precision, turns needed inputs into explicit `ASSUMPTION` nodes with Python sensitivity checks, or marks explicit `KNOWLEDGE_GAP` nodes. |
| **Small-Model Collapse** | Rigid graph JSON and long transcripts degrade 7B–30B open-weight models. | Flat worker emissions, **Think-Free → Parse-Strict** decoupling, mandatory Python math offloading, **Prefix Caching** (~70–85% KV reuse), and selective **MAKER** micro-voting. |

---

## System Architecture

```mermaid
flowchart TD
    Client["External MCP Assistant (Judge / User)<br/>4-Layer BYOK: Headers · Args · configure_model · Env"]
    MCP["MCP Server (FastMCP)<br/>stdio + Streamable HTTP (/mcp) · Progress · Async Tasks · Resources"]
    Orch["Run Orchestrator<br/>run_id Isolation · Budget Governor"]
    Lead["Lead Architect<br/>Decomposability Gate · Contract Planner · 3-Layer Specialist Compiler"]
    SCADG[("Typed SQLite SCADG + Live ATMS + OCC Store<br/>Prompt Facts · Evidence · Figures · Assumptions · Claims · Decisions · Constraints")]
    UI["Live Observatory Web UI (Optional)<br/>Starlette + SSE (/api/runs/{id}/stream) · 5 Views + Blind A/B"]
    DAG["Event-Driven Async DAG Scheduler<br/>Per-Node Verification Barrier (No Unverified Downstream Reads)"]
    Specs["Parallel Context-Quarantined Specialists (1..N)<br/>Typed P2P Actor Mailboxes (Hop TTL ≤ 2, Pair Caps)"]
    Tools["Offline-First Tool Plane<br/>Path-Jailed Workspace Read/Staged-Edit · Python/SymPy/Z3 Sandbox · Opt-In Web"]
    S3A["Stage 3A: Deterministic Gate (0 LLM Calls)<br/>AST Numbers/Units/URLs · Sandbox Replay · Constraint Eval · Collision Index"]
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

---

## Core Subsystems

### 1. Adaptive Lead Planning & Zero-Topic-Hardcoding Specialists
- **Decomposability Gate (`agents/lead.py`):** Splits independent tracks into concurrent DAG branches while keeping sequential dependencies inside a single specialist.
- **3-Layer Specialist Compilation (`agents/constitution.py`, `agents/lead.py`):**
  1. **Layer 1:** Fixed ~200-token **Epistemic Constitution** (byte-identical across runs).
  2. **Layer 2:** 5 domain-agnostic cognitive **Meta-Skills** (`quantitative_modeler`, `constraint_verifier`, `causal_risk_analyst`, `rule_compliance_mapper`, `tradeoff_architect`).
  3. **Layer 3:** Dynamically compiled per-prompt contract (owned sub-questions, forbidden-overlap list, prompt-derived verification checklist, file-edit globs).

### 2. Typed SQLite `SCADG`, `OCC`, & `ATMS` Lineage
- **7 Typed Records (`graph/models.py`, `graph/scadg.py`):** `PROMPT_FACT (@P#)`, `EVIDENCE (@E#)`, `FIGURE (@F#)` (with normalized entity/metric/unit/denominator/time-scope + `STANDARD_CONSTANT` whitelist), `ASSUMPTION (@A#)`, `CLAIM (@C#)`, `DECISION (@D#)`, and executable Python/SymPy `CONSTRAINT (@K#)`.
- **Per-Node Verification Barrier (`scheduler/dag.py`):** Downstream tasks wait until parents clear Stage 3A + 3B (`VERIFIED` or `BACKED_OFF`), eliminating authority transfer while independent branches run concurrently.
- **Provenance Priority:** Collisions resolve deterministically via `PROMPT_FACT > FILE_VERIFIED / COMPUTED > WEB_VERIFIED > PARAMETRIC_VERIFIED > ASSUMPTION`, escalating equal-tier collisions to adjudication or transparent `CONDITIONAL_ON` branches.
- **Prefix-Cache Prompt Ordering (`graph/projector.py`):** Every LLM call places `[STATIC PREFIX A: Constitution]` → `[STATIC PREFIX B: Prompt + Locked Facts/Invariants]` → `[DYNAMIC SUFFIX: Role + Scoped SCADG Brief]`, preserving ~70%–85% KV-cache reuse across parallel waves.

### 3. Two-Stage Verification, Bounded Rework & Conformal Back-Off
- **Stage 3A — Deterministic Gate (`agents/det_gate.py`):** Zero LLM calls. Extracts and normalizes numbers, units, scale suffixes (`1.2M` ↔ `1,200,000`, `14%` ↔ `0.14`), word-numbers, and URLs; replays `COMPUTED` sandbox outputs and evaluates `CONSTRAINT` assertions via batched subprocess execution; enforces entity-metric collision checks and `<think>` hesitation scanning while exempting structural/standard IDs (`Phase 1`, `HTTP 503`, `ISO 27001`, small noun counts `<= 12`, half-ULP display rounding).
- **Stage 3B — Three Context-Blind MARCH Auditors (`agents/auditors.py`):** Batched per specialist submission with worker identity and persuasive framing stripped:
  1. **Source & Numeric Auditor:** Strict entailment against cited `PROMPT_FACT` / `EVIDENCE` spans.
  2. **Cross-Step Contradiction Auditor (Python/Z3-Backed):** Detects cross-specialist semantic/numeric/policy conflicts and proves infeasibility (`unsat`) in the sandbox.
  3. **Epistemic Falsifier:** Runs trace inversion + prompt-free 3-sample closed-book consistency probing (**EVSE**) on top-K `PARAMETRIC_PROPOSED` claims.
- **Bounded Convergence (`scheduler/loop_control.py`):** Concrete defect tickets only; monotonic defect tracking with best-so-far rollback; `R_max = 2` retries per node; separate global ATMS cascade cap `C_max = 2`; **Conformal Back-Off** (capped at 1 Stage-3A-rechecked micro-call + pure-Python safety net).

### 4. Offline-First Tool Plane (`tools/`)
- **Workspace Tools (`tools/workspace.py`):** Strict `Path.resolve()` path-jailing under `--workspace-root` (or per-call `workspace_path`; disabled if neither is set), SHA-256 hashed read evidence, non-overlapping file ownership globs, staged edits audited before commit, per-workspace mutex atomic apply, and `rollback_patches(run_id)`.
- **Hardened Python / SymPy / Z3 Sandbox (`tools/sandbox.py`):** Short-lived `sys.executable -I` subprocess with stripped `env={}` (zero API-key leakage), lazy `sympy`/`z3` imports (never loaded in the host MCP process), blocked networking/subprocess/ctypes primitives, `15s` wall-clock timeout, RSS + CPU limits, and `execute_batch(...)`.
- **Opt-In Web Search (`tools/web_search.py`):** Disabled by default (`COC_ENABLE_WEB_SEARCH=false`); pluggable providers (`duckduckgo`, `searxng`, `tavily`, `brave`) recording immutable URL/timestamp/SHA-256/quote `EVIDENCE` nodes.

---

## Quickstart

### Prerequisites
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **Python 3.11–3.13** (pinned to `3.12` via `.python-version`; `uv` provisions it automatically)

### 1. Clone & Sync Environment

```bash
git clone https://github.com/meerpi/Seed_Hackathon_Ari_kab_tej.git
cd Seed_Hackathon_Ari_kab_tej
uv sync --frozen
```

### 2. Verify Installation Offline (Zero API Keys Needed)

```bash
# Inspect CLI options
uv run coc --help

# Run the deterministic 4-case adversarial fault-injection suite (100% offline)
# Note: `eval/` lives at repo root, so invoke via `python -m` (or set PYTHONPATH=.)
uv run python -m chain_of_command.cli eval --fault-injection

# Run the full unit, integration, and MCP protocol test suite
uv run pytest -v
```

### 3. Launch the Live Observatory Web UI

```bash
uv run coc ui --host 127.0.0.1 --port 8765
```

Open **`http://127.0.0.1:8765`** in your browser to inspect runs, browse the interactive SCADG provenance graph, run randomized Blind A/B comparisons, or launch live Team / Baseline / A/B runs directly from the UI.

### 4. Run Your First Live Multi-Agent Task

Set any supported provider key (or point to local Ollama / Colab vLLM):

```bash
# Example: Gemini
export GEMINI_API_KEY="your-key-here"
uv run coc run "Plan a phased migration of a 3-service app under a $50,000 budget cap..."

# Example: Local Ollama (auto-detects low_mem profile)
export OLLAMA_HOST="http://127.0.0.1:11434"
uv run coc run --provider ollama --model qwen2.5:7b-instruct "Analyze this trade-off..."
```

### 5. One-Command Docker Deployment (MCP HTTP + Observatory UI)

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
| **`coc ui`** | Start the Live Observatory Web UI (`--host 127.0.0.1`, `--port 8765`) with live launch/cancel controls | `uv run coc ui --port 8765` |
| **`coc run "<prompt>"`** | Execute a single task directly (`--baseline` for fair single-agent baseline, `--apply-patches`/`--no-apply-patches`, `--json`) | `uv run coc run --json --profile standard "Compare..."` |
| **`coc eval`** | Run `--fault-injection` (offline 4-case trap suite) and/or `--worlds` (5-world benchmark; `--world <id>`, `--goliath-model`, `--judge-model`, `--output-dir`, `--json`). Invoke via `python -m chain_of_command.cli eval` or with `PYTHONPATH=.` | `uv run python -m chain_of_command.cli eval --worlds --judge-provider openai --judge-model gpt-4.1-mini` |

---

## MCP Server & 4-Layer Universal BYOK

Chain of Command implements **MCP 2.x** (`stdio` and stateless `Streamable HTTP` at `/mcp`) compatible across protocol versions `2025-03-26`, `2025-11-25`, and `2026-07-28`, with zero reliance on deprecated `SEP-2577` callbacks.

### Exposed MCP Tools (9)

| Tool | Description |
|---|---|
| `solve_task` | Run the full multi-agent pipeline with live progress heartbeats (`blind_output=true` returns clean single-voice prose). |
| `start_task` | Launch an asynchronous run backed by SQLite and return `run_id` immediately. |
| `get_task_status` | Poll lifecycle state, progress (`0.0–1.0`), active phase, and token/call telemetry for `run_id`. |
| `get_task_result` | Await completion (if active) and retrieve the final verified answer for `run_id`. |
| `cancel_task` | Cancel an in-flight asynchronous run cleanly and persist `CANCELLED` state. |
| `rollback_patches` | Atomically restore pre-edit workspace backups for `run_id` from `RunStore`. |
| `configure_model` | Zero-restart runtime BYOK switch (`provider`, `model`, `api_key`, `base_url`, `profile`, `enable_web_search`). |
| `run_baseline` | Run the unhandicapped `SingleAgentBaseline` using the exact same model and tools. |
| `compare_runs` | Run identical post-hoc deterministic prose auditing (+ optional randomized blind A/B judge) on Team vs. Baseline. |

### Exposed MCP Resources (6)

- `chain://runs` — Index of all recorded team and baseline runs
- `chain://runs/{run_id}/summary` — Status, prompt, node/message/rejection counts, and final answer
- `chain://runs/{run_id}/graph` — Full `SCADG` `GraphSnapshot` JSON
- `chain://runs/{run_id}/messages` — Chronological P2P actor mailbox envelopes
- `chain://runs/{run_id}/audit` — Stage 3A/3B rejection tickets, rework events, and Conformal Back-Off telemetry
- `chain://runs/{run_id}/patches` — Staged/applied workspace patches and pre-edit backups

### 4-Layer Universal BYOK Precedence

Configuration resolves cleanly from highest to lowest precedence (`src/chain_of_command/config.py`):

1. **Per-request MCP `_meta` / HTTP Headers:** `X-LLM-Provider`, `X-LLM-Model`, `X-LLM-API-Key`, `X-LLM-Base-URL`, `X-LLM-Profile`, `X-COC-Web-Search`, `X-COC-Workspace-Root`
2. **Per-call tool arguments:** `provider`, `model_override`, `base_url`, `profile`, `enable_web_search`, `workspace_path`, `apply_patches`
3. **Runtime stored overrides:** set via `configure_model(...)` without restarting the server
4. **Environment variables:** `COC_LLM_PROVIDER`, `COC_LLM_MODEL`, `COC_LLM_BASE_URL`, `COC_LLM_API_KEY`, `COC_PROFILE`, `COC_ENABLE_WEB_SEARCH`, `COC_WEB_SEARCH_PROVIDER`, `COC_WORKSPACE_ROOT`, `COC_DATA_DIR`, `COC_HTTP_AUTH_TOKEN`, plus provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`)

### Supported Providers & Defaults

| Provider | Default Model | Notes |
|---|---|---|
| `openai` | `gpt-4.1-mini` | Frontier cloud API (`OPENAI_API_KEY`) |
| `anthropic` | `claude-sonnet-4-5` | Frontier cloud API (`ANTHROPIC_API_KEY`) |
| `gemini` | `gemini-3.5-flash-lite` | Supports Gemini 3.x/4 `thinkingLevel` (`GEMINI_API_KEY`) |
| `openrouter` | `openai/gpt-4.1-mini` | Multi-model routing (`OPENROUTER_API_KEY`) |
| `ollama` | `qwen2.5:7b-instruct` | Localhost auto-selects `low_mem` profile (`OLLAMA_HOST`) |
| `vllm` / `sglang` | `Qwen/Qwen2.5-7B-Instruct` | Colab / self-hosted OpenAI-compatible; auto-selects `slm` profile |

### Example MCP Client Configuration (`stdio`)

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

### Example Streamable HTTP Server with Optional Bearer Auth

```bash
COC_HTTP_AUTH_TOKEN="judge-secret" \
  uv run coc serve --transport http --host 127.0.0.1 --port 8000 --ui-port 8765
```

Clients connect to `http://127.0.0.1:8000/mcp` and may pass per-request BYOK overrides via `X-LLM-Provider`, `X-LLM-Model`, `X-LLM-API-Key`, and `X-LLM-Base-URL` headers.

---

## Hardware-Adaptive Execution Profiles

`detect_profile()` automatically tunes concurrency, token budgets, audit batching, and sandbox memory caps based on the target endpoint and model (overridable via `--profile` or `COC_PROFILE`):

| Parameter | `low_mem` (4–6 GB VRAM / Localhost) | `slm` (`DAVID_SLM` — Colab / Open Weights) | `standard` (Frontier Cloud APIs) |
|---|---|---|---|
| **Auto-Detect Trigger** | Localhost (`127.0.0.1`, `localhost`, `:11434`, `ollama`) | `trycloudflare.com`, `vllm`/`sglang`, or small open-weight names (`qwen`, `llama`, `phi`, `gemma`, `mistral`, `deepseek`, `gpt-oss`) | Frontier cloud APIs (`gpt-4/5`, `claude-*`, `gemini-*`, `o1/o3/o4`) |
| **LLM Concurrency** | `1` (zero VRAM KV multiplication) | `6` (continuous batching + APC) | `6` |
| **Dynamic Suffix Budget** | `700` tokens | `900` tokens | `1,200` tokens |
| **Max Output (Reasoning / Strict)** | `1,536` / `512` tokens | `2,048` / `512` tokens | `2,560` / `768` tokens |
| **Stage 3A Deterministic Gate** | 100% Full | 100% Full | 100% Full |
| **Stage 3B Blind Audit** | Merged 1-call audit per specialist | 3 separate orthogonal auditors | 3 separate orthogonal auditors |
| **MAKER Micro-Voting** | Off | **On** (high-leverage gates) | Off |
| **Closed-Book EVSE Cap** | Top `K=3` | Top `K=8` | Top `K=8` |
| **P2P `query_peer`** | Auto-disabled (`concurrency == 1`) | Enabled (`4s` wait cap) | Enabled (`4s` wait cap) |
| **Budget Governor Cap** | `28` LLM calls / `180s` | `80` LLM calls / `300s` | `80` LLM calls / `300s` |
| **Sandbox RSS / VMem Cap** | `256 MB` / `1,536 MB` | `512 MB` / `2,048 MB` | `512 MB` / `2,048 MB` |

---

## David vs. Goliath on Google Colab Pro

Open [`notebooks/colab_vllm_server.ipynb`](notebooks/colab_vllm_server.ipynb) on Google Colab Pro (L4 22.5 GB / A100 40–80 GB / H100):

1. Select a preset (`qwen3-8b`, `qwen3-14b`, `qwen2.5-7b`, `phi-4`, `gemma-3-12b`, or `gpt-oss-20b`).
2. Run Cells 1–4 to launch `vllm serve` with `--enable-prefix-caching` (and `--kv-cache-dtype fp8` automatically on 24 GB L4 GPUs) behind a zero-signup `cloudflared` tunnel.
3. Paste the printed `trycloudflare.com/v1` URL directly into MCP `configure_model(...)` or `--base-url` — Chain of Command automatically selects the `slm` profile.

---

## Live Observatory Web UI

Served via `coc ui --port 8765` (with optional `--allowed-host` for shared tunnels) or alongside MCP via `coc serve --ui-port 8765` using Starlette + SSE (`/api/runs/{id}/stream`) and a zero-build-step Studio Light frontend (`observatory/static/`) with bundled offline typography:

- **Public Overview, Docs, Demo & Operator Auth:** Architecture overview, evaluator MCP connection configs, interactive walkthrough page (offline-first lazy video loading), and SQLite-backed operator sign-in (`HttpOnly` session cookies, with 1-click Evaluator access).
- **Workbench:** Prompt bar with instant **Run Verification**, execution mode pills (`Multi-Agent Team`, `Single Agent`, `A/B Race`), collapsible `Model & Options` tray, live SSE 4-stage progress tracker, inline verified markdown answer, and recent runs.
- **Runs & Overview:** 4-step pipeline stepper, mini execution DAG, live event feed, run summary/model cards, and sub-tabs (`Overview`, `Execution`, `SCADG`, `Proofs`, `Logs`).
- **Observatory Forensic Views:** Interactive zoomable **SCADG Provenance SVG Graph** + node inspector + searchable 7-lane proof ledger, **Command DAG Corridors**, **P2P Communications & Event Telemetry**, and **Rework Tickets & Unified Patch Diffs**.
- **Blind A/B Gate:** Randomized anonymized Team vs. Baseline side-by-side grading hiding identities until explicitly revealed.
- **Analytics & MCP Integrations:** KPI cards, SVG outcome donut chart, runtime trend chart, run breakdown table, and copy-paste MCP client snippets.

---

## Verification, Fault-Injection & 5-World Benchmarks

### Adversarial Fault-Injection Suite (Offline)
Run `uv run python -m chain_of_command.cli eval --fault-injection` (or `PYTHONPATH=. uv run coc eval --fault-injection`) to verify deterministic detection and bounded convergence against 4 planted traps:
- Unsourced numeric figures & fabricated citations
- Cross-branch numeric/policy contradictions
- Silent arithmetic errors caught by sandbox replay
- Unanswerable external factual traps handled via `KNOWLEDGE_GAP` without infinite loops

### 5-World Blind Benchmark Suite (`eval/worlds/prompts.json`)
Every run clones workspace fixtures into isolated temporary directories so Team and Baseline never share or mutate files:

| World ID | Domain | Workspace Fixtures |
|---|---|---|
| `world1_clinical` | Biostatistics & Adaptive Phase IIb Clinical Trial Protocol | — |
| `world2_municipal` | Public Finance & Municipal Budget Governance | — |
| `world3_outage` | Distributed Systems Cascade Outage Root-Cause & Remediation | `incident.log`, `cluster_config.json`, `runbook.md` |
| `world4_contract` | Cross-Border Regulatory Compliance & Vendor Audit | `vendor_agreement.md`, `policy_rules.json` |
| `world5_supply_chain` | Operations Research & Multi-Depot Cold-Chain Optimization | — |

Run a single world or the full David-vs-Goliath suite:

```bash
# Same-Model Team vs. Baseline on one world
uv run python -m chain_of_command.cli eval --worlds --world world3_outage --output-dir ./eval_out

# David (Colab vLLM) vs. Goliath (Frontier Baseline) with Blind Judge
uv run python -m chain_of_command.cli eval --worlds \
  --provider vllm --model Qwen/Qwen3-8B --base-url https://<tunnel>.trycloudflare.com/v1 \
  --goliath-provider openai --goliath-model gpt-4.1 \
  --judge-provider anthropic --judge-model claude-sonnet-4-5 \
  --output-dir ./eval_out
```

---

## Repository Layout & Architecture Guardrails

```text
Seed_Hackathon_Ari_kab_tej/
├── src/chain_of_command/
│   ├── cli.py                 # `coc` CLI: serve, ui, run, eval + Observatory run controller
│   ├── config.py              # Frozen 4-layer BYOK resolver & low_mem/slm/standard profiles
│   ├── contracts.py           # Frozen @runtime_checkable cross-lane Protocols
│   ├── llm/                   # Unified async httpx BYOK client, Think-Free->Parse-Strict parser, MAKER voting
│   ├── graph/                 # StrictModel SCADG schemas, SQLite WAL RunStore, OCC/ATMS engine, prefix-cached projector
│   ├── messaging/             # Priority async actor mailboxes, hop TTL, pair budgets, cycle check
│   ├── tools/                 # Path-jailed workspace + atomic patch/rollback, Python/SymPy/Z3 sandbox, opt-in web search
│   ├── agents/                # Constitution, Lead, Specialist, Stage 3A det_gate, Stage 3B blind auditors, Synthesizer, Baseline
│   ├── scheduler/             # Async DAG scheduler, monotonic loop_control + Conformal Back-Off, budget governor, orchestrator
│   ├── mcp_server/            # FastMCP server (9 tools, 6 resources, stdio + Streamable HTTP + BYOK ASGI middleware)
│   ├── observatory/           # Isolated read-only Starlette/SSE backend + vanilla HTML/CSS/ESM 5-view UI
│   └── eval/                  # Symmetric post-hoc prose analyzer & randomized blind A/B comparator
├── eval/                      # 4-case fault-injection suite + 5-world benchmark prompts & isolated fixtures
├── notebooks/                 # One-click Colab Pro vLLM + APC + cloudflared notebook
├── tests/                     # Unit, integration, contract, MCP protocol, and PR-guard test suites
├── Dockerfile & docker-compose.yml
└── docs/                      # System Design Spec, 13-Task Implementation Plan, Team Workflow
```

### Mandatory Verification Checks (CI)

All five checks are enforced locally and in [`.github/workflows/ci.yml`](.github/workflows/ci.yml), including `import-linter` architectural boundaries (zero host-process `sympy`/`z3` imports; isolated read-only `observatory` layer):

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run lint-imports
uv run pytest -v
```

---

## Key Documents & Team Ownership

### Documentation Index
- **Submission Abstract:** [abstract.md](abstract.md) ([PDF](abstract.pdf))
- **System Design Specification:** [docs/superpowers/specs/2026-11-24-chain-of-command-design.md](docs/superpowers/specs/2026-11-24-chain-of-command-design.md)
- **Implementation Plan (13 Tasks):** [docs/superpowers/plans/2026-12-01-chain-of-command.md](docs/superpowers/plans/2026-12-01-chain-of-command.md)
- **Product & Observatory Design Docs:** [PRODUCT.md](PRODUCT.md) · [DESIGN.md](DESIGN.md)
- **Teammate Onboarding & Workflow:** [TEAMMATES_README.md](TEAMMATES_README.md) · [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) · [AGENTS.md](AGENTS.md)

### 3-Lane Ownership Map

| Lane | Owner | Scope |
|---|---|---|
| **Lane 1** | **Ari (`@meerpi`)** | Frozen Spine (`config.py`, `contracts.py`, `graph/models.py`), `llm/`, `graph/`, `messaging/`, `agents/{lead,specialist,synthesizer}.py`, `scheduler/{dag,orchestrator}.py` |
| **Lane 2** | **Kabir** | `tools/` (workspace, sandbox, opt-in web), `agents/{constitution,det_gate,auditors}.py`, `scheduler/{loop_control,budget}.py` |
| **Lane 3** | **Tejas** | `agents/baseline.py`, `eval/`, `src/chain_of_command/{eval,mcp_server,observatory}/`, `cli.py`, `notebooks/` |
