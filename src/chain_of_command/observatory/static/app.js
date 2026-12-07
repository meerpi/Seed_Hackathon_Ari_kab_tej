/* Chain of Command Observatory — Studio Client (Zero-Build ESM) */

const ACTIVE_STATES = new Set([
  "PENDING",
  "PLANNING",
  "RUNNING",
  "AUDITING",
  "SYNTHESIZING",
]);

const LIVE_SSE_EVENTS = [
  "run_queued",
  "run_started",
  "planning_started",
  "plan_compiled",
  "plan_created",
  "task_started",
  "task_completed",
  "task_failed",
  "node_committed",
  "peer_message",
  "audit_rejected",
  "rework_dispatched",
  "rework_triggered",
  "atms_invalidation",
  "patch_staged",
  "patches_applied",
  "patches_rolled_back",
  "synthesis_completed",
  "baseline_tool_call",
  "run_completed",
  "run_failed",
  "run_cancelled",
];

const TERMINAL_SSE_EVENTS = new Set([
  "run_completed",
  "run_failed",
  "run_cancelled",
]);

const state = {
  capabilities: { can_launch: false, can_cancel: false, defaults: {} },
  runs: [],
  gateCodeByRun: new Map(),
  runSearch: "",
  runFilter: "all",
  activeRunId: null,
  page: "landing", // landing | workbench | runs | observatory | compare | mcp | docs
  runTab: "overview", // overview | execution | scadg | proofs | logs
  activeView: "scadg", // scadg | dag | comms | rework | verdict | compare
  detail: null,
  nodeIndex: new Map(),
  adjUpstream: new Map(),
  adjDownstream: new Map(),
  inspectedNodeId: null,
  tracedNodeId: null,
  scadgSearch: "",
  scadgKind: "all",
  scadgStatus: "all",
  scadgZoom: 1,
  scadgFitZoom: 1,
  analyticsRange: "all",
  pendingRedirect: null,
  compareData: null,
  compareRevealed: false,
  compareVote: null,
  sse: null,
  sseTimer: null,
  liveClockTimer: null,
  livePollTimer: null,
  theme: "light",
  promptToggledByRun: new Map(),
  highlightedPatchId: null,
  pendingDeleteRunId: null,
  pendingDeleteTimer: null,
  userMode: "team",
  workbenchRunId: null,
  workbenchMode: "team",
  workbenchPromptDraft: "",
  workbenchComparePair: null,
};

const $ = (id) => document.getElementById(id);

/* ---------- Safe Escaping & Formatting Utilities ---------- */
function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function isRunActive(runState) {
  return ACTIVE_STATES.has(String(runState || "").toUpperCase());
}

function formatLatency(sec) {
  const n = Number(sec || 0);
  if (!Number.isFinite(n) || n <= 0) return "--";
  if (n < 60) return `${n.toFixed(1)}s`;
  const totalSec = Math.round(n);
  const m = Math.floor(totalSec / 60);
  const rem = String(totalSec % 60).padStart(2, "0");
  return `${m}m ${rem}s`;
}

function formatClockDuration(sec) {
  const n = Math.max(0, Math.round(Number(sec || 0)));
  if (!Number.isFinite(n) || n <= 0) return "00:00:00";
  const h = String(Math.floor(n / 3600)).padStart(2, "0");
  const m = String(Math.floor((n % 3600) / 60)).padStart(2, "0");
  const s = String(n % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function formatRelativeTime(isoStr) {
  if (!isoStr) return "--";
  const ts = Date.parse(isoStr);
  if (Number.isNaN(ts)) return "--";
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return `${Math.floor(diffHr / 24)}d ago`;
}

function formatCallCount(n) {
  const num = Number(n ?? 0);
  if (!Number.isFinite(num)) return "0 calls";
  return `${formatNumber(num)} ${num === 1 ? "call" : "calls"}`;
}

function formatMetricWithUnit(metric, unit) {
  const m = String(metric || "").trim();
  const u = String(unit || "").trim();
  if (!m && !u) return "--";
  if (!u) return m;
  if (!m) return u;
  return m.toLowerCase() === u.toLowerCase() ? m : `${m} (${u})`;
}

function formatFigureChipLabel(f) {
  const raw = String(f?.raw_text || f?.value || "").trim();
  const metric = String(f?.metric || "").trim();
  if (!metric) return raw;
  const rawLower = raw.toLowerCase();
  const metricLower = metric.toLowerCase();
  if (rawLower.endsWith(` ${metricLower}`) || rawLower === metricLower) return raw;
  return `${raw} ${metric}`.trim();
}

function shortenRunTitle(promptText, fallbackId, maxChars = 96) {
  const clean = String(promptText || "").replace(/\s+/g, " ").trim();
  if (!clean) return fallbackId;
  return clean.length > maxChars ? `${clean.slice(0, maxChars - 1).trimEnd()}…` : clean;
}

function formatNumber(n) {
  const num = Number(n ?? 0);
  return Number.isFinite(num) ? num.toLocaleString("en-US") : "0";
}

function formatShortTime(isoStr) {
  if (!isoStr) return "--:--:--";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr).slice(11, 19) || "--:--:--";
  return d.toTimeString().slice(0, 8);
}

function showToast(message) {
  const region = $("toast-region");
  if (!region) return;
  const el = document.createElement("div");
  el.className = "toast-item";
  el.textContent = message;
  region.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 3600);
}

function assignGateCodes(runs) {
  const map = new Map();
  let tIdx = 1;
  let bIdx = 1;
  let fIdx = 1;
  for (const run of runs) {
    const rid = String(run.run_id || "");
    const rtype = String(run.run_type || "team").toLowerCase();
    if (rid.toLowerCase().startsWith("fault")) {
      map.set(rid, `F${String(fIdx++).padStart(2, "0")}`);
    } else if (rtype === "baseline") {
      map.set(rid, `B${String(bIdx++).padStart(2, "0")}`);
    } else {
      map.set(rid, `T${String(tIdx++).padStart(2, "0")}`);
    }
  }
  state.gateCodeByRun = map;
}

function isFaultRunId(runId) {
  return String(runId || "").toLowerCase().startsWith("fault");
}

function isBaselineRunType(runType) {
  return String(runType || "").toLowerCase() === "baseline";
}

function statusTone(runState, runType = "", runId = "") {
  const s = String(runState || "").toUpperCase();
  if (s === "COMPLETED" || s === "VERIFIED") {
    if (isFaultRunId(runId)) return "warn";
    if (isBaselineRunType(runType)) return "live";
    return "verified";
  }
  if (s === "FAILED" || s === "REJECTED" || s === "DISPUTED") return "fault";
  if (ACTIVE_STATES.has(s)) return "live";
  if (s === "CANCELLED" || s === "REWORK" || s === "BACKED_OFF" || s === "STALE") return "warn";
  return "muted";
}

function friendlyRunLabel(runState, runType = "", runId = "") {
  const s = String(runState || "").toUpperCase();
  if (s === "COMPLETED" || s === "VERIFIED") {
    if (isFaultRunId(runId)) return "Drill Caught";
    if (isBaselineRunType(runType)) return "Baseline";
    return "Verified";
  }
  if (s === "FAILED") return "Failed";
  if (s === "CANCELLED") return "Cancelled";
  if (s === "BACKED_OFF") return "Backed Off";
  if (s === "REJECTED") return "Rejected";
  if (s === "SUPERSEDED") return "Superseded";
  if (s === "PROPOSED") return "Proposed";
  if (s === "STALE") return "Stale";
  if (isRunActive(s)) return "Running";
  return s || "Unknown";
}

function badgeClassForStatus(statusVal, runType = "", runId = "") {
  const tone = statusTone(statusVal, runType, runId);
  if (tone === "verified") return "badge badge-verified";
  if (tone === "fault") return "badge badge-fault";
  if (tone === "live") return "badge badge-live";
  if (tone === "warn") return "badge badge-warn";
  return "badge";
}

const PUBLIC_PAGES = new Set(["landing", "demo", "docs", "auth"]);

function syncUrlState() {
  const url = new URL(window.location.href);
  if (state.page && state.page !== "landing") url.searchParams.set("page", state.page);
  else url.searchParams.delete("page");
  const isPublic = PUBLIC_PAGES.has(state.page);
  if (!isPublic && state.activeRunId) url.searchParams.set("run", state.activeRunId);
  else url.searchParams.delete("run");
  if (state.page === "runs" && state.runTab !== "overview") {
    url.searchParams.set("rtab", state.runTab);
  } else {
    url.searchParams.delete("rtab");
  }
  if (state.page === "observatory" && state.activeView) {
    url.searchParams.set("tab", state.activeView);
  } else {
    url.searchParams.delete("tab");
  }
  if (!isPublic && state.inspectedNodeId) url.searchParams.set("node", state.inspectedNodeId);
  else url.searchParams.delete("node");
  url.searchParams.delete("panel");
  window.history.replaceState({}, "", url.toString());
}

/* ---------- Safe Zero-Dependency Markdown Renderer ---------- */
function linkCitations(escapedHtml, nodeIndex) {
  if (!nodeIndex || nodeIndex.size === 0) return escapedHtml;
  return escapedHtml.replace(
    /(?<![A-Za-z0-9_])(\[)?@([PEFACDK](?:_[A-Za-z0-9_]+|[0-9][A-Za-z0-9_\-]*))(\])?/g,
    (match, _l, id) => {
      if (!nodeIndex.has(id)) return match;
      const safeId = escapeHtml(id);
      return `<button type="button" class="cite-chip" data-cite-id="${safeId}" title="Inspect @${safeId}">@${safeId}</button>`;
    },
  );
}

function formatMathExpr(escapedTex) {
  let s = String(escapedTex || "").trim();
  for (let pass = 0; pass < 3; pass += 1) {
    s = s.replace(/\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}/g, "$1");
  }
  s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, "($1) / ($2)");
  s = s
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\ge/g, "≥")
    .replace(/\\le/g, "≤")
    .replace(/\\approx/g, "≈")
    .replace(/\\neq/g, "≠");
  s = s.replace(/_\{([^{}]*)\}/g, "<sub>$1</sub>").replace(/\^\{([^{}]*)\}/g, "<sup>$1</sup>");
  return s.replace(/[{}]/g, "");
}

function renderInlineMd(escapedLine, nodeIndex) {
  const tokens = [];
  const stash = (html) => {
    const idx = tokens.length;
    tokens.push(html);
    return `%%INLINETOK_${idx}%%`;
  };
  let text = escapedLine.replace(/`([^`]+)`/g, (_m, inner) => {
    const trimmed = String(inner || "").trim();
    const citeMatch = trimmed.match(/^@([PEFACDK](?:_[A-Za-z0-9_]+|[0-9][A-Za-z0-9_\-]*))$/);
    if (citeMatch && nodeIndex && nodeIndex.has(citeMatch[1])) {
      const safeId = escapeHtml(citeMatch[1]);
      return stash(
        `<button type="button" class="cite-chip" data-cite-id="${safeId}" title="Inspect @${safeId}">@${safeId}</button>`,
      );
    }
    return stash(`<code>${inner}</code>`);
  });
  text = text.replace(
    /(\.\s*)?\[SOURCE_VERIFIED:\s*([^\]]+)\]/gi,
    (_m, dotPart, innerIds) => {
      const ids = String(innerIds || "")
        .split(/[,;\s]+/)
        .map((x) => x.trim().replace(/^@/, ""))
        .filter((x) => /^[PEFACDK](?:_[A-Za-z0-9_]+|[0-9][A-Za-z0-9_\-]*)$/.test(x));
      const chips = ids
        .map((id) => {
          const safeId = escapeHtml(id);
          return nodeIndex && nodeIndex.has(id)
            ? `<button type="button" class="cite-chip" data-cite-id="${safeId}" title="Inspect @${safeId}">@${safeId}</button>`
            : `<span class="cite-chip">@${safeId}</span>`;
        })
        .join("");
      const dot = dotPart ? "." : "";
      if (chips) {
        return stash(
          `${dot} <span class="prov-cite-wrap" title="Grounded source provenance"><span class="prov-check-dot" aria-hidden="true">✓</span>${chips}</span>`,
        );
      }
      return dot;
    },
  );
  text = text.replace(/\[KNOWLEDGE_GAP\]/gi, () =>
    stash('<span class="badge badge-warn">Knowledge Gap</span>'),
  );
  text = text.replace(/\(\s+(@[PEFACDK](?:_[A-Za-z0-9_]+|[0-9][A-Za-z0-9_\-]*))\s+\)/g, "($1)");
  text = text.replace(/\$\$([^$\n]+?)\$\$/g, (_m, expr) =>
    stash(`<span class="math-inline">${formatMathExpr(expr)}</span>`),
  );
  text = text.replace(
    /\$(?!\s)(?!\d[\d,.]*[KMBTkmbt]?(?:\s|\$|\/|\*\*|\)|,|;|:))((?:(?!%%INLINETOK_)[^$\n])*?[\\_^{}=](?:(?!%%INLINETOK_)[^$\n])*?)(?<!\s)\$/g,
    (_m, expr) => stash(`<span class="math-inline">${formatMathExpr(expr)}</span>`),
  );
  text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_m, label, url) =>
    stash(`<a class="md-link" href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`),
  );
  text = text.replace(/(?<!["'=])https?:\/\/[^\s<>"'`)\]]+/gi, (rawUrl) => {
    const cleaned = rawUrl.replace(/[.,;:!?]+$/, "");
    const trail = rawUrl.slice(cleaned.length);
    return stash(`<a class="md-link" href="${cleaned}" target="_blank" rel="noopener noreferrer">${cleaned}</a>`) + trail;
  });
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, "<em>$1</em>");
  text = linkCitations(text, nodeIndex);
  for (let pass = 0; pass < 3 && text.includes("%%INLINETOK_"); pass += 1) {
    text = text.replace(/%%INLINETOK_(\d+)%%/g, (_m, idx) => tokens[Number(idx)] || "");
  }
  return text;
}

function renderMarkdown(rawText, nodeIndex = null) {
  const src = String(rawText || "").replace(/\r\n/g, "\n").trim();
  if (!src) return "";

  const codeBlocks = [];
  const withPlaceholders = src.replace(/```([A-Za-z0-9_+\-]*)\n([\s\S]*?)```/g, (_m, _lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return `\n%%CODEBLOCK_${idx}%%\n`;
  });

  const lines = withPlaceholders.split("\n");
  const out = [];
  let inUl = false;
  let inOl = false;
  let i = 0;

  const closeLists = () => {
    if (inUl) {
      out.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      out.push("</ol>");
      inOl = false;
    }
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      closeLists();
      i += 1;
      continue;
    }

    const cbMatch = /^%%CODEBLOCK_(\d+)%%$/.exec(trimmed);
    if (cbMatch) {
      closeLists();
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      i += 1;
      continue;
    }

    if (/^(?:---|\*\*\*|___)\s*$/.test(trimmed)) {
      closeLists();
      out.push('<hr class="md-hr"/>');
      i += 1;
      continue;
    }

    const dispMathMatch = /^\$\$(.+?)\$\$$/.exec(trimmed);
    if (dispMathMatch) {
      closeLists();
      out.push(`<div class="math-display">${formatMathExpr(escapeHtml(dispMathMatch[1]))}</div>`);
      i += 1;
      continue;
    }

    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:\-]+\|[\s:\-|]*$/.test(lines[i + 1].trim())
    ) {
      closeLists();
      const splitCells = (row) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => renderInlineMd(escapeHtml(c.trim()), nodeIndex));
      const headers = splitCells(line);
      const bodyRows = [];
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|")) {
        bodyRows.push(splitCells(lines[i]));
        i += 1;
      }
      const thHtml = headers.map((h) => `<th>${h}</th>`).join("");
      const trHtml = bodyRows
        .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
        .join("");
      out.push(`<table><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table>`);
      continue;
    }

    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      closeLists();
      const level = headingMatch[1].length;
      const body = renderInlineMd(escapeHtml(headingMatch[2]), nodeIndex);
      out.push(`<h${level}>${body}</h${level}>`);
      i += 1;
      continue;
    }

    if (trimmed.startsWith("> ")) {
      closeLists();
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        quoteLines.push(renderInlineMd(escapeHtml(lines[i].trim().slice(2)), nodeIndex));
        i += 1;
      }
      out.push(`<blockquote>${quoteLines.join("<br/>")}</blockquote>`);
      continue;
    }

    const ulMatch = /^[-*+]\s+(.+)$/.exec(trimmed);
    if (ulMatch) {
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        out.push("<ul>");
        inUl = true;
      }
      out.push(`<li>${renderInlineMd(escapeHtml(ulMatch[1]), nodeIndex)}</li>`);
      i += 1;
      continue;
    }

    const olMatch = /^\d+[.)]\s+(.+)$/.exec(trimmed);
    if (olMatch) {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        out.push("<ol>");
        inOl = true;
      }
      out.push(`<li>${renderInlineMd(escapeHtml(olMatch[1]), nodeIndex)}</li>`);
      i += 1;
      continue;
    }

    closeLists();
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s+|[-*+]\s+|\d+[.)]\s+|>\s+|(?:---|\*\*\*|___)\s*$|\$\$.+\$\$|%%CODEBLOCK_\d+%%)/.test(lines[i].trim())
    ) {
      if (
        lines[i].trim().includes("|") &&
        i + 1 < lines.length &&
        /^\s*\|?[\s:\-]+\|[\s:\-|]*$/.test(lines[i + 1].trim())
      ) {
        break;
      }
      paraLines.push(renderInlineMd(escapeHtml(lines[i].trim()), nodeIndex));
      i += 1;
    }
    out.push(`<p>${paraLines.join(" ")}</p>`);
  }

  closeLists();
  return out.join("\n");
}

/* ---------- Graph Indexing & Proof-Course Adjacency ---------- */
function buildNodeIndex(detail) {
  const index = new Map();
  const up = new Map();
  const down = new Map();
  const snap = detail?.snapshot || {};

  const link = (childId, parentId) => {
    if (!childId || !parentId || childId === parentId) return;
    if (!up.has(childId)) up.set(childId, new Set());
    if (!down.has(parentId)) down.set(parentId, new Set());
    up.get(childId).add(parentId);
    down.get(parentId).add(childId);
  };

  const addGroup = (items, kind, tierDefault) => {
    for (const item of items || []) {
      const id = String(item.id || item.task_id || item.patch_id || "");
      if (!id) continue;
      index.set(id, {
        id,
        kind,
        tier: item.epistemic_tier || tierDefault,
        status: item.status || (item.verified === false ? "DISPUTED" : "VERIFIED"),
        raw: item,
      });
    }
  };

  addGroup(snap.prompt_facts, "prompt_fact", "PROMPT_FACT");
  addGroup(snap.evidence, "evidence", "SOURCE_VERIFIED");
  addGroup(snap.figures, "figure", "COMPUTED");
  addGroup(snap.claims, "claim", "DERIVED");
  addGroup(snap.assumptions, "assumption", "EXPLICIT_ASSUMPTION");
  addGroup(snap.decisions, "decision", "DERIVED");
  addGroup(snap.constraints, "constraint", "SOURCE_VERIFIED");

  for (const t of snap.tasks || []) {
    if (t.task_id) {
      index.set(t.task_id, {
        id: t.task_id,
        kind: "task",
        tier: "TASK",
        status: t.status || "PENDING",
        raw: t,
      });
    }
  }

  for (const fig of snap.figures || []) {
    for (const sid of fig.source_ids || []) link(fig.id, sid);
  }
  for (const claim of snap.claims || []) {
    for (const sid of claim.supported_by || []) link(claim.id, sid);
  }
  for (const dec of snap.decisions || []) {
    for (const sid of dec.rationale_ids || dec.supported_by || []) link(dec.id, sid);
    for (const did of dec.depends_on || []) link(dec.id, did);
    for (const cid of dec.conditional_on || dec.depends_on_assumptions || []) {
      if (index.has(cid)) link(dec.id, cid);
    }
  }
  for (const cons of snap.constraints || []) {
    for (const sid of cons.bound_keys || cons.source_ids || []) {
      if (index.has(sid)) link(cons.id, sid);
    }
  }
  for (const edge of snap.edges || []) {
    const etype = String(edge.edge_type || "").toUpperCase();
    if (etype === "SUPPORTS") {
      link(edge.target_id, edge.source_id);
    } else {
      link(edge.source_id, edge.target_id);
    }
  }

  state.nodeIndex = index;
  state.adjUpstream = up;
  state.adjDownstream = down;
}

function computeTraceSets(rootId) {
  const upstream = new Set();
  const downstream = new Set();
  if (!rootId) return { upstream, downstream };

  const walk = (start, map, outSet) => {
    const queue = [start];
    const seen = new Set([start]);
    while (queue.length > 0) {
      const cur = queue.shift();
      const neighbors = map.get(cur);
      if (!neighbors) continue;
      for (const nxt of neighbors) {
        if (!seen.has(nxt)) {
          seen.add(nxt);
          outSet.add(nxt);
          queue.push(nxt);
        }
      }
    }
  };

  walk(rootId, state.adjUpstream, upstream);
  walk(rootId, state.adjDownstream, downstream);
  return { upstream, downstream };
}

/* ---------- Theme Lock (Light Mode Only) ---------- */
function applyTheme() {
  state.theme = "light";
  document.documentElement.setAttribute("data-theme", "light");
}

/* ---------- Collapsible Sidebar Control ---------- */
function applySidebarCollapsed(collapsed, { persist = false, manual = false } = {}) {
  const shell = $("app-shell");
  const btn = $("btn-sidebar-toggle");
  const isCollapsed = Boolean(collapsed);
  if (shell) {
    shell.classList.toggle("is-sidebar-collapsed", isCollapsed);
    if (manual) shell.classList.toggle("is-sidebar-expanded", !isCollapsed);
    else if (isCollapsed) shell.classList.remove("is-sidebar-expanded");
  }
  if (btn) {
    btn.setAttribute("aria-expanded", isCollapsed ? "false" : "true");
    const label = isCollapsed ? "Expand sidebar" : "Collapse sidebar";
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
  }
  if (persist) {
    try {
      window.localStorage.setItem("coc_sidebar_collapsed", isCollapsed ? "1" : "0");
    } catch {
      // ignore storage errors
    }
  }
}

function toggleSidebar() {
  const isCollapsed = $("app-shell")?.classList.contains("is-sidebar-collapsed");
  applySidebarCollapsed(!isCollapsed, { persist: true, manual: true });
}

function closeSidebarDrawer() {
  $("drawer-backdrop")?.setAttribute("hidden", "");
}

/* ---------- API Layer ---------- */
async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { error: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    const err = new Error(data.error || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

async function fetchCapabilities() {
  try {
    state.capabilities = await apiJson("/api/capabilities");
    applyLauncherDefaults();
  } catch {
    state.capabilities = { can_launch: false, can_cancel: false, defaults: {} };
  }
}

function applyLauncherDefaults() {
  const d = state.capabilities.defaults || {};
  if ($("launch-provider") && d.provider) $("launch-provider").value = d.provider;
  if ($("launch-model") && d.model) $("launch-model").value = d.model;
  if ($("launch-profile") && d.profile) $("launch-profile").value = d.profile;
  if ($("launch-workspace") && d.workspace_root) $("launch-workspace").value = d.workspace_root;
  if ($("launch-web-search")) $("launch-web-search").checked = Boolean(d.enable_web_search);

  if ($("user-provider") && d.provider) $("user-provider").value = d.provider;
  if ($("user-model") && d.model) $("user-model").value = d.model;
  if ($("user-profile") && d.profile) $("user-profile").value = d.profile;
  if ($("user-workspace") && d.workspace_root) $("user-workspace").value = d.workspace_root;
  if ($("user-web-search")) $("user-web-search").checked = Boolean(d.enable_web_search);

  updateModelPillLabel();
  syncTopbarStatus();
  renderSettingsDefaults();
  renderDemoProviderBadge();

  const note = $("launch-unavailable-note");
  const submit = $("btn-launch-submit");
  if (!state.capabilities.can_launch) {
    if (note) {
      note.textContent =
        "Read-only Observatory instance: start via `coc ui` or `coc serve --ui-port` to launch runs directly from the browser.";
      note.removeAttribute("hidden");
    }
    if (submit) submit.disabled = true;
  } else {
    note?.setAttribute("hidden", "");
    if (submit) submit.disabled = false;
  }
}

function renderDemoProviderBadge() {
  const badge = $("demo-provider-badge");
  if (!badge) return;
  const d = state.capabilities.defaults || {};
  const prov = String(d.provider || "").trim();
  if (!prov) {
    badge.textContent = "Offline Preview";
    return;
  }
  if (d.has_credentials === false) {
    badge.textContent = `${prov.toUpperCase()} · Key Needed`;
    return;
  }
  badge.textContent = `${prov.toUpperCase()} Ready`;
}

function updateModelPillLabel() {
  const modelVal = String($("user-model")?.value || "").trim() || state.capabilities.defaults?.model || "Server default";
  const lbl = $("wb-model-label");
  if (lbl) lbl.textContent = modelVal;
}

function syncTopbarStatus() {
  const pill = $("topbar-status-pill");
  const txt = $("topbar-status-text");
  if (!pill || !txt) return;
  const webOn = Boolean($("user-web-search")?.checked);
  const activeRun = state.detail?.status && isRunActive(state.detail.status.state);
  pill.classList.toggle("is-live", Boolean(activeRun));
  if (activeRun) {
    txt.textContent = `Live · ${state.detail.status.phase || "Running"}`;
  } else if (webOn) {
    txt.textContent = "Web Search On";
  } else {
    txt.textContent = "Offline-First";
  }
}

function renderSettingsDefaults() {
  const dl = $("settings-defaults-dl");
  if (!dl) return;
  const d = state.capabilities.defaults || {};
  const rows = [
    ["Provider", d.provider || "openai"],
    ["Model", d.model || "Server default"],
    ["Profile", d.profile || "standard"],
    ["Web Search", d.enable_web_search ? "Enabled" : "Disabled (Offline-First)"],
    ["Workspace Root", d.workspace_root || "Not restricted"],
  ];
  dl.innerHTML = rows
    .map(([k, v]) => `<div class="kv-row"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join("");
}

function resetWorkspaceForProfile() {
  closeSse();
  state.runs = [];
  state.detail = null;
  state.activeRunId = null;
  state.workbenchRunId = null;
  state.workbenchPromptDraft = "";
  state.workbenchComparePair = null;
  state.inspectedNodeId = null;
  state.tracedNodeId = null;
  state.compareData = null;
  state.compareRevealed = false;
  state.compareVote = null;
  state.gateCodeByRun.clear();

  const countBadge = $("nav-runs-badge");
  if (countBadge) countBadge.setAttribute("hidden", "");

  renderWorkbenchThread();
  renderRunConcourse();
  renderUserRecentRuns();
  populateObsRunSelect();
  populateCompareSelects();
  renderEmptyState();
  if (state.page === "analytics") renderAnalytics();
}

async function fetchRuns({ autoSelect = false } = {}) {
  const email = String(getAuthSession()?.email || "").trim().toLowerCase();
  if (!email) {
    resetWorkspaceForProfile();
    return;
  }

  let data;
  try {
    data = await apiJson(`/api/runs?profile=${encodeURIComponent(email)}`);
  } catch (err) {
    if (err?.status === 401) {
      setAuthSession(null);
      applyAuthProfile();
      resetWorkspaceForProfile();
      navigatePage("auth");
      return;
    }
    throw err;
  }
  state.runs = Array.isArray(data.runs) ? data.runs : [];
  assignGateCodes(state.runs);

  const countBadge = $("nav-runs-badge");
  if (countBadge) {
    if (state.runs.length > 0) {
      countBadge.textContent = String(state.runs.length);
      countBadge.removeAttribute("hidden");
    } else {
      countBadge.setAttribute("hidden", "");
    }
  }

  renderRunConcourse();
  renderUserRecentRuns();
  populateObsRunSelect();
  populateCompareSelects();
  if (state.page === "analytics") renderAnalytics();

  if (autoSelect && state.runs.length > 0) {
    const params = new URLSearchParams(window.location.search);
    const requestedRun = params.get("run");
    const requestedNode = params.get("node");
    const targetRun =
      requestedRun && state.runs.some((r) => r.run_id === requestedRun)
        ? requestedRun
        : state.runs[0].run_id;
    await selectRun(targetRun, { preserveNode: requestedNode });
  } else if (state.runs.length === 0) {
    renderEmptyState();
  }
}

function populateObsRunSelect() {
  const sel = $("obs-run-select");
  if (!sel) return;
  if (state.runs.length === 0) {
    sel.innerHTML = '<option value="">No runs recorded</option>';
    return;
  }
  sel.innerHTML = state.runs
    .map((r) => {
      const gate = state.gateCodeByRun.get(r.run_id) || "--";
      const label = (r.prompt_preview || r.run_id).replace(/\s+/g, " ").trim();
      const short = label.length > 42 ? `${label.slice(0, 41).trimEnd()}…` : label;
      return `<option value="${escapeHtml(r.run_id)}">[${escapeHtml(gate)}] ${escapeHtml(short)}</option>`;
    })
    .join("");
  if (state.activeRunId) sel.value = state.activeRunId;
}

async function selectRun(runId, { preserveNode = null } = {}) {
  if (!runId) return;
  const switched = state.activeRunId !== runId;
  state.activeRunId = runId;
  if (switched) {
    state.tracedNodeId = null;
    state.inspectedNodeId = preserveNode || null;
    state.scadgKind = "all";
    state.scadgStatus = "all";
    state.scadgSearch = "";
    state.scadgZoom = 1;
    if ($("scadg-kind-filter")) $("scadg-kind-filter").value = "all";
    if ($("scadg-status-filter")) $("scadg-status-filter").value = "all";
    if ($("scadg-search")) $("scadg-search").value = "";
  }
  renderRunConcourse();
  renderUserRecentRuns();
  if ($("obs-run-select")) $("obs-run-select").value = runId;
  await loadRunDetail(runId);
  attachSseIfActive();
  syncUrlState();
}

async function loadRunDetail(runId) {
  try {
    const detail = await apiJson(`/api/runs/${encodeURIComponent(runId)}`);
    if (state.activeRunId !== runId) return;
    state.detail = detail;
    buildNodeIndex(detail);

    if (state.inspectedNodeId && !state.nodeIndex.has(state.inspectedNodeId)) {
      state.inspectedNodeId = null;
    }
    if (!state.inspectedNodeId) {
      state.inspectedNodeId = pickLeadProofId(detail);
    }

    renderHeaderAndStages();
    renderRunsOverview();
    renderWorkbenchThread();
    renderActiveForensicViews();
    renderInspector();
    renderNotifications();
    syncBreadcrumb();
    syncTopbarStatus();
  } catch (err) {
    if (err?.status === 404) closeSse();
    showToast(`Failed to load run: ${err.message}`);
  }
}

function pickLeadProofId(detail) {
  const snap = detail?.snapshot || {};
  const isVerified = (x) => String(x?.status || "").toUpperCase() === "VERIFIED";
  const isNotRejected = (x) => {
    const s = String(x?.status || "").toUpperCase();
    return s !== "REJECTED" && s !== "SUPERSEDED" && s !== "STALE";
  };
  const verifiedClaim = (snap.claims || []).find(isVerified);
  if (verifiedClaim?.id) return verifiedClaim.id;
  const verifiedComputed = (snap.figures || []).find(
    (f) => isVerified(f) && String(f.origin || "").toUpperCase() === "COMPUTED",
  );
  if (verifiedComputed?.id) return verifiedComputed.id;
  const verifiedEv = (snap.evidence || []).find((e) => e.verified !== false);
  if (verifiedEv?.id) return verifiedEv.id;
  const activeClaim = (snap.claims || []).find(isNotRejected);
  if (activeClaim?.id) return activeClaim.id;
  if (snap.prompt_facts?.[0]?.id) return snap.prompt_facts[0].id;
  if (snap.claims?.[0]?.id) return snap.claims[0].id;
  if (snap.figures?.[0]?.id) return snap.figures[0].id;
  if (snap.evidence?.[0]?.id) return snap.evidence[0].id;
  if (snap.decisions?.[0]?.id) return snap.decisions[0].id;
  if (snap.tasks?.[0]?.task_id) return snap.tasks[0].task_id;
  return null;
}

/* ---------- Live SSE Lifecycle ---------- */
function closeSse() {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
  if (state.sseTimer) {
    clearTimeout(state.sseTimer);
    state.sseTimer = null;
  }
  if (state.liveClockTimer) {
    clearInterval(state.liveClockTimer);
    state.liveClockTimer = null;
  }
  if (state.livePollTimer) {
    clearInterval(state.livePollTimer);
    state.livePollTimer = null;
  }
}

function updateSseBadge(mode, label) {
  const el = $("sse-indicator");
  const txt = $("sse-text");
  const notifSse = $("notif-sse-status");
  if (notifSse) notifSse.textContent = label;
  if (!el || !txt) return;
  el.classList.remove("is-live", "is-offline", "is-fault", "is-warn");
  if (mode === "live") el.classList.add("is-live");
  else if (mode === "offline") el.classList.add("is-offline");
  else if (mode === "fault") el.classList.add("is-fault");
  else if (mode === "warn") el.classList.add("is-warn");
  txt.textContent = label;
}

function sseModeForTerminalState(stateStr) {
  const s = String(stateStr || "").toUpperCase();
  if (s === "FAILED") return "fault";
  if (s === "CANCELLED") return "warn";
  return "synced";
}

function attachSseIfActive() {
  closeSse();
  const status = state.detail?.status;
  const runId = state.activeRunId;
  if (!runId || !status) return;

  const snapVer = state.detail?.snapshot?.version ?? 0;
  if (!isRunActive(status.state)) {
    updateSseBadge(sseModeForTerminalState(status.state), `V${snapVer} · ${status.state}`);
    return;
  }

  updateSseBadge("live", `LIVE · ${status.phase || status.state}`);
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  state.sse = es;

  const scheduleRefresh = (isTerminal = false) => {
    if (state.sseTimer) clearTimeout(state.sseTimer);
    state.sseTimer = setTimeout(async () => {
      if (state.activeRunId !== runId) return;
      await loadRunDetail(runId);
      await fetchRuns({ autoSelect: false });
      if (isTerminal || !isRunActive(state.detail?.status?.state)) {
        closeSse();
        const latestVer = state.detail?.snapshot?.version ?? 0;
        const latestState = state.detail?.status?.state || "COMPLETED";
        updateSseBadge(sseModeForTerminalState(latestState), `V${latestVer} · ${latestState}`);
      }
    }, 180);
  };

  es.addEventListener("snapshot_sync", (ev) => {
    try {
      const msg = JSON.parse(ev.data || "{}");
      const syncStatus = msg?.payload?.status;
      const syncVer = Number(msg?.payload?.snapshot_version ?? 0);
      const curVer = Number(state.detail?.snapshot?.version ?? 0);
      if (syncStatus?.state && !isRunActive(syncStatus.state)) {
        scheduleRefresh(true);
      } else if (syncVer > curVer) {
        scheduleRefresh(false);
      }
    } catch {
      // ignore malformed snapshot_sync payloads
    }
  });

  for (const evType of LIVE_SSE_EVENTS) {
    es.addEventListener(evType, () => {
      const terminal = TERMINAL_SSE_EVENTS.has(evType);
      updateSseBadge("live", `LIVE · ${evType.toUpperCase()}`);
      scheduleRefresh(terminal);
    });
  }

  state.liveClockTimer = setInterval(() => {
    const el = $("live-elapsed");
    const st = state.detail?.status;
    if (!st || !isRunActive(st.state)) return;
    const sec = st.started_at ? Math.max(0, Math.floor((Date.now() - Date.parse(st.started_at)) / 1000)) : 0;
    if (el) el.textContent = `${formatLatency(sec)} elapsed`;
    if (state.workbenchRunId === runId && $("wb-thread-live-metrics")) {
      const totalTok = (st.input_tokens || 0) + (st.output_tokens || 0);
      $("wb-thread-live-metrics").textContent =
        `${formatLatency(sec)} · ${st.llm_calls || 0} calls · ${formatNumber(totalTok)} tok`;
    }
  }, 1000);

  state.livePollTimer = setInterval(() => {
    if (state.activeRunId !== runId || !isRunActive(state.detail?.status?.state)) {
      closeSse();
      return;
    }
    scheduleRefresh(false);
  }, 4000);

  es.onerror = () => {
    if (!isRunActive(state.detail?.status?.state)) {
      closeSse();
      return;
    }
    updateSseBadge("offline", "RECONNECTING SSE…");
  };
}

/* ---------- Product Demo YouTube Helpers ---------- */
const DEFAULT_DEMO_VIDEO_ID = "";

function parseYouTubeVideoId(rawInput) {
  const s = String(rawInput || "").trim();
  if (!s) return null;
  if (/^[A-Za-z0-9_-]{11}$/.test(s)) return s;
  try {
    const parsed = new URL(s.startsWith("http") ? s : `https://${s}`);
    const host = parsed.hostname.replace(/^www\./, "").toLowerCase();
    if (host === "youtu.be") {
      const seg = parsed.pathname.split("/").filter(Boolean)[0] || "";
      return /^[A-Za-z0-9_-]{11}$/.test(seg) ? seg : null;
    }
    if (host === "youtube.com" || host === "m.youtube.com" || host === "youtube-nocookie.com") {
      const v = parsed.searchParams.get("v");
      if (v && /^[A-Za-z0-9_-]{11}$/.test(v)) return v;
      const parts = parsed.pathname.split("/").filter(Boolean);
      if (parts.length >= 2 && ["embed", "shorts", "live", "v"].includes(parts[0])) {
        return /^[A-Za-z0-9_-]{11}$/.test(parts[1]) ? parts[1] : null;
      }
    }
  } catch {
    return null;
  }
  return null;
}

function getSavedDemoVideoId() {
  try {
    const saved = window.localStorage.getItem("coc_demo_youtube_id");
    if (saved && /^[A-Za-z0-9_-]{11}$/.test(saved)) return saved;
  } catch {
    // ignore storage errors
  }
  return DEFAULT_DEMO_VIDEO_ID;
}

function applyDemoVideo(videoId, { startSec = 0, autoplay = false, persist = false } = {}) {
  const validId = parseYouTubeVideoId(videoId) || "";
  const iframe = $("demo-yt-iframe");
  const poster = $("demo-offline-poster");
  const pill = $("demo-video-id-pill");
  const errEl = $("demo-embed-error");
  if (errEl) {
    errEl.textContent = "";
    errEl.setAttribute("hidden", "");
  }
  if (!validId) {
    if (pill) pill.textContent = "Offline Preview";
    if (iframe) iframe.src = "about:blank";
    poster?.removeAttribute("hidden");
    return "";
  }
  if (pill) pill.textContent = validId;
  poster?.setAttribute("hidden", "");
  if (iframe) {
    const params = new URLSearchParams({ rel: "0" });
    if (Number(startSec) > 0) params.set("start", String(Math.floor(Number(startSec))));
    if (autoplay) params.set("autoplay", "1");
    iframe.src = `https://www.youtube-nocookie.com/embed/${validId}?${params.toString()}`;
  }
  if (persist) {
    try {
      window.localStorage.setItem("coc_demo_youtube_id", validId);
    } catch {
      // ignore storage errors
    }
  }
  return validId;
}

/* ---------- Local Offline-First Auth & Operator Profile ---------- */
const AUTH_SESSION_KEY = "coc_auth_session";

async function syncServerAuthSession() {
  try {
    const res = await apiJson("/api/auth/me");
    if (res?.profile?.email) {
      setAuthSession(res.profile, { remember: true });
      return res.profile;
    }
  } catch {
    // Offline or server unavailable; fall back to local session metadata
  }
  return getAuthSession();
}

function getAuthSession() {
  for (const store of [window.sessionStorage, window.localStorage]) {
    try {
      const raw = store.getItem(AUTH_SESSION_KEY);
      if (raw) return JSON.parse(raw);
    } catch {
      // ignore storage errors
    }
  }
  return null;
}

function setAuthSession(session, { remember = true } = {}) {
  try {
    window.sessionStorage.removeItem(AUTH_SESSION_KEY);
    window.localStorage.removeItem(AUTH_SESSION_KEY);
    if (session) {
      const target = remember ? window.localStorage : window.sessionStorage;
      target.setItem(AUTH_SESSION_KEY, JSON.stringify(session));
    }
  } catch {
    // ignore storage errors
  }
}

function completeAuthRedirect() {
  const pending = state.pendingRedirect;
  state.pendingRedirect = null;
  const destPage = pending?.page || "workbench";
  navigatePage(destPage, { subTab: pending?.subTab || null });

  const inp = $("user-prompt-input");
  if (!inp) return;
  if (pending?.demoPrompt) {
    inp.value = pending.demoPrompt;
    inp.focus();
    showToast("Scenario prompt loaded — click Run Verification");
  } else if (pending?.preloadDemo) {
    if (!inp.value.trim()) {
      inp.value =
        "Verify whether monthly cloud costs of $9,200 compute, $4,100 storage, and $2,950 network stay under an $18,000 budget cap and compute the exact traffic surge % that breaks the cap.";
    }
    inp.focus();
  }
}

function showAuthFeedback(msg, tone = "warn") {
  const box = $("auth-feedback");
  if (!box) return;
  if (!msg) {
    box.setAttribute("hidden", "");
    box.textContent = "";
    return;
  }
  box.className = `alert-band ${tone === "ok" ? "alert-ok" : "alert-warn"}`;
  box.textContent = msg;
  box.removeAttribute("hidden");
}

function switchAuthTab(tabName) {
  const next = tabName === "register" ? "register" : "signin";
  const isReg = next === "register";

  $("tab-auth-signin")?.classList.toggle("active", !isReg);
  $("tab-auth-signin")?.setAttribute("aria-selected", !isReg ? "true" : "false");
  $("tab-auth-register")?.classList.toggle("active", isReg);
  $("tab-auth-register")?.setAttribute("aria-selected", isReg ? "true" : "false");

  $("auth-signin-form")?.toggleAttribute("hidden", isReg);
  $("auth-register-form")?.toggleAttribute("hidden", !isReg);
  showAuthFeedback("");
}

function applyAuthProfile() {
  const session = getAuthSession();
  const displayName = session?.name || "Operator";
  const initial = displayName.trim().charAt(0).toUpperCase() || "O";
  const emailLine = session?.email || "Not signed in";

  if ($("topbar-profile-avatar")) $("topbar-profile-avatar").textContent = initial;
  if ($("topbar-profile-name")) $("topbar-profile-name").textContent = displayName;
  if ($("profile-pop-avatar")) $("profile-pop-avatar").textContent = initial;
  if ($("profile-pop-name")) $("profile-pop-name").textContent = displayName;
  if ($("profile-pop-email")) $("profile-pop-email").textContent = emailLine;
  const docsWbLbl = $("btn-docs-workbench")?.querySelector("span");
  if (docsWbLbl) docsWbLbl.textContent = session ? "Back to Workbench" : "Open Workbench";
}

function closeProfilePopover() {
  const pop = $("profile-popover");
  if (pop && !pop.hasAttribute("hidden")) {
    pop.setAttribute("hidden", "");
    $("btn-profile-settings")?.setAttribute("aria-expanded", "false");
  }
}

/* ---------- Page & Tab Navigation ---------- */
function syncBreadcrumb() {
  const bc = $("topbar-breadcrumb");
  const sec = $("crumb-section");
  const leafWrap = $("crumb-leaf-wrap");
  const leaf = $("crumb-leaf");
  if (!bc || !sec || !leafWrap || !leaf) return;

  if (state.page === "workbench") {
    bc.setAttribute("hidden", "");
    return;
  }
  bc.removeAttribute("hidden");

  const titles = {
    runs: "Runs",
    observatory: "Observatory",
    compare: "A/B Gate",
    analytics: "Analytics",
    mcp: "MCP & Integrations",
    docs: "Documentation",
  };
  sec.textContent = titles[state.page] || "Runs";
  sec.dataset.navPage = state.page;

  if (state.page === "runs" && state.activeRunId) {
    leaf.textContent = state.gateCodeByRun.get(state.activeRunId) || state.activeRunId;
    leafWrap.removeAttribute("hidden");
  } else {
    leafWrap.setAttribute("hidden", "");
  }
}

function navigatePage(pageName, { subTab = null } = {}) {
  const validPages = new Set([
    "landing",
    "demo",
    "auth",
    "login",
    "register",
    "workbench",
    "runs",
    "observatory",
    "compare",
    "analytics",
    "mcp",
    "docs",
  ]);
  let next = validPages.has(pageName) ? pageName : "landing";
  let authInitialTab = null;
  if (next === "login") {
    next = "auth";
    authInitialTab = "signin";
  } else if (next === "register") {
    next = "auth";
    authInitialTab = "register";
  }

  // Gate all logged-in workspace areas behind Sign In / Sign Up
  if (!PUBLIC_PAGES.has(next) && !getAuthSession()) {
    if (!state.pendingRedirect || state.pendingRedirect.page !== next) {
      state.pendingRedirect = { page: next, subTab };
    }
    next = "auth";
    authInitialTab = authInitialTab || "signin";
  }
  state.page = next;

  closeSidebarDrawer();

  const isPublic = PUBLIC_PAGES.has(next);
  $("public-shell")?.toggleAttribute("hidden", !isPublic);
  $("app-shell")?.toggleAttribute("hidden", isPublic);

  if (isPublic) {
    $("public-nav-bar")?.toggleAttribute("hidden", next === "auth");
    $("page-landing")?.toggleAttribute("hidden", next !== "landing");
    $("page-demo")?.toggleAttribute("hidden", next !== "demo");
    $("page-docs")?.toggleAttribute("hidden", next !== "docs");
    $("page-auth")?.toggleAttribute("hidden", next !== "auth");
    $("forensic-views-host")?.setAttribute("hidden", "");

    document.querySelectorAll("[data-public-nav]").forEach((el) => {
      el.classList.toggle("is-active", el.dataset.publicNav === next);
    });
    if (next === "auth" && authInitialTab) {
      switchAuthTab(authInitialTab);
    } else if (next === "demo") {
      renderDemoProviderBadge();
      const savedVid = getSavedDemoVideoId();
      const iframe = $("demo-yt-iframe");
      if (savedVid && iframe && (!iframe.src || iframe.src === "about:blank")) {
        applyDemoVideo(savedVid);
      } else if (!savedVid) {
        applyDemoVideo("");
      }
    }

    syncUrlState();
    window.scrollTo({ top: 0, behavior: "instant" });
    return;
  }

  document.querySelectorAll("[data-nav-page]").forEach((btn) => {
    if (!btn.classList.contains("nav-item")) return;
    const isActive = btn.dataset.navPage === next;
    btn.classList.toggle("active", isActive);
    if (isActive) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  $("page-workbench")?.toggleAttribute("hidden", next !== "workbench");
  $("page-runs")?.toggleAttribute("hidden", next !== "runs");
  $("page-observatory-head")?.toggleAttribute("hidden", next !== "observatory");
  $("view-compare")?.toggleAttribute("hidden", next !== "compare");
  $("page-analytics")?.toggleAttribute("hidden", next !== "analytics");
  $("page-mcp")?.toggleAttribute("hidden", next !== "mcp");

  if (next === "runs") {
    switchRunTab(subTab || state.runTab || "overview", { skipUrlSync: true });
  } else if (next === "observatory") {
    switchObsTab(subTab || (["scadg", "dag", "comms", "rework"].includes(state.activeView) ? state.activeView : "scadg"), {
      skipUrlSync: true,
    });
  } else {
    $("forensic-views-host")?.setAttribute("hidden", "");
    if (next === "compare") {
      populateCompareSelects();
      if (!state.compareData) {
        loadBlindComparison({ freshSeed: true });
      }
    } else if (next === "analytics") {
      renderAnalytics();
    }
  }

  syncBreadcrumb();
  syncUrlState();
  window.scrollTo({ top: 0, behavior: "instant" });
}

function switchRunTab(tabName, { skipUrlSync = false } = {}) {
  const valid = new Set(["overview", "execution", "scadg", "proofs", "logs"]);
  const next = valid.has(tabName) ? tabName : "overview";
  state.runTab = next;

  document.querySelectorAll("[data-run-tab]").forEach((tab) => {
    const active = tab.dataset.runTab === next;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.setAttribute("tabindex", active ? "0" : "-1");
  });

  const ovPanel = $("run-panel-overview");
  const host = $("forensic-views-host");
  if (next === "overview") {
    ovPanel?.removeAttribute("hidden");
    host?.setAttribute("hidden", "");
    renderRunsOverview();
  } else {
    ovPanel?.setAttribute("hidden", "");
    host?.removeAttribute("hidden");
    const panels = {
      execution: ["view-dag"],
      scadg: ["view-scadg"],
      proofs: ["view-verdict"],
      logs: ["view-comms", "view-rework"],
    }[next];
    showForensicPanels(panels);
    if (next === "execution") state.activeView = "dag";
    else if (next === "scadg") state.activeView = "scadg";
    else if (next === "proofs") state.activeView = "verdict";
    else if (next === "logs") state.activeView = "comms";
    renderActiveForensicViews();
  }
  if (!skipUrlSync) syncUrlState();
}

function switchObsTab(viewName, { skipUrlSync = false } = {}) {
  const valid = new Set(["scadg", "dag", "comms", "rework"]);
  const next = valid.has(viewName) ? viewName : "scadg";
  state.activeView = next;

  document.querySelectorAll("#page-observatory-head .nav-tab").forEach((tab) => {
    const active = tab.dataset.view === next;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.setAttribute("tabindex", active ? "0" : "-1");
  });

  $("forensic-views-host")?.removeAttribute("hidden");
  showForensicPanels([`view-${next}`]);
  renderActiveForensicViews();
  if (!skipUrlSync) syncUrlState();
}

function showForensicPanels(visibleIds) {
  const visible = new Set(visibleIds || []);
  ["view-verdict", "view-scadg", "view-dag", "view-comms", "view-rework"].forEach((pid) => {
    const el = $(pid);
    if (!el) return;
    if (visible.has(pid)) {
      el.classList.add("active");
      el.removeAttribute("hidden");
    } else {
      el.classList.remove("active");
      el.setAttribute("hidden", "");
    }
  });
}

function renderActiveForensicViews() {
  if (!state.detail) return;
  if (!$("view-verdict")?.hasAttribute("hidden")) {
    renderVerdictView();
    renderInspector();
  }
  if (!$("view-scadg")?.hasAttribute("hidden")) renderScadgView();
  if (!$("view-dag")?.hasAttribute("hidden")) renderDagView();
  if (!$("view-comms")?.hasAttribute("hidden")) renderCommsView();
  if (!$("view-rework")?.hasAttribute("hidden")) renderReworkView();
}

/* ---------- Empty State & Notifications ---------- */
function renderEmptyState() {
  state.activeRunId = null;
  state.detail = null;
  state.inspectedNodeId = null;
  state.tracedNodeId = null;
  state.nodeIndex = new Map();
  if ($("header-gate-code")) $("header-gate-code").textContent = "--";
  if ($("header-run-title")) $("header-run-title").textContent = "No Runs Recorded Yet";
  if ($("header-run-meta")) {
    $("header-run-meta").textContent = "Launch a verification prompt from Workbench or click New Run.";
  }
  const pill = $("header-verdict-pill");
  const pillText = $("header-verdict-text");
  if (pill && pillText) {
    pill.className = "status-badge";
    pillText.textContent = "IDLE";
  }
  $("btn-cancel-run")?.setAttribute("hidden", "");
  $("backup-indicator")?.setAttribute("hidden", "");
  $("run-alert-banner")?.setAttribute("hidden", "");
  if ($("verdict-prompt-body")) $("verdict-prompt-body").textContent = "No active run selected.";
  if ($("verdict-markdown")) {
    $("verdict-markdown").innerHTML =
      '<div class="empty-bay"><p class="empty-lead">Launch a verification run from <strong>Workbench</strong> or click <strong>New Run</strong> above.</p></div>';
  }
  $("count-dag").textContent = "(0)";
  $("count-scadg").textContent = "(0)";
  $("count-comms").textContent = "(0)";
  $("count-rework").textContent = "(0)";
  renderRunsOverview();
  renderScadgView();
  renderInspector();
  updateSseBadge("synced", "NO RUNS");
}

function renderNotifications() {
  const list = $("notif-list");
  const dot = $("notif-dot");
  if (!list) return;
  const events = (state.detail?.events || []).slice(-8).reverse();
  const hasFault = events.some((e) => ["run_failed", "task_failed", "audit_rejected"].includes(e.type));
  if (dot) dot.toggleAttribute("hidden", !hasFault);

  if (events.length === 0) {
    list.innerHTML = '<p class="notif-empty">No runtime events yet.</p>';
    return;
  }
  list.innerHTML = events
    .map(
      (e) =>
        `<div class="notif-item"><div class="mono-meta">${escapeHtml(formatShortTime(e.created_at))} · ${escapeHtml(e.type)}</div><div>${escapeHtml(summarizeEvent(e))}</div></div>`,
    )
    .join("");
}

/* ---------- Workbench Recent Runs (Screen 1) ---------- */
function renderUserRecentRuns() {
  const list = $("user-recent-list");
  if (!list) return;
  const nonFault = state.runs.filter((r) => !String(r.run_id || "").toLowerCase().startsWith("fault"));
  const faultRuns = state.runs.filter((r) => String(r.run_id || "").toLowerCase().startsWith("fault"));
  const visible = [...nonFault, ...faultRuns].slice(0, 5);

  if (visible.length === 0) {
    list.innerHTML = `
      <div class="recent-empty-box">
        <p>No runs recorded yet. Try one of the sample verification prompts to get started:</p>
        <div class="wb-samples-inline">
          <button type="button" class="sample-chip" data-sample-prompt="Verify whether monthly cloud costs of $9,200 compute, $4,100 storage, and $2,950 network stay under an $18,000 budget cap and compute the exact traffic surge % that breaks the cap.">Cloud Budget &amp; Surge</button>
          <button type="button" class="sample-chip" data-sample-prompt="Check if a database failover SLA of <= 30 seconds is violated by a 45-second timeout and verify an optimal compliant timeout in Python/Z3.">Z3 SLA Check</button>
        </div>
      </div>`;
    return;
  }

  list.innerHTML = visible
    .map((r) => {
      const rid = String(r.run_id);
      const rtype = String(r.run_type || "team").toLowerCase();
      const gate = state.gateCodeByRun.get(rid) || "--";
      const tone = statusTone(r.state, rtype, rid);
      const label = (r.prompt_preview || rid).replace(/\s+/g, " ").trim();
      const iconSvg =
        tone === "verified"
          ? '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-check"/></svg>'
          : tone === "fault"
            ? '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-cross"/></svg>'
            : tone === "live"
              ? '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-loop"/></svg>'
              : '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-info"/></svg>';
      const badgeCls = badgeClassForStatus(r.state, rtype, rid);
      return `
        <button type="button" class="recent-run-row" data-user-pick-run="${escapeHtml(rid)}">
          <span class="recent-status-dot is-${escapeHtml(tone)}" aria-hidden="true">${iconSvg}</span>
          <span class="recent-gate">${escapeHtml(gate)}</span>
          <span class="recent-title">${escapeHtml(label)}</span>
          <span class="${badgeCls}">${escapeHtml(friendlyRunLabel(r.state, rtype, rid))}</span>
          <span class="recent-time">${escapeHtml(formatRelativeTime(r.started_at))}</span>
        </button>`;
    })
    .join("");
}

/* ---------- Workbench Inline AI Chatbot Response Card ---------- */
function renderWorkbenchThread() {
  const card = $("wb-active-thread");
  if (!card) return;
  const rid = state.workbenchRunId;
  if (!rid) {
    card.setAttribute("hidden", "");
    return;
  }

  const runRow = state.runs.find((r) => r.run_id === rid) || null;
  const detail = state.detail && state.detail.run_id === rid ? state.detail : null;
  const status = detail?.status || runRow || {};
  const snap = detail?.snapshot || {};
  const audit = detail?.prose_audit || null;

  const runState = String(status.state || "PLANNING").toUpperCase();
  const rtype = String(status.run_type || state.workbenchMode || "team").toLowerCase();
  const isActive = isRunActive(runState);
  const tone = statusTone(runState, rtype, rid);
  const gate = state.gateCodeByRun.get(rid) || (state.workbenchMode === "baseline" ? "B--" : "T--");
  const promptText =
    (detail?.prompt || runRow?.prompt_preview || state.workbenchPromptDraft || rid).trim();

  const userName = getAuthSession()?.name || "Operator";
  if ($("wb-thread-user-avatar")) {
    $("wb-thread-user-avatar").textContent = userName.trim().charAt(0).toUpperCase() || "O";
  }
  if ($("wb-thread-prompt-text")) $("wb-thread-prompt-text").textContent = promptText;
  if ($("wb-thread-gate")) $("wb-thread-gate").textContent = gate;
  if ($("wb-thread-q-meta")) {
    const modeLabel =
      state.workbenchMode === "ab_pair"
        ? "Head-to-Head A/B Race"
        : isBaselineRunType(rtype)
          ? "Single-Agent Baseline"
          : "Multi-Agent Team";
    $("wb-thread-q-meta").textContent = `${modeLabel} · ${rid}`;
  }

  const pill = $("wb-thread-status-pill");
  const pillText = $("wb-thread-status-text");
  if (pill && pillText) {
    pill.className = `status-badge is-${tone}`;
    if (isActive) {
      pillText.textContent = `Running · ${Math.round((status.progress || 0) * 100)}%`;
    } else if (runState === "FAILED") {
      pillText.textContent = "Failed";
    } else if (runState === "CANCELLED") {
      pillText.textContent = "Cancelled";
    } else if (audit && audit.unbacked_figures_count > 0) {
      pill.className = "status-badge is-warn";
      pillText.textContent = `${audit.unbacked_figures_count} Unbacked`;
    } else {
      pillText.textContent = friendlyRunLabel(runState, rtype, rid);
    }
  }
  const ansTitleEl = $("wb-thread-answer-title");
  if (ansTitleEl) {
    if (runState === "FAILED") ansTitleEl.textContent = "Run Error";
    else if (runState === "CANCELLED") ansTitleEl.textContent = "Run Cancelled";
    else if (isBaselineRunType(rtype)) ansTitleEl.textContent = "Baseline Response";
    else ansTitleEl.textContent = "Verified Answer";
  }

  // Live pipeline step strip while active
  const progBox = $("wb-thread-progress");
  if (progBox) {
    progBox.toggleAttribute("hidden", !isActive);
    if (isActive) {
      if ($("wb-thread-phase-text")) {
        $("wb-thread-phase-text").textContent = status.phase || "Coordinating specialists…";
      }
      const totalTok = (status.input_tokens || 0) + (status.output_tokens || 0);
      if ($("wb-thread-live-metrics")) {
        const dur = formatClockDuration(detail?.latency_sec || runRow?.latency_sec || 0);
        $("wb-thread-live-metrics").textContent =
          `${dur} · ${formatCallCount(status.llm_calls || 0)} · ${formatNumber(totalTok)} tok`;
      }
      $("btn-wb-thread-cancel")?.toggleAttribute("hidden", !state.capabilities.can_cancel);

      const stageOrder = { PENDING: 0, PLANNING: 0, RUNNING: 1, AUDITING: 2, SYNTHESIZING: 3 };
      const curIdx = stageOrder[runState] ?? 0;
      const stepsEl = $("wb-thread-steps");
      if (stepsEl) {
        const labels = ["1. Plan DAG", "2. Sandbox Evidence", "3. Stage 3A & Blind Audit", "4. Synthesize"];
        stepsEl.innerHTML = labels
          .map((lbl, idx) => {
            const cls = idx < curIdx ? "is-done" : idx === curIdx ? "is-active" : "";
            return `<span class="wb-step-pill ${cls}" role="listitem">${escapeHtml(lbl)}</span>`;
          })
          .join("");
      }
    }
  }

  // Final answer or in-progress indicator
  const answerEl = $("wb-thread-answer-body");
  const summaryEl = $("wb-thread-proof-summary");
  const copyBtn = $("btn-wb-copy-answer");
  if (answerEl) {
    if (detail?.final_answer) {
      answerEl.innerHTML = renderMarkdown(detail.final_answer, state.nodeIndex);
      copyBtn?.removeAttribute("hidden");
      if (summaryEl) {
        const evCount = (snap.evidence || []).filter((e) => e.verified !== false).length;
        const unbacked = audit ? audit.unbacked_figures_count : 0;
        const dur = formatClockDuration(detail.latency_sec);
        summaryEl.textContent = `${friendlyRunLabel(runState, rtype, rid)} in ${dur} · ${evCount} evidence proof${evCount === 1 ? "" : "s"} · ${unbacked} unbacked`;
      }
    } else if (isActive) {
      answerEl.innerHTML =
        '<div class="wb-thread-thinking">Running multi-agent verification loop and deterministic sandbox checks — your verified answer will appear right here cleanly upon completion.</div>';
      copyBtn?.setAttribute("hidden", "");
      if (summaryEl) summaryEl.textContent = "Verifying live…";
    } else {
      const errText = status.error || "Run finished without emitting a final response. Click View Run & DAG below to inspect logs.";
      answerEl.innerHTML = `<div class="wb-thread-thinking">${escapeHtml(errText)}</div>`;
      copyBtn?.setAttribute("hidden", "");
      if (summaryEl) summaryEl.textContent = friendlyRunLabel(runState, rtype, rid);
    }
  }

  $("btn-wb-goto-compare")?.toggleAttribute("hidden", !state.workbenchComparePair);
  card.removeAttribute("hidden");
}

/* ---------- Runs Header & Overview (Screen 2) ---------- */
function renderHeaderAndStages() {
  const detail = state.detail;
  if (!detail) return;
  const status = detail.status || {};
  const snap = detail.snapshot || {};
  const audit = detail.prose_audit || null;
  const rid = detail.run_id;
  const rtype = String(status.run_type || "team").toLowerCase();
  const gate = state.gateCodeByRun.get(rid) || "--";
  const runState = String(status.state || "UNKNOWN").toUpperCase();
  const tone = statusTone(runState, rtype, rid);

  if ($("header-gate-code")) $("header-gate-code").textContent = gate;
  const fullTitle = (detail.prompt ? detail.prompt.replace(/\s+/g, " ").trim() : "") || rid;
  if ($("header-run-title")) {
    $("header-run-title").textContent = shortenRunTitle(fullTitle, rid, 96);
    $("header-run-title").title = fullTitle;
  }

  const startedAt = status.started_at ? `Started ${formatShortTime(status.started_at)}` : "Started --";
  const modeLabel =
    isBaselineRunType(rtype)
      ? "Mode: Single-Agent Baseline"
      : isFaultRunId(rid)
        ? "Mode: Fault-Injection Drill"
        : "Mode: Multi-Agent Team";
  const runtimeLabel = isRunActive(runState)
    ? `Live · ${status.phase || runState}`
    : `Runtime: ${formatClockDuration(detail.latency_sec)}`;
  if ($("header-run-meta")) {
    $("header-run-meta").textContent = `${startedAt} · ${modeLabel} · ${runtimeLabel}`;
  }

  const circleEl = $("run-title-icon");
  if (circleEl) {
    circleEl.className = `run-circle-ic is-${tone}`;
    const useRef = tone === "fault" ? "#ic-cross" : tone === "live" ? "#ic-loop" : tone === "warn" ? "#ic-info" : "#ic-check";
    circleEl.innerHTML = `<svg class="ic ic-xs"><use href="${useRef}"/></svg>`;
  }

  const pill = $("header-verdict-pill");
  const pillText = $("header-verdict-text");
  if (pill && pillText) {
    pill.className = `status-badge is-${tone}`;
    let pillIcon = "#ic-check";
    if (isRunActive(runState)) {
      pillIcon = "#ic-loop";
      pillText.textContent = `Running · ${Math.round((status.progress || 0) * 100)}%`;
    } else if (runState === "FAILED") {
      pillIcon = "#ic-cross";
      pillText.textContent = "Failed";
    } else if (runState === "CANCELLED") {
      pillIcon = "#ic-stop";
      pillText.textContent = "Cancelled";
    } else if (audit && audit.unbacked_figures_count > 0) {
      pill.className = "status-badge is-warn";
      pillIcon = "#ic-info";
      pillText.textContent = `${audit.unbacked_figures_count} Unbacked`;
    } else {
      pillIcon = tone === "verified" ? "#ic-check" : tone === "warn" ? "#ic-info" : "#ic-stack";
      pillText.textContent = friendlyRunLabel(runState, rtype, rid);
    }
    pill.querySelector("use")?.setAttribute("href", pillIcon);
  }

  const cancelBtn = $("btn-cancel-run");
  if (cancelBtn) {
    if (isRunActive(runState) && state.capabilities.can_cancel) cancelBtn.removeAttribute("hidden");
    else cancelBtn.setAttribute("hidden", "");
  }

  const backups = detail.backups || [];
  const backupInd = $("backup-indicator");
  if (backups.length > 0 && backupInd) {
    $("backup-text").textContent = `${backups.length} BACKUP${backups.length > 1 ? "S" : ""}`;
    backupInd.removeAttribute("hidden");
  } else {
    backupInd?.setAttribute("hidden", "");
  }

  const totalScadg =
    (snap.prompt_facts?.length || 0) +
    (snap.evidence?.length || 0) +
    (snap.figures?.length || 0) +
    (snap.claims?.length || 0) +
    (snap.assumptions?.length || 0) +
    (snap.decisions?.length || 0) +
    (snap.constraints?.length || 0);
  const totalRework = (snap.rejections?.length || 0) + (snap.patches?.length || 0);

  $("count-dag").textContent = `(${snap.tasks?.length || 0})`;
  $("count-scadg").textContent = `(${totalScadg})`;
  $("count-comms").textContent = `(${detail.messages?.length || 0})`;
  $("count-rework").textContent = `(${totalRework})`;

  const isBaselineRawTool =
    String(status.run_type || "").toLowerCase() === "baseline" &&
    /^\s*(?:```(?:json)?\s*)?\{\s*"(?:tool|tool_calls)"\s*:/.test(detail.final_answer || "");
  const alertEl = $("run-alert-banner");
  if (alertEl) {
    if (runState === "FAILED" || runState === "CANCELLED" || isBaselineRawTool) {
      alertEl.className = `alert-band ${runState === "CANCELLED" ? "alert-warn" : "alert-error"}`;
      const alertLabel = isBaselineRawTool ? "MALFORMED TOOL OUTPUT" : runState;
      const alertMsg = isBaselineRawTool
        ? "Single-Agent Baseline emitted raw unparsed tool-call JSON instead of a finished answer."
        : status.error || "Run did not finish cleanly.";
      alertEl.innerHTML = `
        <div><strong>${escapeHtml(alertLabel)}:</strong> ${escapeHtml(alertMsg)}</div>
        <button type="button" class="btn-outline-sm" id="btn-alert-relaunch">Re-launch Prompt</button>`;
      alertEl.removeAttribute("hidden");
      $("btn-alert-relaunch")?.addEventListener("click", () => openLaunchDialog(detail.prompt || ""));
    } else {
      alertEl.setAttribute("hidden", "");
      alertEl.innerHTML = "";
    }
  }
}

function renderRunsOverview() {
  const stepperEl = $("runs-stepper");
  const miniDagEl = $("runs-mini-dag");
  const eventsEl = $("runs-live-events");
  const summaryDl = $("runs-summary-dl");
  const modelDl = $("runs-model-dl");
  const ansCard = $("runs-overview-answer-card");
  const ansMd = $("overview-answer-markdown");
  const trustBadges = $("overview-trust-badges");

  const detail = state.detail;
  if (!detail) {
    if (stepperEl) stepperEl.innerHTML = "";
    if (miniDagEl) miniDagEl.innerHTML = '<p class="empty-lead">Select or launch a run to inspect its verification DAG.</p>';
    if (eventsEl) eventsEl.innerHTML = '<p class="empty-lead">No events recorded.</p>';
    if (summaryDl) summaryDl.innerHTML = "";
    if (modelDl) modelDl.innerHTML = "";
    ansCard?.setAttribute("hidden", "");
    return;
  }

  const status = detail.status || {};
  const snap = detail.snapshot || {};
  const audit = detail.prose_audit || null;
  const runState = String(status.state || "PENDING").toUpperCase();
  const running = isRunActive(runState);
  const failed = runState === "FAILED" || runState === "CANCELLED";
  const isBaseline = String(status.run_type || "team").toLowerCase() === "baseline";

  const tasks = snap.tasks || [];
  const evidence = snap.evidence || [];
  const figures = snap.figures || [];
  const claims = snap.claims || [];
  const rejections = snap.rejections || [];
  const events = detail.events || [];

  const hasPlan = tasks.length > 0 || (snap.prompt_facts || []).length > 0;
  const hasEvidence = evidence.length > 0 || figures.length > 0;
  const allTasksDone =
    tasks.length > 0 &&
    tasks.every((t) => ["VERIFIED", "BACKED_OFF", "FAILED", "CANCELLED"].includes(String(t.status || "").toUpperCase()));

  // 1. 4-Step Verification Stepper
  const p1Cls = failed && !hasPlan ? "is-fault" : hasPlan || !running ? "is-done" : "is-active";
  const p2Cls =
    hasEvidence || allTasksDone || runState === "COMPLETED"
      ? "is-done"
      : running && hasPlan
        ? "is-active"
        : failed
          ? "is-fault"
          : "";
  const p3Cls =
    runState === "COMPLETED" || (allTasksDone && !running)
      ? "is-done"
      : runState === "AUDITING"
        ? "is-active"
        : failed && hasPlan
          ? "is-fault"
          : "";
  const p4Cls =
    runState === "COMPLETED"
      ? "is-final-done"
      : failed
        ? "is-fault"
        : runState === "SYNTHESIZING"
          ? "is-active"
          : "";

  const stepItems = [
    {
      label: "Plan",
      sub: tasks.length > 0 ? `(${tasks.length} task${tasks.length === 1 ? "" : "s"})` : failed ? "(failed)" : running ? "(planning…)" : "(direct)",
      cls: p1Cls,
      ic: "#ic-stack",
    },
    {
      label: "Evidence",
      sub: `(${evidence.length + figures.length} proof${evidence.length + figures.length === 1 ? "" : "s"})`,
      cls: p2Cls,
      ic: "#ic-check",
    },
    {
      label: "Audit",
      sub: rejections.length > 0 ? `(${rejections.length} caught)` : runState === "COMPLETED" ? "(clean)" : "(pending)",
      cls: p3Cls,
      ic: "#ic-shield",
    },
    {
      label: "Verified",
      sub: detail.latency_sec ? `(${Math.round(detail.latency_sec)}s)` : running ? "(live)" : `(${runState.toLowerCase()})`,
      cls: p4Cls,
      ic: "#ic-check",
    },
  ];
  if (stepperEl) {
    stepperEl.innerHTML = stepItems
      .map(
        (st) => `
        <div class="step-node-item ${st.cls}">
          <span class="step-circle" aria-hidden="true">
            <svg class="ic ic-xs"><use href="${st.cls === "is-fault" ? "#ic-cross" : st.ic}"/></svg>
          </span>
          <span class="step-label">${escapeHtml(st.label)}</span>
          <span class="step-sub">${escapeHtml(st.sub)}</span>
        </div>`,
      )
      .join("");
  }

  // 2. Mini Execution DAG Flow
  if (miniDagEl) {
    const taskPills =
      tasks.length > 0
        ? tasks
            .map((t, idx) => {
              const tState = String(t.status || "PENDING").toUpperCase();
              const tTone = statusTone(tState);
              const badgeText =
                tState === "VERIFIED"
                  ? "✓ Done"
                  : tState === "BACKED_OFF"
                    ? "Conservative"
                    : tState === "FAILED"
                      ? "✕ Failed"
                      : isRunActive(tState)
                        ? "Live"
                        : "Queued";
              const shortTitle = (t.title || t.task_id || "").slice(0, 32);
              return `
                <button type="button" class="mini-task-pill is-${escapeHtml(tTone)}" data-inspect-id="${escapeHtml(t.task_id)}" data-jump-run-tab="execution">
                  <span>S${idx + 1} · ${escapeHtml(shortTitle)}</span>
                  <span class="${badgeClassForStatus(tState)}">${escapeHtml(badgeText)}</span>
                </button>`;
            })
            .join("")
        : `<div class="mini-task-pill is-${failed ? "fault" : "muted"}"><span>${isBaseline ? "Single-Agent ReAct Loop" : failed ? "Lead Planner Halted" : "Awaiting DAG Tasks"}</span><span>${escapeHtml(friendlyRunLabel(runState))}</span></div>`;

    const auditLbl = isBaseline ? "Symmetric" : status.profile === "low_mem" ? "Merged Blind" : "3x Blind";
    const taskCountLbl = tasks.length === 1 ? "1 task" : `${tasks.length || 0} tasks`;
    miniDagEl.innerHTML = `
      <div class="mini-dag-flow">
        <div class="mini-dag-box">
          ${isBaseline ? "Baseline Runner" : "Lead Architect"}
          <small>${isBaseline ? "Direct Loop" : escapeHtml(taskCountLbl)}</small>
        </div>
        <span class="mini-dag-connector" aria-hidden="true">→</span>
        <div class="mini-dag-tasks-col">${taskPills}</div>
        <span class="mini-dag-connector" aria-hidden="true">→</span>
        <div class="mini-dag-box is-sandbox">
          Sandbox
          <small>Python · SymPy · Z3</small>
        </div>
        <span class="mini-dag-connector" aria-hidden="true">→</span>
        <div class="mini-dag-box ${failed ? "is-fault" : "is-audit"}">
          Audit
          <small>${escapeHtml(auditLbl)}</small>
        </div>
      </div>`;
  }

  // 3. Live Events
  if (eventsEl) {
    const recentEv = events.slice(-6).reverse();
    if (recentEv.length === 0) {
      eventsEl.innerHTML = '<p class="empty-lead">No runtime events recorded yet.</p>';
    } else {
      eventsEl.innerHTML = recentEv
        .map((e) => {
          const evType = String(e.type || "");
          const evTitle = formatEventType(evType);
          const evCls = eventTagClass(evType);
          return `
          <div class="live-event-row">
            <span class="live-event-ts">${escapeHtml(formatShortTime(e.created_at))}</span>
            <span class="live-event-ic" aria-hidden="true"><svg class="ic ic-xs"><use href="#ic-play"/></svg></span>
            <span class="live-event-msg"><span class="live-event-tag ${evCls}">${escapeHtml(evTitle)}</span>${escapeHtml(summarizeEvent(e))}</span>
          </div>`;
        })
        .join("");
    }
  }

  // 4. Run Summary
  if (summaryDl) {
    const verifiedClaims = claims.filter((c) => String(c.status || "").toUpperCase() === "VERIFIED").length;
    const totalClaims = claims.length;
    const backedOffTasks = tasks.filter((t) => String(t.status || "").toUpperCase() === "BACKED_OFF").length;
    const verifiedTasks = tasks.filter((t) => String(t.status || "").toUpperCase() === "VERIFIED").length;
    const auditBadge = failed
      ? '<span class="badge badge-fault">Failed</span>'
      : rejections.length > 0
        ? `<span class="badge badge-warn">${rejections.length} Caught</span>`
        : '<span class="badge badge-verified">Clean Pass</span>';

    const claimsLabel =
      totalClaims > 0 && verifiedClaims === 0 && backedOffTasks > 0
        ? "Tasks Outcome"
        : "Claims Verified";
    const claimsValue =
      totalClaims > 0
        ? verifiedClaims > 0
          ? `${verifiedClaims} / ${totalClaims}`
          : backedOffTasks > 0
            ? `${backedOffTasks} Backed Off (Conservative)`
            : `0 / ${totalClaims}`
        : `${verifiedTasks} / ${tasks.length} tasks`;

    summaryDl.innerHTML = `
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-check"/></svg><span>${claimsLabel}</span></dt>
        <dd>${escapeHtml(claimsValue)}</dd>
      </div>
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-shield"/></svg><span>Grounded Evidence</span></dt>
        <dd>${formatNumber(evidence.length + figures.length)}</dd>
      </div>
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-target"/></svg><span>Audit Status</span></dt>
        <dd>${auditBadge}</dd>
      </div>`;
  }

  // 5. Model & Tools
  if (modelDl) {
    modelDl.innerHTML = `
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-cpu"/></svg><span>Model</span></dt>
        <dd>${escapeHtml(status.model || "--")}</dd>
      </div>
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-settings"/></svg><span>Verification</span></dt>
        <dd>Python · SymPy · Z3</dd>
      </div>
      <div class="kv-row">
        <dt><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-stack"/></svg><span>LLM Calls / Tokens</span></dt>
        <dd>${formatCallCount(status.llm_calls)} · ${formatNumber((status.input_tokens || 0) + (status.output_tokens || 0))} tokens</dd>
      </div>`;
  }

  // 6. Synthesized Answer Card on Overview
  if (ansCard && ansMd) {
    if (detail.final_answer) {
      ansMd.innerHTML = renderMarkdown(detail.final_answer, state.nodeIndex);
      if (trustBadges) {
        const chips = [];
        if (audit) {
          const clean = audit.unbacked_figures_count === 0 && audit.unverified_urls_count === 0;
          const badgeTxt =
            audit.extracted_figures_count === 0 && clean
              ? "All Claims Grounded"
              : `${audit.unbacked_figures_count}/${audit.extracted_figures_count} unbacked`;
          chips.push(
            `<span class="badge ${clean ? "badge-verified" : "badge-fault"}">${escapeHtml(badgeTxt)}</span>`,
          );
        }
        trustBadges.innerHTML = chips.join("");
      }
      ansCard.removeAttribute("hidden");
    } else {
      ansCard.setAttribute("hidden", "");
    }
  }
}

/* ---------- Run Concourse Archive List & Delete ---------- */
function syncDeleteButtonState() {
  const btn = $("btn-delete-run");
  const lbl = $("btn-delete-run-label");
  if (!btn || !lbl) return;
  const rid = state.activeRunId;
  btn.disabled = !rid;
  const confirming = Boolean(rid && state.pendingDeleteRunId === rid);
  btn.classList.toggle("confirming", confirming);
  lbl.textContent = confirming ? "Confirm Delete?" : "Delete";
}

async function handleDeleteRunClick(runId) {
  if (!runId) return;
  if (state.pendingDeleteRunId !== runId) {
    state.pendingDeleteRunId = runId;
    if (state.pendingDeleteTimer) clearTimeout(state.pendingDeleteTimer);
    state.pendingDeleteTimer = setTimeout(() => {
      if (state.pendingDeleteRunId === runId) {
        state.pendingDeleteRunId = null;
        renderRunConcourse();
        syncDeleteButtonState();
      }
    }, 3500);
    renderRunConcourse();
    syncDeleteButtonState();
    return;
  }

  state.pendingDeleteRunId = null;
  if (state.pendingDeleteTimer) {
    clearTimeout(state.pendingDeleteTimer);
    state.pendingDeleteTimer = null;
  }
  try {
    if (state.activeRunId === runId) closeSse();
    await apiJson(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
    state.runs = state.runs.filter((r) => r.run_id !== runId);
    assignGateCodes(state.runs);
    if (state.activeRunId === runId) {
      state.activeRunId = null;
      state.detail = null;
    }
    renderRunConcourse();
    renderUserRecentRuns();
    populateObsRunSelect();
    populateCompareSelects();
    if (state.runs.length > 0 && !state.activeRunId) {
      await selectRun(state.runs[0].run_id);
    } else if (state.runs.length === 0) {
      renderEmptyState();
    }
    syncDeleteButtonState();
    showToast(`Deleted run ${runId}`);
  } catch (err) {
    syncDeleteButtonState();
    showToast(`Delete failed: ${err.message}`);
  }
}

function renderRunConcourse() {
  const list = $("run-list");
  const totalEl = $("runs-total-count");
  if (!list) return;

  const q = state.runSearch.trim().toLowerCase();
  const filtered = state.runs.filter((r) => {
    const rtype = String(r.run_type || "team").toLowerCase();
    if (state.runFilter !== "all" && rtype !== state.runFilter) return false;
    if (!q) return true;
    const hay = `${r.run_id} ${r.prompt_preview || ""} ${r.model || ""} ${r.state || ""}`.toLowerCase();
    return hay.includes(q);
  });

  if (totalEl) totalEl.textContent = `(${filtered.length}/${state.runs.length})`;

  if (filtered.length === 0) {
    list.innerHTML = `<li class="empty-bay">No matching runs found.</li>`;
    return;
  }

  list.innerHTML = filtered
    .map((r) => {
      const rid = String(r.run_id);
      const rtype = String(r.run_type || "team").toLowerCase();
      const gate = state.gateCodeByRun.get(rid) || "--";
      const isSelected = rid === state.activeRunId;
      const title = r.prompt_preview || `${rtype.toUpperCase()} Run`;
      const lat = formatLatency(r.latency_sec);
      const calls = formatCallCount(r.llm_calls ?? 0);
      const confirming = state.pendingDeleteRunId === rid;
      const modeTag = isFaultRunId(rid) ? "FAULT" : isBaselineRunType(rtype) ? "BASE" : "TEAM";
      return `
        <li class="run-list-item">
          <button type="button" class="run-row-btn${isSelected ? " active" : ""}" data-run-id="${escapeHtml(rid)}" aria-current="${isSelected ? "true" : "false"}">
            <span class="run-gate-tile">${escapeHtml(gate)}</span>
            <span class="run-row-body">
              <span class="run-row-title">${escapeHtml(title)}</span>
              <span class="run-row-state">
                <span>${modeTag}</span>
                <span class="${badgeClassForStatus(r.state, rtype, rid)}">${escapeHtml(friendlyRunLabel(r.state, rtype, rid))}</span>
                <span>${escapeHtml(lat)}</span>
                <span>${escapeHtml(calls)}</span>
              </span>
            </span>
          </button>
          <button
            type="button"
            class="btn-run-delete${confirming ? " confirming" : ""}"
            data-delete-run="${escapeHtml(rid)}"
            aria-label="${confirming ? `Confirm delete run ${escapeHtml(rid)}` : `Delete run ${escapeHtml(rid)}`}"
          >
            ${confirming ? "<span>Confirm</span>" : '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-trash"/></svg>'}
          </button>
        </li>`;
    })
    .join("");
}

/* ---------- VIEW: Verdict / Proofs Bay ---------- */
function renderVerdictView() {
  const detail = state.detail;
  if (!detail) return;
  const status = detail.status || {};
  const snap = detail.snapshot || {};
  const audit = detail.prose_audit;

  $("verdict-prompt-body").textContent = detail.prompt || "(No prompt recorded for this run)";
  const promptBodyEl = $("verdict-prompt-body");
  const promptBtnEl = $("btn-prompt-toggle");
  const promptHintEl = $("prompt-toggle-hint");
  if (promptBodyEl && promptBtnEl) {
    const manualExpanded = state.promptToggledByRun.get(detail.run_id);
    const shouldExpand =
      manualExpanded !== undefined
        ? manualExpanded
        : isRunActive(status.state) || !detail.final_answer || status.state === "FAILED";
    if (shouldExpand) {
      promptBodyEl.removeAttribute("hidden");
      promptBtnEl.setAttribute("aria-expanded", "true");
      if (promptHintEl) promptHintEl.textContent = "Hide";
    } else {
      promptBodyEl.setAttribute("hidden", "");
      promptBtnEl.setAttribute("aria-expanded", "false");
      if (promptHintEl) promptHintEl.textContent = "Show";
    }
  }

  const liveBoard = $("verdict-live-board");
  if (isRunActive(status.state)) {
    const pct = Math.max(4, Math.min(100, Math.round((status.progress || 0) * 100)));
    const elapsedSec = status.started_at
      ? Math.max(0, Math.floor((Date.now() - Date.parse(status.started_at)) / 1000))
      : 0;
    const tail = (detail.events || []).slice(-6).reverse();
    liveBoard.innerHTML = `
      <div class="flap-header">
        <span>LIVE EXECUTION · ${escapeHtml(status.state)} (${escapeHtml(status.phase || "running")}) · <span id="live-elapsed">${escapeHtml(formatLatency(elapsedSec))} elapsed</span></span>
        <span>${pct}% · ${formatNumber(status.llm_calls)} CALLS · ${formatNumber(status.input_tokens + status.output_tokens)} TOKENS</span>
      </div>
      <div class="flap-progress-track"><div class="flap-progress-fill" style="width:${pct}%"></div></div>
      <div class="flap-events-tail">
        ${tail
          .map(
            (e) =>
              `<div class="flap-slat-row">[${escapeHtml(formatShortTime(e.created_at))}] <strong>${escapeHtml(e.type)}</strong> — ${escapeHtml(summarizeEvent(e))}</div>`,
          )
          .join("")}
      </div>`;
    liveBoard.removeAttribute("hidden");
  } else {
    liveBoard.setAttribute("hidden", "");
    liveBoard.innerHTML = "";
  }

  const summaryEl = $("verdict-audit-summary");
  if (audit) {
    const fN = audit.extracted_figures_count;
    const aN = audit.assumption_markers;
    const gN = audit.gap_markers;
    summaryEl.textContent = `${fN} figure${fN === 1 ? "" : "s"} · ${audit.unbacked_figures_count} unbacked · ${aN} assumption${aN === 1 ? "" : "s"} · ${gN} gap${gN === 1 ? "" : "s"}`;
  } else {
    summaryEl.textContent = `${formatNumber(status.input_tokens)} in / ${formatNumber(status.output_tokens)} out tokens`;
  }

  const delivEl = $("verdict-deliverables");
  const patches = snap.patches || [];
  const diffs = detail.patch_diffs || {};
  if (delivEl) {
    if (patches.length > 0) {
      delivEl.innerHTML = `
        <h3 class="sub-heading">Workspace Deliverables (${patches.length})</h3>
        <div class="anchor-chip-row">
          ${patches
            .map((p) => {
              const d = diffs[p.patch_id] || {};
              const stats = d.additions || d.deletions ? `+${d.additions ?? 0}/-${d.deletions ?? 0}` : "new";
              return `
                <button type="button" class="deliverable-chip" data-jump-patch="${escapeHtml(p.patch_id)}">
                  <code>${escapeHtml(p.relative_path)}</code>
                  <span class="mono-meta">${escapeHtml(stats)}</span>
                  <span class="${p.applied ? "badge badge-verified" : "badge badge-warn"}">${p.applied ? "APPLIED" : "STAGED"}</span>
                </button>`;
            })
            .join("")}
        </div>`;
      delivEl.removeAttribute("hidden");
    } else {
      delivEl.setAttribute("hidden", "");
      delivEl.innerHTML = "";
    }
  }

  const mdEl = $("verdict-markdown");
  if (detail.final_answer) {
    mdEl.innerHTML = renderMarkdown(detail.final_answer, state.nodeIndex);
  } else if (isRunActive(status.state)) {
    mdEl.innerHTML = '<p class="mono-meta">Waiting for specialist verification and synthesis…</p>';
  } else {
    mdEl.innerHTML =
      '<div class="empty-bay"><p class="empty-lead">No final synthesized answer was recorded for this run. Check Logs or Overview for error details.</p></div>';
  }

  const bar = $("verdict-figures-bar");
  const chipList = $("verdict-figures-list");
  const inactiveStatuses = new Set(["REJECTED", "SUPERSEDED", "STALE", "DISPUTED"]);
  const allFigs = snap.figures || [];
  const activeFigs = allFigs.filter((f) => !inactiveStatuses.has(String(f.status || "").toUpperCase()));
  const chosenFigs = activeFigs.length > 0 ? activeFigs : allFigs;

  const seenEvKeys = new Set();
  const dedupedEv = [];
  for (const e of snap.evidence || []) {
    const locKey = `${e.source_type || ""}::${e.locator || e.url || e.id}`;
    if (e.locator && seenEvKeys.has(locKey)) continue;
    seenEvKeys.add(locKey);
    dedupedEv.push(e);
  }

  const anchors = [
    ...chosenFigs.map((f) => ({
      id: f.id,
      label: formatFigureChipLabel(f),
      tag: f.origin || "FIGURE",
    })),
    ...dedupedEv.map((e) => ({
      id: e.id,
      label: e.locator || e.source_type,
      tag: e.source_type,
    })),
  ];

  if (anchors.length > 0) {
    chipList.innerHTML = anchors
      .map((a) => {
        const cleanLbl = a.label.replace(/\s+/g, " ").trim();
        const shortLbl = cleanLbl.length > 40 ? `${cleanLbl.slice(0, 39).trimEnd()}…` : cleanLbl;
        return `
          <button type="button" class="anchor-btn" data-inspect-id="${escapeHtml(a.id)}">
            <code>@${escapeHtml(a.id)}</code>
            <span>${escapeHtml(shortLbl)}</span>
            <span class="badge">${escapeHtml(a.tag)}</span>
          </button>`;
      })
      .join("");
    bar.removeAttribute("hidden");
  } else {
    bar.setAttribute("hidden", "");
    chipList.innerHTML = "";
  }
}

/* ---------- VIEW: Command DAG ---------- */
function wrapSvgLines(text, maxChars = 28, maxLines = 2) {
  const words = String(text || "").trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [""];
  const lines = [];
  let cur = "";
  for (const word of words) {
    const candidate = cur ? `${cur} ${word}` : word;
    if (candidate.length <= maxChars) {
      cur = candidate;
    } else if (lines.length + 1 < maxLines) {
      if (cur) lines.push(cur);
      cur = word.length > maxChars ? word.slice(0, maxChars - 1) + "…" : word;
    } else {
      const spaceLeft = maxChars - cur.length - (cur ? 2 : 1);
      if (spaceLeft > 2) {
        cur = `${cur ? cur + " " : ""}${word.slice(0, spaceLeft)}…`;
      } else {
        cur = cur.replace(/[.,;:\s]+$/, "") + "…";
      }
      break;
    }
  }
  if (cur && lines.length < maxLines) lines.push(cur);
  return lines;
}

function renderDagView() {
  const detail = state.detail;
  const tasks = detail?.snapshot?.tasks || [];
  const svg = $("dag-svg");
  const wrap = $("dag-canvas-wrap");
  const empty = $("dag-empty");
  const taskCard = $("dag-task-detail-card");

  if (tasks.length === 0) {
    wrap?.setAttribute("hidden", "");
    empty.innerHTML =
      '<p class="empty-lead">No decomposed DAG tasks recorded for this run (single-agent baselines and failed pre-plan runs have no DAG nodes).</p>';
    empty.removeAttribute("hidden");
    taskCard?.setAttribute("hidden", "");
    return;
  }

  wrap?.removeAttribute("hidden");
  empty.setAttribute("hidden", "");

  const byId = new Map(tasks.map((t) => [t.task_id, t]));
  const waveOf = new Map();
  const getWave = (tid, seen = new Set()) => {
    if (waveOf.has(tid)) return waveOf.get(tid);
    if (seen.has(tid)) return 0;
    seen.add(tid);
    const t = byId.get(tid);
    if (!t || !t.depends_on || t.depends_on.length === 0) {
      waveOf.set(tid, 0);
      return 0;
    }
    let maxParent = 0;
    for (const dep of t.depends_on) {
      if (byId.has(dep)) maxParent = Math.max(maxParent, getWave(dep, seen) + 1);
    }
    waveOf.set(tid, maxParent);
    return maxParent;
  };
  tasks.forEach((t) => getWave(t.task_id));

  const waves = new Map();
  for (const t of tasks) {
    const w = waveOf.get(t.task_id) || 0;
    if (!waves.has(w)) waves.set(w, []);
    waves.get(w).push(t);
  }
  const sortedWaveKeys = [...waves.keys()].sort((a, b) => a - b);

  const boxW = 282;
  const boxH = 100;
  const colGap = 48;
  const rowGap = 14;
  const padX = 16;
  const padY = 28;

  const maxRows = Math.max(...sortedWaveKeys.map((w) => waves.get(w).length), 1);
  const svgW = Math.max(640, padX * 2 + sortedWaveKeys.length * boxW + (sortedWaveKeys.length - 1) * colGap);
  const svgH = Math.max(200, padY + maxRows * boxH + (maxRows - 1) * rowGap + 18);

  const pos = new Map();
  sortedWaveKeys.forEach((w, colIdx) => {
    const list = waves.get(w);
    const x = padX + colIdx * (boxW + colGap);
    list.forEach((t, rowIdx) => {
      const y = padY + rowIdx * (boxH + rowGap);
      pos.set(t.task_id, { x, y, task: t });
    });
  });

  const cs = getComputedStyle(document.documentElement);
  const cInk = cs.getPropertyValue("--ink").trim() || "#111827";
  const cMuted = cs.getPropertyValue("--ink-muted").trim() || "#6b7280";
  const cSurface = cs.getPropertyValue("--surface").trim() || "#ffffff";
  const cRule = cs.getPropertyValue("--border-strong").trim() || "#d1d5e5";
  const cBrand = cs.getPropertyValue("--brand").trim() || "#6347f5";
  const toneColors = {
    verified: cs.getPropertyValue("--sig-verified").trim() || "#047857",
    fault: cs.getPropertyValue("--sig-fault").trim() || "#dc2626",
    live: cs.getPropertyValue("--sig-live").trim() || "#2563eb",
    warn: cs.getPropertyValue("--sig-warn").trim() || "#b45309",
    muted: cMuted,
  };
  const toneBgs = {
    verified: cs.getPropertyValue("--sig-verified-bg").trim() || "#ecfdf5",
    fault: cs.getPropertyValue("--sig-fault-bg").trim() || "#fef2f2",
    live: cs.getPropertyValue("--sig-live-bg").trim() || "#eff6ff",
    warn: cs.getPropertyValue("--sig-warn-bg").trim() || "#fef3c7",
    muted: cs.getPropertyValue("--surface-alt").trim() || "#f8f9fc",
  };

  const parts = [];
  parts.push(
    `<defs><marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="${cRule}"/></marker></defs>`,
  );

  sortedWaveKeys.forEach((w, colIdx) => {
    const x = padX + colIdx * (boxW + colGap);
    parts.push(
      `<text x="${x}" y="20" fill="${cMuted}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">WAVE ${w + 1}</text>`,
    );
  });

  for (const t of tasks) {
    const dst = pos.get(t.task_id);
    if (!dst) continue;
    for (const dep of t.depends_on || []) {
      const src = pos.get(dep);
      if (!src) continue;
      const x1 = src.x + boxW;
      const y1 = src.y + boxH / 2;
      const x2 = dst.x - 4;
      const y2 = dst.y + boxH / 2;
      const midX = x1 + (x2 - x1) / 2;
      parts.push(
        `<path d="M ${x1} ${y1} L ${midX} ${y1} L ${midX} ${y2} L ${x2} ${y2}" fill="none" stroke="${cRule}" stroke-width="2" marker-end="url(#dag-arrow)"/>`,
      );
    }
  }

  for (const [tid, { x, y, task }] of pos.entries()) {
    const tone = statusTone(task.status);
    const sigColor = toneColors[tone] || cRule;
    const sigBg = toneBgs[tone] || cSurface;
    const isSel = state.inspectedNodeId === tid;
    const statusLabel = String(task.status || "PENDING");
    const pillW = Math.max(72, statusLabel.length * 7.6 + 14);
    const titleLines = wrapSvgLines(task.title || tid, 27, 2);
    const metaLine = `${String(task.meta_skill || "specialist").slice(0, 24)} · ${task.assigned_agent || "spec"} · rw ${task.rework_count ?? 0}`;
    parts.push(`
      <g class="dag-node-group${isSel ? " selected" : ""}" tabindex="0" role="button" data-inspect-id="${escapeHtml(tid)}" aria-label="Task ${escapeHtml(tid)}: ${escapeHtml(task.title || "")}, status ${escapeHtml(statusLabel)}">
        <rect class="dag-node-box" x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="10" fill="${cSurface}" stroke="${isSel ? cBrand : cRule}" stroke-width="${isSel ? "2.6" : "1.5"}"/>
        <text x="${x + 12}" y="${y + 24}" fill="${cInk}" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700">${escapeHtml(tid)}</text>
        <rect x="${x + boxW - pillW - 10}" y="${y + 10}" width="${pillW}" height="20" rx="6" fill="${sigBg}" stroke="${sigColor}" stroke-width="1"/>
        <text x="${x + boxW - pillW / 2 - 10}" y="${y + 23.5}" text-anchor="middle" fill="${sigColor}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700">${escapeHtml(statusLabel)}</text>
        <text x="${x + 12}" y="${y + 49}" fill="${cInk}" font-family="Barlow, sans-serif" font-size="14" font-weight="700">${escapeHtml(titleLines[0] || "")}</text>
        ${titleLines[1] ? `<text x="${x + 12}" y="${y + 66}" fill="${cInk}" font-family="Barlow, sans-serif" font-size="14" font-weight="700">${escapeHtml(titleLines[1])}</text>` : ""}
        <text x="${x + 12}" y="${y + 90}" fill="${cMuted}" font-family="JetBrains Mono, monospace" font-size="10">${escapeHtml(metaLine)}</text>
      </g>
    `);
  }

  svg.setAttribute("viewBox", `0 0 ${svgW} ${svgH}`);
  svg.setAttribute("width", String(svgW));
  svg.setAttribute("height", String(svgH));
  svg.innerHTML = parts.join("");

  const inspectedTask = state.inspectedNodeId && state.nodeIndex.get(state.inspectedNodeId)?.kind === "task"
    ? state.nodeIndex.get(state.inspectedNodeId)
    : null;
  if (taskCard) {
    if (inspectedTask) {
      const r = inspectedTask.raw;
      taskCard.innerHTML = `
        <div class="card-head-row">
          <h3 class="card-title">Selected Task · ${escapeHtml(inspectedTask.id)}</h3>
          <span class="${badgeClassForStatus(inspectedTask.status)}">${escapeHtml(inspectedTask.status)}</span>
        </div>
        <p style="margin:0 0 10px;">${escapeHtml(r.objective || r.title || "")}</p>
        <div class="plate-kv-grid">
          <div class="plate-kv"><span class="plate-kv-label">Meta-Skill</span><span class="plate-kv-val">${escapeHtml(r.meta_skill || "--")}</span></div>
          <div class="plate-kv"><span class="plate-kv-label">Assigned Agent</span><span class="plate-kv-val">${escapeHtml(r.assigned_agent || "--")}</span></div>
          <div class="plate-kv"><span class="plate-kv-label">Rework Cycles</span><span class="plate-kv-val">${escapeHtml(r.rework_count ?? 0)}</span></div>
          <div class="plate-kv"><span class="plate-kv-label">Depends On</span><span class="plate-kv-val">${escapeHtml((r.depends_on || []).join(", ") || "None")}</span></div>
        </div>`;
      taskCard.removeAttribute("hidden");
    } else {
      taskCard.setAttribute("hidden", "");
    }
  }
}

/* ---------- VIEW: SCADG Interactive Graph & Ledger (Screen 3) ---------- */
function summarizeNode(entry) {
  const r = entry.raw;
  if (entry.kind === "prompt_fact") return r.quote || "";
  if (entry.kind === "evidence") return r.quote_or_stdout || r.url || r.locator || "";
  if (entry.kind === "figure") {
    const label = r.raw_text || `${r.value ?? ""} ${r.unit || ""}`.trim();
    return `${label} — ${r.entity || ""} ${r.metric || ""}`.trim();
  }
  if (entry.kind === "claim") return r.text || "";
  if (entry.kind === "assumption") return `${r.statement || ""} (flip: ${r.sensitivity_threshold || "n/a"})`;
  if (entry.kind === "decision") {
    const conds = Array.isArray(r.conditional_on)
      ? r.conditional_on.join(", ")
      : r.condition || "";
    return `${r.action || r.recommendation || ""}${conds ? ` [conditional: ${conds}]` : ""}`;
  }
  if (entry.kind === "constraint") {
    const desc = r.description || r.rule || "";
    const expr = r.expression_py || "";
    return expr ? `${desc} (${expr})` : desc;
  }
  return JSON.stringify(r).slice(0, 120);
}

function shortNodeLabel(entry) {
  const r = entry.raw || {};
  let raw = entry.id;
  if (entry.kind === "figure") raw = String(r.raw_text || `${r.value ?? ""} ${r.unit || ""}`).trim();
  else if (entry.kind === "evidence") {
    raw = String(r.quote_or_stdout || r.locator || r.source_type || entry.id).replace(/^sandbox:\/\/[^/]+\//, "sbx:");
  } else if (entry.kind === "prompt_fact") raw = String(r.quote || entry.id);
  else if (entry.kind === "assumption") raw = String(r.statement || r.variable || entry.id);
  else if (entry.kind === "claim") raw = String(r.text || entry.id);
  else if (entry.kind === "decision") raw = String(r.action || r.recommendation || entry.id);
  else if (entry.kind === "constraint") raw = String(r.expression_py || r.description || entry.id);
  return raw.replace(/\[KNOWLEDGE_GAP\]\s*/gi, "Gap: ").replace(/\s+/g, " ").trim();
}

function renderScadgGraph(allNodes) {
  const svg = $("scadg-graph-svg");
  const wrap = $("scadg-graph-wrap");
  const empty = $("scadg-graph-empty");
  if (!svg || !wrap || !empty) return;

  if (!allNodes || allNodes.length === 0) {
    wrap.setAttribute("hidden", "");
    empty.innerHTML = '<p class="empty-lead">No SCADG proof nodes recorded for this run yet. Select a completed team run or check Logs.</p>';
    empty.removeAttribute("hidden");
    renderScadgSelectedCard();
    return;
  }

  wrap.removeAttribute("hidden");
  empty.setAttribute("hidden", "");

  // Ensure a valid SCADG node is selected (prefer verified or active proof node)
  let selectedId = state.inspectedNodeId;
  if (!selectedId || !state.nodeIndex.has(selectedId) || state.nodeIndex.get(selectedId)?.kind === "task") {
    selectedId =
      allNodes.find((n) => String(n.status || "").toUpperCase() === "VERIFIED")?.id ||
      allNodes.find((n) => n.kind === "evidence")?.id ||
      allNodes.find((n) => n.kind === "claim")?.id ||
      allNodes[0].id;
    state.inspectedNodeId = selectedId;
  }

  // Group into 4 clean epistemic columns from left to right
  const columns = [
    allNodes.filter((n) => n.kind === "prompt_fact" || n.kind === "assumption"),
    allNodes.filter((n) => n.kind === "evidence" || n.kind === "figure"),
    allNodes.filter((n) => n.kind === "claim" || n.kind === "constraint"),
    allNodes.filter((n) => n.kind === "decision"),
  ].filter((c) => c.length > 0);

  const boxW = 192;
  const boxH = 60;
  const colGap = 68;
  const rowGap = 16;
  const padX = 24;
  const padY = 20;

  const maxRows = Math.max(...columns.map((c) => c.length), 1);
  const svgH = Math.max(320, padY * 2 + maxRows * boxH + (maxRows - 1) * rowGap);
  const svgW = Math.max(680, padX * 2 + columns.length * boxW + Math.max(0, columns.length - 1) * colGap);
  const wrapW = Math.max(320, wrap.clientWidth - 20);
  state.scadgFitZoom = Math.max(0.45, Math.min(1, Number((wrapW / svgW).toFixed(2))));

  const pos = new Map();
  columns.forEach((col, cIdx) => {
    const colH = col.length * boxH + Math.max(0, col.length - 1) * rowGap;
    const startY = svgH > 480 ? padY : (svgH - colH) / 2;
    const x = padX + cIdx * (boxW + colGap);
    col.forEach((n, rIdx) => {
      pos.set(n.id, { x, y: startY + rIdx * (boxH + rowGap), node: n });
    });
  });

  const traceRoot = state.tracedNodeId && pos.has(state.tracedNodeId) ? state.tracedNodeId : selectedId;
  const { upstream, downstream } = computeTraceSets(traceRoot);
  const activePathNodes = new Set([traceRoot, ...upstream, ...downstream]);
  const shouldDimOffPath = pos.size > 1 && (Boolean(state.tracedNodeId) || activePathNodes.size < pos.size);

  const cs = getComputedStyle(document.documentElement);
  const cSurface = cs.getPropertyValue("--surface").trim() || "#ffffff";
  const cInk = cs.getPropertyValue("--ink").trim() || "#0f172a";
  const cBody = cs.getPropertyValue("--ink-body").trim() || "#334155";
  const cBorder = cs.getPropertyValue("--border-strong").trim() || "#cbd5e1";
  const cBrand = cs.getPropertyValue("--brand").trim() || "#6347f5";

  const kindPalette = {
    claim: { stroke: "#a78bfa", bg: "#f6f3ff", dot: "#6347f5", selBg: "#ede7ff" },
    constraint: { stroke: "#a78bfa", bg: "#f5f3ff", dot: "#7c3aed", selBg: "#ede9fe" },
    evidence: { stroke: "#6ee7b7", bg: "#ecfdf5", dot: "#10b981", selBg: "#d1fae5" },
    figure: { stroke: "#6ee7b7", bg: "#effcf6", dot: "#059669", selBg: "#d1fae5" },
    assumption: { stroke: "#93c5fd", bg: "#eff6ff", dot: "#2563eb", selBg: "#dbeafe" },
    prompt_fact: { stroke: "#93c5fd", bg: "#f0f7ff", dot: "#2563eb", selBg: "#dbeafe" },
    decision: { stroke: "#5eead4", bg: "#f0fdfa", dot: "#0d9488", selBg: "#ccfbf1" },
  };

  const parts = [];
  parts.push(`
    <defs>
      <marker id="scadg-arrow-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${cBorder}"/>
      </marker>
      <marker id="scadg-arrow-active" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${cBrand}"/>
      </marker>
    </defs>`);

  // Draw directional provenance edges (upstream -> child)
  for (const [childId, parents] of state.adjUpstream.entries()) {
    const dst = pos.get(childId);
    if (!dst) continue;
    for (const pid of parents) {
      const src = pos.get(pid);
      if (!src) continue;
      const x1 = src.x + boxW;
      const y1 = src.y + boxH / 2;
      const x2 = dst.x - 4;
      const y2 = dst.y + boxH / 2;
      const dx = Math.abs(x2 - x1) * 0.48;
      const onPath = activePathNodes.has(childId) && activePathNodes.has(pid);
      parts.push(
        `<path d="M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}" fill="none" stroke="${onPath ? cBrand : cBorder}" stroke-width="${onPath ? "2.2" : "1.4"}" opacity="${onPath ? "0.95" : "0.7"}" marker-end="url(#${onPath ? "scadg-arrow-active" : "scadg-arrow-muted"})"/>`,
      );
    }
  }

  for (const [nid, { x, y, node }] of pos.entries()) {
    const pal = kindPalette[node.kind] || { stroke: cBorder, bg: cSurface, dot: cBrand, selBg: cSurface };
    const isSel = nid === selectedId;
    const onPath = activePathNodes.has(nid);
    const fillCol = isSel ? pal.selBg : pal.bg;
    const strokeCol = isSel ? cBrand : pal.stroke;
    const shortTxt = shortNodeLabel(node);
    const lines = wrapSvgLines(shortTxt, 24, 2);
    const stUpper = String(node.status || "").toUpperCase();
    const statusChip =
      stUpper === "VERIFIED"
        ? "✓"
        : stUpper === "REJECTED"
          ? "✕"
          : stUpper === "BACKED_OFF"
            ? "•"
            : "";
    parts.push(`
      <g class="scadg-svg-node" tabindex="0" role="button" data-scadg-graph-id="${escapeHtml(nid)}" opacity="${onPath || !shouldDimOffPath ? "1" : "0.32"}" aria-label="${escapeHtml(nid)} (${escapeHtml(node.kind)})">
        <rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="12" fill="${fillCol}" stroke="${strokeCol}" stroke-width="${isSel ? "2.4" : "1.5"}"/>
        <circle cx="${x + 15}" cy="${y + 17}" r="4.8" fill="${pal.dot}"/>
        <text x="${x + 26}" y="${y + 20.5}" fill="${cInk}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700">${escapeHtml(nid)}</text>
        ${statusChip ? `<text x="${x + boxW - 14}" y="${y + 20}" text-anchor="end" fill="${stUpper === "VERIFIED" ? "#059669" : stUpper === "REJECTED" ? "#dc2626" : "#d97706"}" font-family="Barlow, sans-serif" font-size="11.5" font-weight="800">${statusChip}</text>` : ""}
        <text x="${x + 13}" y="${y + 37}" fill="${cInk}" font-family="Barlow, sans-serif" font-size="12" font-weight="600">${escapeHtml(lines[0] || "")}</text>
        ${lines[1] ? `<text x="${x + 13}" y="${y + 51}" fill="${cBody}" font-family="Barlow, sans-serif" font-size="11.5">${escapeHtml(lines[1])}</text>` : ""}
      </g>`);
  }

  const zoom = state.scadgZoom || 1;
  svg.setAttribute("viewBox", `0 0 ${svgW} ${svgH}`);
  svg.style.width = `${Math.round(svgW * zoom)}px`;
  svg.style.height = `${Math.round(svgH * zoom)}px`;
  svg.innerHTML = parts.join("");

  const focusPos = pos.get(traceRoot) || pos.get(selectedId);
  if (focusPos) {
    requestAnimationFrame(() => {
      const targetTop = Math.max(0, focusPos.y * zoom - wrap.clientHeight / 2 + (boxH * zoom) / 2);
      wrap.scrollTo({ top: targetTop, left: 0, behavior: "instant" });
    });
  }

  renderScadgSelectedCard();
}

function renderScadgSelectedCard() {
  const box = $("scadg-selected-card");
  if (!box) return;
  const nid = state.inspectedNodeId;
  const entry = nid ? state.nodeIndex.get(nid) : null;

  if (!entry || entry.kind === "task") {
    box.innerHTML =
      '<div class="empty-inspector"><p class="empty-lead">Click any node in the SCADG graph to inspect its claim, evidence links, verification script, and dependencies.</p></div>';
    return;
  }

  const kindNames = {
    claim: "Claim",
    evidence: "Evidence",
    figure: "Figure",
    assumption: "Assumption",
    prompt_fact: "Prompt Fact",
    decision: "Decision",
    constraint: "Constraint",
  };
  const r = entry.raw || {};
  const upIds = [...(state.adjUpstream.get(entry.id) || [])];
  const downIds = [...(state.adjDownstream.get(entry.id) || [])];
  const evIds = upIds.filter((uid) => {
    const k = state.nodeIndex.get(uid)?.kind;
    return k === "evidence" || k === "figure";
  });
  const depIds = upIds.filter((uid) => !evIds.includes(uid));
  const statement = summarizeNode(entry) || entry.id;

  const chipListHtml = (ids) =>
    ids.length > 0
      ? ids
          .map((cid) => `<button type="button" class="cite-chip" data-scadg-graph-id="${escapeHtml(cid)}">${escapeHtml(cid)}</button>`)
          .join(" ")
      : '<span class="mono-meta">None</span>';

  const verifText =
    entry.kind === "evidence"
      ? r.source_type || "Sandbox"
      : entry.kind === "constraint"
        ? "Python / Z3"
        : "Python, SymPy, Z3";

  const rawQuote = r.quote_or_stdout || r.expression_py || r.rationale || r.rationale_summary || "";
  const snippetHtml = rawQuote
    ? `<div class="scadg-sel-snippet"><span class="scadg-sel-snippet-label">Grounded Output / Proof</span><pre>${escapeHtml(String(rawQuote).slice(0, 260))}</pre></div>`
    : "";

  box.innerHTML = `
    <div class="scadg-sel-head">
      <span class="scadg-sel-badge-ic" aria-hidden="true"><svg class="ic ic-xs"><use href="#ic-check"/></svg></span>
      <span>${escapeHtml(entry.id)} — ${escapeHtml(kindNames[entry.kind] || entry.kind)}</span>
    </div>
    <p class="scadg-sel-statement">${escapeHtml(statement)}</p>
    <dl class="kv-list">
      <div class="kv-row">
        <dt>Status</dt>
        <dd><span class="${badgeClassForStatus(entry.status)}">${escapeHtml(friendlyRunLabel(entry.status))}</span></dd>
      </div>
      <div class="kv-row">
        <dt>Evidence</dt>
        <dd>${chipListHtml(evIds)}</dd>
      </div>
      <div class="kv-row">
        <dt>Verification</dt>
        <dd>${escapeHtml(verifText)}</dd>
      </div>
      <div class="kv-row">
        <dt>${depIds.length > 0 ? "Dependencies" : "Dependents"}</dt>
        <dd>${chipListHtml(depIds.length > 0 ? depIds : downIds)}</dd>
      </div>
    </dl>
    ${snippetHtml}
    <button type="button" class="scadg-sel-cta" data-open-node-modal="${escapeHtml(entry.id)}">
      <span>View Details</span>
      <svg class="ic ic-xs" aria-hidden="true"><use href="#ic-arrow-right"/></svg>
    </button>`;
}

function renderScadgView() {
  const lanesEl = $("scadg-lanes");
  const discEl = $("scadg-disclosure");
  const activeFilterRow = $("scadg-active-filters");
  const clearTraceBtn = $("btn-clear-trace");
  if (!lanesEl) return;

  const allNodes = [...state.nodeIndex.values()].filter((n) => n.kind !== "task");
  renderScadgGraph(allNodes);

  const q = state.scadgSearch.trim().toLowerCase();
  const filtered = allNodes.filter((n) => {
    if (state.scadgKind !== "all" && n.kind !== state.scadgKind) return false;
    if (state.scadgStatus !== "all" && String(n.status || "").toUpperCase() !== state.scadgStatus) {
      return false;
    }
    if (!q) return true;
    const hay = `${n.id} ${n.kind} ${n.tier} ${n.status} ${summarizeNode(n)}`.toLowerCase();
    return hay.includes(q);
  });

  if (discEl) {
    discEl.textContent = `(Showing ${filtered.length} of ${allNodes.length} nodes)`;
  }

  const chips = [];
  if (state.scadgKind !== "all") chips.push({ key: "kind", label: `Kind: ${state.scadgKind}` });
  if (state.scadgStatus !== "all") chips.push({ key: "status", label: `Status: ${state.scadgStatus}` });
  if (q) chips.push({ key: "search", label: `Query: "${state.scadgSearch}"` });

  if (chips.length > 0) {
    activeFilterRow.innerHTML =
      chips
        .map(
          (c) =>
            `<button type="button" class="filter-chip" data-clear-filter="${c.key}"><span>${escapeHtml(c.label)}</span><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-cross"/></svg></button>`,
        )
        .join("") +
      `<button type="button" class="btn-outline-sm" data-clear-filter="all">Reset Filters</button>`;
    activeFilterRow.removeAttribute("hidden");
  } else {
    activeFilterRow.setAttribute("hidden", "");
    activeFilterRow.innerHTML = "";
  }

  const traceActive = Boolean(state.tracedNodeId && state.nodeIndex.has(state.tracedNodeId));
  const { upstream, downstream } = traceActive
    ? computeTraceSets(state.tracedNodeId)
    : { upstream: new Set(), downstream: new Set() };

  lanesEl.classList.toggle("trace-active", traceActive);
  if (traceActive) clearTraceBtn?.removeAttribute("hidden");
  else clearTraceBtn?.setAttribute("hidden", "");

  if (filtered.length === 0) {
    lanesEl.innerHTML =
      '<div class="empty-bay"><p class="empty-lead">No SCADG nodes match the active filters.</p></div>';
    return;
  }

  const laneSpecs = [
    { key: "prompt_fact", title: "Prompt Facts (@P)" },
    { key: "evidence", title: "Tool & Sandbox Evidence (@E)" },
    { key: "figure", title: "Quantified Figures (@F)" },
    { key: "claim", title: "Claims & Analysis (@C)" },
    { key: "assumption", title: "Explicit Assumptions (@A)" },
    { key: "decision", title: "Decisions & Branches (@D)" },
    { key: "constraint", title: "Constraints (@K)" },
  ];

  const html = [];
  for (const lane of laneSpecs) {
    const items = filtered.filter((n) => n.kind === lane.key);
    if (items.length === 0) continue;
    const cards = items
      .map((n) => {
        const isRoot = traceActive && n.id === state.tracedNodeId;
        const isUp = traceActive && upstream.has(n.id);
        const isDown = traceActive && downstream.has(n.id);
        const cls = [
          "scadg-node-btn",
          isRoot ? "is-traced-root" : "",
          isUp || isDown ? "is-traced-link" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const traceTag = isRoot
          ? '<span class="scadg-trace-tag"><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-check"/></svg><span>ACTIVE ROOT</span></span>'
          : isUp
            ? '<span class="scadg-trace-tag"><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-arrow-up"/></svg><span>UPSTREAM SOURCE</span></span>'
            : isDown
              ? '<span class="scadg-trace-tag"><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-arrow-down"/></svg><span>DOWNSTREAM</span></span>'
              : "";
        return `
          <button type="button" class="${cls}" data-scadg-id="${escapeHtml(n.id)}">
            <span class="scadg-node-top">
              <span class="scadg-node-id">@${escapeHtml(n.id)}</span>
              <span class="${badgeClassForStatus(n.status)}">${escapeHtml(n.status)}</span>
            </span>
            <span class="scadg-node-text">${escapeHtml(summarizeNode(n))}</span>
            ${traceTag}
          </button>`;
      })
      .join("");

    html.push(`
      <section class="scadg-lane">
        <header class="scadg-lane-head">
          <span>${escapeHtml(lane.title)}</span>
          <span class="inline-count">(${items.length})</span>
        </header>
        <div class="scadg-node-grid">${cards}</div>
      </section>`);
  }

  lanesEl.innerHTML = html.join("");
}

/* ---------- VIEW: P2P Comms & Runtime Event Telemetry ---------- */
function formatEventType(evType) {
  const labels = {
    planning_started: "Planning Started",
    plan_compiled: "Plan Compiled",
    plan_created: "Plan Created",
    task_started: "Task Started",
    task_completed: "Task Completed",
    task_failed: "Task Failed",
    rework_dispatched: "Rework Dispatched",
    rework_triggered: "Rework Triggered",
    audit_rejected: "Audit Caught Issue",
    atms_invalidation: "ATMS Update",
    synthesis_completed: "Synthesis Ready",
    run_completed: "Run Completed",
    run_failed: "Run Failed",
    run_cancelled: "Run Cancelled",
    run_queued: "Run Queued",
    run_started: "Run Started",
  };
  if (labels[evType]) return labels[evType];
  return String(evType || "event")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function eventTagClass(evType) {
  const t = String(evType || "");
  if (t.includes("failed") || t.includes("rejected")) return "is-fault";
  if (t.includes("rework") || t.includes("invalidation") || t.includes("cancelled")) return "is-warn";
  if (t.includes("completed")) return "is-verified";
  return "";
}

function summarizeEvent(evt) {
  const p = evt?.payload || {};
  if (typeof p.error === "string" && p.error) return p.error;
  if (typeof p.detail === "string" && p.detail) {
    const fileTxt = Number(p.workspace_files) > 0 ? ` (${p.workspace_files} files)` : "";
    const prefix = p.mode ? `${p.mode}${fileTxt} — ` : "";
    return `${prefix}${p.detail}`;
  }
  if (Array.isArray(p.tasks) && p.tasks.length > 0) {
    const kind = p.decomposable ? "Parallel DAG" : "Unified task";
    const inv = p.invariants ? `, ${p.invariants} invariants` : "";
    const why = p.rationale ? ` — ${p.rationale}` : "";
    return `${kind} (${p.tasks.length}${inv}): ${p.tasks.join(" | ")}${why}`;
  }
  if (typeof p.phase === "string" && p.phase) return `Phase: ${p.phase}`;
  if (typeof p.rework_count === "number" && p.task_id) {
    return `${p.task_id} rework #${p.rework_count} (${p.ticket_count ?? 0} tickets)`;
  }
  if (Array.isArray(p.affected_tasks) && p.affected_tasks.length > 0) {
    return `ATMS invalidated ${p.affected_tasks.join(", ")} (wave ${p.wave ?? 1})`;
  }
  if (typeof p.reason === "string" && p.reason && p.task_id) {
    return `${p.task_id}: ${p.reason}`;
  }
  if (typeof p.task_id === "string" && p.task_id) return `${p.task_id} ${p.status || ""}`.trim();
  if (typeof p.node_id === "string" && p.node_id) return `@${p.node_id}`;
  if (typeof p.tool === "string" && p.tool) return `Tool ${p.tool}`;
  if (Array.isArray(p.applied_patches) && p.applied_patches.length > 0) {
    return `Applied patches: ${p.applied_patches.join(", ")}`;
  }
  if (typeof p.model === "string" && p.model) return `${p.run_type || ""} · ${p.model} (${p.profile || ""})`;
  if (typeof p.final_answer === "string") return `Verified answer compiled (${formatNumber(p.final_answer.length)} chars)`;
  if (typeof p.jail_root === "string") {
    const count = Array.isArray(p.applied_patches) ? p.applied_patches.length : 0;
    return count > 0
      ? `Applied ${count} workspace patch${count === 1 ? "" : "es"} in isolated root`
      : `Isolated workspace initialized`;
  }
  const readablePairs = Object.entries(p)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .slice(0, 4)
    .map(([k, v]) => {
      const label = k.replaceAll("_", " ");
      const val = Array.isArray(v) ? v.join(", ") : typeof v === "object" ? `${Object.keys(v).length} fields` : String(v);
      return `${label}: ${val}`;
    });
  if (readablePairs.length > 0) {
    const summary = readablePairs.join(" · ");
    return summary.length > 140 ? summary.slice(0, 137) + "…" : summary;
  }
  return "Runtime telemetry logged";
}

function renderCommsView() {
  const detail = state.detail;
  const msgs = detail?.messages || [];
  const events = detail?.events || [];
  const profile = detail?.status?.profile || "standard";

  $("comms-disclosure").textContent = `(${msgs.length})`;
  $("events-disclosure").textContent = `(${events.length})`;

  const feed = $("comms-feed");
  if (msgs.length === 0) {
    const why =
      profile === "low_mem"
        ? "In low_mem profile (concurrency = 1), direct live peer waits are disabled and specialists coordinate through SCADG."
        : "No peer-to-peer mailbox envelopes were needed for this run.";
    feed.innerHTML = `<div class="empty-bay"><p class="empty-lead">${escapeHtml(why)}</p></div>`;
  } else {
    feed.innerHTML = msgs
      .map(
        (m) => `
          <article class="comms-item">
            <div class="comms-route">
              <span class="comms-agents">
                <span>${escapeHtml(m.from_agent)}</span>
                <svg class="ic ic-xs" aria-hidden="true"><use href="#ic-arrow-right"/></svg>
                <span>${escapeHtml(m.to_agent)}</span>
              </span>
              <span>
                <span class="badge badge-yellow">${escapeHtml(m.intent)}</span>
                <span class="mono-meta">P${escapeHtml(m.priority ?? 0)} · ${escapeHtml(formatShortTime(m.created_at || m.timestamp))}</span>
              </span>
            </div>
            <div class="comms-payload">${renderInlineMd(escapeHtml(m.payload || ""), state.nodeIndex)}</div>
          </article>`,
      )
      .join("");
  }

  const board = $("events-board");
  if (events.length === 0) {
    board.innerHTML = '<div class="event-line"><span class="event-ts">--:--:--</span><span class="event-type">NO_EVENTS</span><span>No runtime events logged yet.</span></div>';
  } else {
    board.innerHTML = events
      .map(
        (e) => `
          <div class="event-line">
            <span class="event-ts">${escapeHtml(formatShortTime(e.created_at))}</span>
            <span class="event-type">${escapeHtml(e.type)}</span>
            <span>${escapeHtml(summarizeEvent(e))}</span>
          </div>`,
      )
      .join("");
  }
}

/* ---------- VIEW: Rework Tickets & Unified Patch Diffs ---------- */
function renderReworkView() {
  const detail = state.detail;
  const rejections = detail?.snapshot?.rejections || [];
  const patches = detail?.snapshot?.patches || [];
  const diffs = detail?.patch_diffs || {};

  $("tickets-disclosure").textContent = `(${rejections.length})`;
  $("patches-disclosure").textContent = `(${patches.length})`;

  const ticketsEl = $("rework-tickets");
  if (rejections.length === 0) {
    ticketsEl.innerHTML =
      '<div class="empty-bay"><p class="empty-lead">Zero Stage 3A/3B rejection tickets fired on this run.</p></div>';
  } else {
    ticketsEl.innerHTML = rejections
      .map((tk) => {
        const targetExists = state.nodeIndex.has(tk.target_node_id);
        return `
          <article class="ticket-card">
            <div class="ticket-top">
              <div>
                <span class="badge badge-fault">${escapeHtml(tk.defect_class)}</span>
                <span class="mono-meta">Auditor: ${escapeHtml(tk.auditor_name)} · Ticket ${escapeHtml(tk.ticket_id)}</span>
              </div>
              <button type="button" class="btn-outline-sm" data-jump-node="${escapeHtml(tk.target_node_id)}" ${targetExists ? "" : "disabled"}>
                <span>${targetExists ? `Inspect @${escapeHtml(tk.target_node_id)}` : `Target @${escapeHtml(tk.target_node_id)}`}</span>
              </button>
            </div>
            <div><strong>Concrete Evidence:</strong> ${escapeHtml(tk.concrete_evidence || "")}</div>
            <div><strong>Required Fix:</strong> ${escapeHtml(tk.required_fix || "")}</div>
          </article>`;
      })
      .join("");
  }

  const diffList = $("patch-diff-list");
  if (patches.length === 0) {
    diffList.innerHTML =
      '<div class="empty-bay"><p class="empty-lead">No workspace file patches were staged or applied during this run.</p></div>';
  } else {
    diffList.innerHTML = patches
      .map((p) => {
        const d = diffs[p.patch_id] || null;
        const lines = d?.lines || [];
        const rowsHtml =
          lines.length > 0
            ? lines
                .map((ln) => {
                  const rowCls =
                    ln.type === "add"
                      ? "diff-row-add"
                      : ln.type === "del"
                        ? "diff-row-del"
                        : ln.type === "hunk"
                          ? "diff-row-hunk"
                          : "";
                  const sign =
                    ln.type === "add" ? "+" : ln.type === "del" ? "-" : ln.type === "hunk" ? "@@" : " ";
                  return `
                    <tr class="${rowCls}">
                      <td>${ln.old_ln ?? ""}</td>
                      <td>${ln.new_ln ?? ""}</td>
                      <td>${sign}</td>
                      <td>${escapeHtml(ln.text)}</td>
                    </tr>`;
                })
                .join("")
            : `<tr><td colspan="4" style="padding:12px;">${escapeHtml(p.new_content || "(empty file)")}</td></tr>`;

        const isHighlighted = state.highlightedPatchId && state.highlightedPatchId === p.patch_id;
        return `
          <article id="diff-card-${escapeHtml(p.patch_id)}" class="diff-card${isHighlighted ? " is-highlighted" : ""}">
            <header class="diff-head">
              <div>
                <strong>${escapeHtml(p.relative_path)}</strong>
                <span class="${p.applied ? "badge badge-verified" : "badge badge-warn"}">${p.applied ? "APPLIED" : "STAGED"}</span>
                ${d?.has_backup ? '<span class="badge">BACKUP SAVED</span>' : ""}
              </div>
              <div class="mono-meta">+${d?.additions ?? 0} / -${d?.deletions ?? 0} · ${escapeHtml(p.agent_id || "agent")}</div>
            </header>
            <div class="diff-table-wrap"><table class="diff-table"><tbody>${rowsHtml}</tbody></table></div>
          </article>`;
      })
      .join("");
  }
}

/* ---------- VIEW: Blind A/B Verification Gate (Screen 4) ---------- */
function populateCompareSelects() {
  const teamSel = $("compare-team-select");
  const baseSel = $("compare-base-select");
  const pairsBox = $("compare-suggested-pairs");
  if (!teamSel || !baseSel) return;

  const teams = state.runs.filter((r) => String(r.run_type || "team").toLowerCase() === "team");
  const bases = state.runs.filter((r) => String(r.run_type || "").toLowerCase() === "baseline");

  const prevTeam = teamSel.value;
  const prevBase = baseSel.value;

  const optionMarkup = (list, emptyLabel) =>
    list.length === 0
      ? `<option value="">${emptyLabel}</option>`
      : list
          .map((r) => {
            const gate = state.gateCodeByRun.get(r.run_id) || "--";
            const rawTitle = (r.prompt_preview || r.run_id).replace(/\s+/g, " ").trim();
            const shortTitle = rawTitle.length > 52 ? `${rawTitle.slice(0, 51).trimEnd()}…` : rawTitle;
            return `<option value="${escapeHtml(r.run_id)}">[${escapeHtml(gate)}] ${escapeHtml(shortTitle)}</option>`;
          })
          .join("");

  teamSel.innerHTML = optionMarkup(teams, "No Team runs recorded");
  baseSel.innerHTML = optionMarkup(bases, "No Baseline runs recorded");

  const matchedPairs = [];
  for (const t of teams) {
    if (!t.prompt_hash) continue;
    const match = bases.find((b) => b.prompt_hash === t.prompt_hash);
    if (match) matchedPairs.push({ team: t, base: match });
  }

  if (matchedPairs.length > 0 && pairsBox) {
    pairsBox.innerHTML = `
      <strong class="field-label">Matched Same-Prompt Pairs (${matchedPairs.length})</strong>
      <div class="suggested-pairs-row">
        ${matchedPairs
          .slice(0, 6)
          .map((p) => {
            const tg = state.gateCodeByRun.get(p.team.run_id) || "T";
            const bg = state.gateCodeByRun.get(p.base.run_id) || "B";
            const title = (p.team.prompt_preview || p.team.run_id).slice(0, 44);
            return `<button type="button" class="btn-outline-sm" data-pair-team="${escapeHtml(p.team.run_id)}" data-pair-base="${escapeHtml(p.base.run_id)}">${escapeHtml(tg)} vs ${escapeHtml(bg)} · ${escapeHtml(title)}</button>`;
          })
          .join("")}
      </div>`;
    pairsBox.removeAttribute("hidden");
  } else {
    pairsBox?.setAttribute("hidden", "");
  }

  const completedTeam = teams.find((r) => String(r.state || "").toUpperCase() === "COMPLETED");
  const completedBase = bases.find((r) => String(r.state || "").toUpperCase() === "COMPLETED");
  const bestMatched =
    matchedPairs.find(
      (p) =>
        String(p.team.state || "").toUpperCase() === "COMPLETED" &&
        String(p.base.state || "").toUpperCase() === "COMPLETED",
    ) || matchedPairs[0];

  if (prevTeam && teams.some((r) => r.run_id === prevTeam)) teamSel.value = prevTeam;
  else if (bestMatched) teamSel.value = bestMatched.team.run_id;
  else if (completedTeam) teamSel.value = completedTeam.run_id;
  else if (teams[0]) teamSel.value = teams[0].run_id;

  if (prevBase && bases.some((r) => r.run_id === prevBase)) baseSel.value = prevBase;
  else if (bestMatched) baseSel.value = bestMatched.base.run_id;
  else if (completedBase) baseSel.value = completedBase.run_id;
  else if (bases[0]) baseSel.value = bases[0].run_id;
}

async function loadBlindComparison({ freshSeed = true } = {}) {
  const teamId = $("compare-team-select")?.value;
  const baseId = $("compare-base-select")?.value;
  const stage = $("compare-stage");
  if (!teamId || !baseId) {
    if (stage) {
      stage.innerHTML =
        '<div class="surface-card empty-bay" style="grid-column:1/-1;"><p class="empty-lead">Need both a Multi-Agent Team run and a Single-Agent Baseline run to compare blind. Launch an <strong>A/B Race</strong> from Workbench.</p></div>';
    }
    $("compare-prompt-box")?.setAttribute("hidden", "");
    $("compare-ballot-bar")?.setAttribute("hidden", "");
    $("compare-scorecard")?.setAttribute("hidden", "");
    return;
  }

  const prevSeed = state.compareData?.seed;
  state.compareData = null;
  state.compareRevealed = false;
  state.compareVote = null;

  try {
    const seedParam = freshSeed ? "random" : String(prevSeed || "random");
    const data = await apiJson(
      `/api/compare?team=${encodeURIComponent(teamId)}&baseline=${encodeURIComponent(baseId)}&seed=${encodeURIComponent(seedParam)}`,
    );
    state.compareData = data;
    state.compareRevealed = false;
    try {
      state.compareVote = window.localStorage.getItem(
        `coc_vote:${data.team_run_id}:${data.baseline_run_id}:${data.seed}`,
      );
    } catch {
      state.compareVote = null;
    }
    renderBlindComparison();
  } catch (err) {
    showToast(`Comparison failed: ${err.message}`);
  }
}

function renderBlindComparison() {
  const data = state.compareData;
  const stage = $("compare-stage");
  const warn = $("compare-warning");
  const promptBox = $("compare-prompt-box");
  const ballotBar = $("compare-ballot-bar");
  const scoreWrap = $("compare-scorecard");
  if (!data || !stage) return;

  if (!data.prompt_match) {
    const canLaunch = state.capabilities.can_launch;
    warn.innerHTML = `
      <span class="alert-msg"><strong>Prompt Mismatch:</strong> These two runs answered different prompts. Select a matched pair or run an <strong>A/B Race</strong> on the same prompt.</span>
      ${canLaunch ? '<button type="button" id="btn-compare-run-ab" class="btn-outline-sm">Run Matched A/B Race →</button>' : ""}`;
    warn.removeAttribute("hidden");
    $("btn-compare-run-ab")?.addEventListener("click", () => {
      state.userMode = "ab_pair";
      document.querySelectorAll(".wb-mode-pill").forEach((p) => {
        const active = p.dataset.userMode === "ab_pair";
        p.classList.toggle("active", active);
        p.setAttribute("aria-pressed", active ? "true" : "false");
      });
      navigatePage("workbench");
      const inp = $("user-prompt-input");
      if (inp) {
        if (!inp.value.trim() && data.prompts?.team) inp.value = data.prompts.team;
        inp.focus();
      }
    });
  } else {
    warn.setAttribute("hidden", "");
  }

  const sharedPrompt = data.prompts?.team || data.prompts?.baseline || "";
  if (sharedPrompt && promptBox) {
    if (data.prompt_match || !data.prompts?.baseline || data.prompts.team === data.prompts.baseline) {
      promptBox.innerHTML = `
        <span class="prompt-tag-pill"><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-info"/></svg><span>Prompt</span></span>
        <span class="compare-prompt-text">${escapeHtml(sharedPrompt)}</span>`;
    } else {
      promptBox.innerHTML = `
        <span class="prompt-tag-pill"><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-info"/></svg><span>Prompts</span></span>
        <span class="compare-prompt-text"><strong>Team:</strong> ${escapeHtml(data.prompts.team || "--")} &nbsp;|&nbsp; <strong>Baseline:</strong> ${escapeHtml(data.prompts.baseline || "--")}</span>`;
    }
    promptBox.removeAttribute("hidden");
  } else {
    promptBox?.setAttribute("hidden", "");
  }

  ballotBar?.removeAttribute("hidden");
  document.querySelectorAll(".btn-vote").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.vote === state.compareVote);
  });

  const revealLabel = $("btn-reveal-label");
  if (revealLabel) {
    revealLabel.textContent = state.compareRevealed
      ? "Hide Identities & Scorecard"
      : "Reveal Identities & Scorecard";
  }

  const labelFor = (col) => {
    if (!state.compareRevealed) return `Response ${col} <span class="compare-col-anon">(Anonymous)</span>`;
    const role = data.label_mapping?.[col];
    return role === "team"
      ? `Response ${col} · Multi-Agent Team`
      : `Response ${col} · Single-Agent Baseline`;
  };

  const badgeFor = (col) => {
    if (!state.compareRevealed) return "";
    const role = data.label_mapping?.[col];
    return role === "team"
      ? '<span class="badge badge-yellow">TEAM</span>'
      : '<span class="badge">BASELINE</span>';
  };

  stage.innerHTML = ["A", "B"]
    .map((col) => {
      const bodyText = data.responses?.[col] || "";
      const bodyHtml = bodyText
        ? renderMarkdown(bodyText, null)
        : '<div class="empty-bay"><p class="empty-lead">No final output was emitted for this response.</p></div>';
      const colKey = data.label_mapping?.[col] === "team" ? "team" : "baseline";
      const metrics = data.report?.[colKey] || {};
      const footerChips = state.compareRevealed
        ? `
          <div class="compare-ev-chips">
            <span class="ev-amber-chip">${formatNumber(metrics.extracted_figures_count)} figs</span>
            <span class="ev-amber-chip">${formatNumber(metrics.unbacked_figures_count)} unbacked</span>
            <span class="ev-amber-chip">${formatNumber(metrics.assumption_markers)} assumptions</span>
          </div>`
        : `
          <div class="compare-ev-chips">
            <span class="ev-amber-chip">Identity Hidden</span>
            <span class="ev-amber-chip">Seed #${escapeHtml(data.seed)}</span>
          </div>`;

      return `
        <article class="compare-col">
          <header class="compare-col-head">
            <h2 class="compare-col-title">${labelFor(col)}</h2>
            ${badgeFor(col)}
          </header>
          <div class="compare-col-body prose-reading">${bodyHtml}</div>
          ${footerChips}
        </article>`;
    })
    .join("");

  if (!state.compareRevealed) {
    scoreWrap?.setAttribute("hidden", "");
    if (scoreWrap) scoreWrap.innerHTML = "";
    return;
  }

  const colAKey = data.label_mapping?.A === "team" ? "team" : "baseline";
  const colBKey = data.label_mapping?.B === "team" ? "team" : "baseline";
  const mA = data.report?.[colAKey] || {};
  const mB = data.report?.[colBKey] || {};

  let voteLine = "No blind ballot cast before reveal.";
  if (state.compareVote === "TIE") {
    voteLine = "Your blind ballot: TIE between Multi-Agent Team and Single-Agent Baseline.";
  } else if (state.compareVote === "A" || state.compareVote === "B") {
    const pickedRole =
      data.label_mapping?.[state.compareVote] === "team" ? "Multi-Agent Team" : "Single-Agent Baseline";
    voteLine = `Your blind ballot preferred Response ${state.compareVote} (${pickedRole}).`;
  }

  const rows = [
    ["Run ID", mA.run_id || "--", mB.run_id || "--"],
    ["Extracted Figures", formatNumber(mA.extracted_figures_count), formatNumber(mB.extracted_figures_count)],
    ["Unbacked Figures (Lower Better)", formatNumber(mA.unbacked_figures_count), formatNumber(mB.unbacked_figures_count)],
    ["Unverified URLs (Lower Better)", formatNumber(mA.unverified_urls_count), formatNumber(mB.unverified_urls_count)],
    ["Explicit Assumptions", formatNumber(mA.assumption_markers), formatNumber(mB.assumption_markers)],
    ["Knowledge Gaps", formatNumber(mA.gap_markers), formatNumber(mB.gap_markers)],
    ["Applied Patches", formatNumber(mA.applied_patches_count), formatNumber(mB.applied_patches_count)],
    ["LLM Calls", formatNumber(mA.llm_calls), formatNumber(mB.llm_calls)],
    ["Tokens (In / Out)", `${formatNumber(mA.input_tokens)} / ${formatNumber(mA.output_tokens)}`, `${formatNumber(mB.input_tokens)} / ${formatNumber(mB.output_tokens)}`],
    ["Latency", formatLatency(mA.latency_sec), formatLatency(mB.latency_sec)],
  ];

  scoreWrap.innerHTML = `
    <div class="scorecard-winner-banner">${escapeHtml(voteLine)} (Randomization Seed #${escapeHtml(data.seed)})</div>
    <table class="scorecard-table">
      <thead>
        <tr>
          <th scope="col">Symmetric Audit Metric</th>
          <th scope="col">Response A (${escapeHtml(colAKey.toUpperCase())})</th>
          <th scope="col">Response B (${escapeHtml(colBKey.toUpperCase())})</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(([k, a, b]) => `<tr><td><strong>${escapeHtml(k)}</strong></td><td>${escapeHtml(a)}</td><td>${escapeHtml(b)}</td></tr>`).join("")}
      </tbody>
    </table>`;
  scoreWrap.removeAttribute("hidden");
}

/* ---------- PAGE 5: Analytics (Real-Time SQLite Run Metrics & Charts) ---------- */
function filterAnalyticsRuns(runs, rangeKey) {
  const nowMs = Date.now();
  return (runs || []).filter((r) => {
    if (rangeKey === "team") return String(r.run_type || "team").toLowerCase() === "team";
    if (rangeKey === "baseline") return String(r.run_type || "").toLowerCase() === "baseline";
    if (rangeKey === "7d" || rangeKey === "30d") {
      const days = rangeKey === "7d" ? 7 : 30;
      const ts = Date.parse(r.started_at || r.finished_at || "");
      if (Number.isNaN(ts)) return true;
      return nowMs - ts <= days * 86400 * 1000;
    }
    return true;
  });
}

function renderAnalytics() {
  const kpiEl = $("analytics-kpis");
  const donutEl = $("analytics-donut-wrap");
  const trendEl = $("analytics-trend-wrap");
  const tableEl = $("analytics-runs-table");
  const outTotalEl = $("analytics-outcomes-total");
  const trendAvgEl = $("analytics-trend-avg");
  const tableCountEl = $("analytics-runs-count");
  if (!kpiEl || !donutEl || !trendEl || !tableEl) return;

  const filtered = filterAnalyticsRuns(state.runs, state.analyticsRange || "all");
  if (tableCountEl) tableCountEl.textContent = `(${filtered.length})`;
  if (outTotalEl) outTotalEl.textContent = `${filtered.length} run${filtered.length === 1 ? "" : "s"}`;

  const stateOf = (r) => String(r.state || "").toUpperCase();
  const isTeamRun = (r) => !isBaselineRunType(r.run_type) && !isFaultRunId(r.run_id);
  const completedRuns = filtered.filter((r) => stateOf(r) === "COMPLETED");
  const failedRuns = filtered.filter((r) => stateOf(r) === "FAILED");
  const otherRuns = filtered.filter((r) => !["COMPLETED", "FAILED"].includes(stateOf(r)));
  const teamRuns = filtered.filter(isTeamRun);
  const baseRuns = filtered.filter((r) => isBaselineRunType(r.run_type));
  const terminalTeam = teamRuns.filter((r) => ["COMPLETED", "FAILED"].includes(stateOf(r)));
  const teamVerified = teamRuns.filter((r) => stateOf(r) === "COMPLETED").length;
  const teamSuccessRate = terminalTeam.length > 0 ? (teamVerified / terminalTeam.length) * 100 : 0;

  const timedRuns = filtered.filter((r) => Number(r.latency_sec) > 0);
  const avgRuntimeSec =
    timedRuns.length > 0
      ? timedRuns.reduce((sum, r) => sum + Number(r.latency_sec || 0), 0) / timedRuns.length
      : 0;

  const totalCalls = filtered.reduce((sum, r) => sum + Number(r.llm_calls || 0), 0);
  const totalTokens = filtered.reduce(
    (sum, r) => sum + Number(r.input_tokens || 0) + Number(r.output_tokens || 0),
    0,
  );
  const avgCalls = filtered.length > 0 ? totalCalls / filtered.length : 0;
  const avgTokens = filtered.length > 0 ? totalTokens / filtered.length : 0;

  const teamShare = filtered.length > 0 ? Math.round((teamRuns.length / filtered.length) * 100) : 0;

  kpiEl.innerHTML = `
    <article class="analytics-kpi-card">
      <div class="analytics-kpi-body">
        <div class="analytics-kpi-val">${terminalTeam.length > 0 ? `${teamSuccessRate.toFixed(1)}%` : "--"}</div>
        <div class="analytics-kpi-lbl">Team Verification Rate</div>
        <div class="analytics-kpi-sub">${teamVerified} team verified · ${completedRuns.length - teamVerified} baseline/drill · ${failedRuns.length} failed</div>
      </div>
      <span class="analytics-kpi-ic is-emerald" aria-hidden="true"><svg class="ic"><use href="#ic-shield"/></svg></span>
    </article>

    <article class="analytics-kpi-card">
      <div class="analytics-kpi-body">
        <div class="analytics-kpi-val">${filtered.length > 0 ? `${teamVerified}/${teamRuns.length || 0}` : "--"}</div>
        <div class="analytics-kpi-lbl">Multi-Agent Verified</div>
        <div class="analytics-kpi-sub">${teamShare}% team runs · ${baseRuns.length} baseline</div>
      </div>
      <span class="analytics-kpi-ic" aria-hidden="true"><svg class="ic"><use href="#ic-zap"/></svg></span>
    </article>

    <article class="analytics-kpi-card">
      <div class="analytics-kpi-body">
        <div class="analytics-kpi-val">${timedRuns.length > 0 ? escapeHtml(formatLatency(avgRuntimeSec)) : "--"}</div>
        <div class="analytics-kpi-lbl">Avg. Runtime</div>
        <div class="analytics-kpi-sub">${timedRuns.length} timed execution${timedRuns.length === 1 ? "" : "s"}</div>
      </div>
      <span class="analytics-kpi-ic is-blue" aria-hidden="true"><svg class="ic"><use href="#ic-clock"/></svg></span>
    </article>

    <article class="analytics-kpi-card">
      <div class="analytics-kpi-body">
        <div class="analytics-kpi-val">${filtered.length > 0 ? avgCalls.toFixed(1) : "--"}</div>
        <div class="analytics-kpi-lbl">Avg. LLM Calls / Run</div>
        <div class="analytics-kpi-sub">${formatNumber(Math.round(avgTokens))} avg tokens/run</div>
      </div>
      <span class="analytics-kpi-ic" aria-hidden="true"><svg class="ic"><use href="#ic-chart"/></svg></span>
    </article>`;

  if (trendAvgEl) {
    trendAvgEl.textContent = timedRuns.length > 0 ? `Avg: ${formatLatency(avgRuntimeSec)}` : "No timed runs";
  }

  // Donut Chart
  if (filtered.length === 0) {
    donutEl.innerHTML = '<p class="empty-lead">Run a prompt from Workbench to populate outcome analytics.</p>';
  } else {
    const total = filtered.length;
    const segments = [
      { label: "Verified", count: completedRuns.length, color: "#10b981" },
      { label: "Failed", count: failedRuns.length, color: "#ef4444" },
      { label: "Active / Other", count: otherRuns.length, color: "#f59e0b" },
    ];
    const r = 58;
    const circ = 2 * Math.PI * r;
    let offsetAcc = 0;
    const ringCircles = segments
      .filter((s) => s.count > 0)
      .map((seg) => {
        const dash = (seg.count / total) * circ;
        const gap = Math.max(0, circ - dash);
        const curOffset = -offsetAcc;
        offsetAcc += dash;
        return `<circle cx="80" cy="80" r="${r}" fill="none" stroke="${seg.color}" stroke-width="18" stroke-dasharray="${dash.toFixed(2)} ${gap.toFixed(2)}" stroke-dashoffset="${curOffset.toFixed(2)}" transform="rotate(-90 80 80)"/>`;
      })
      .join("");
    const verifiedPct = Math.round((completedRuns.length / total) * 100);
    donutEl.innerHTML = `
      <div class="analytics-donut-box">
        <svg viewBox="0 0 160 160" class="analytics-donut-svg" role="img" aria-label="Verification outcomes donut chart">
          <circle cx="80" cy="80" r="${r}" fill="none" stroke="var(--surface-inset)" stroke-width="18"/>
          ${ringCircles}
        </svg>
        <div class="analytics-donut-center">
          <strong>${verifiedPct}%</strong>
          <span>Verified</span>
        </div>
      </div>
      <div class="analytics-legend">
        ${segments
          .map((seg) => {
            const pct = total > 0 ? ((seg.count / total) * 100).toFixed(1) : "0.0";
            return `
            <div class="analytics-legend-row">
              <span class="analytics-legend-left"><span class="analytics-legend-dot" style="background:${seg.color}"></span><span>${escapeHtml(seg.label)}</span></span>
              <span class="analytics-legend-val">${pct}% (${seg.count})</span>
            </div>`;
          })
          .join("")}
      </div>`;
  }

  // Runtime Trend Chart (oldest -> newest chronological left to right)
  const trendChrono = [...timedRuns]
    .sort((a, b) => (Date.parse(a.started_at || 0) || 0) - (Date.parse(b.started_at || 0) || 0))
    .slice(-12);
  if (trendChrono.length === 0) {
    trendEl.innerHTML = '<p class="empty-lead">No completed run latency samples recorded yet.</p>';
  } else {
    const w = 460;
    const h = 190;
    const padL = 44;
    const padR = 18;
    const padT = 18;
    const padB = 30;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;
    const peakSec = Math.max(10, Math.max(...trendChrono.map((r) => Number(r.latency_sec || 0))) * 1.15);
    const step = peakSec > 120 ? 30 : peakSec > 30 ? 10 : 5;
    const maxSec = Math.ceil(peakSec / step) * step;

    const points = trendChrono.map((r, idx) => {
      const x =
        trendChrono.length === 1
          ? padL + innerW / 2
          : padL + (idx / (trendChrono.length - 1)) * innerW;
      const val = Number(r.latency_sec || 0);
      const y = padT + innerH - (val / maxSec) * innerH;
      const gate = state.gateCodeByRun.get(r.run_id) || `R${idx + 1}`;
      return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), val, gate, run: r };
    });

    const lineD = points.map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");
    const areaD =
      points.length > 1
        ? `${lineD} L ${points[points.length - 1].x} ${padT + innerH} L ${points[0].x} ${padT + innerH} Z`
        : "";
    const gridTicks = [0, 0.5, 1].map((frac) => {
      const y = Number((padT + innerH - frac * innerH).toFixed(1));
      const lbl = `${Math.round(frac * maxSec)}s`;
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="${frac === 0 ? "" : "3 4"}" stroke-width="1"/>
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-muted)" font-family="JetBrains Mono, monospace" font-size="10.5">${lbl}</text>`;
    });

    const dotsHtml = points
      .map(
        (p) => `
        <circle class="analytics-trend-pt" cx="${p.x}" cy="${p.y}" r="4.5" fill="var(--surface)" stroke="var(--brand)" stroke-width="2.5" data-user-pick-run="${escapeHtml(p.run.run_id)}">
          <title>${escapeHtml(p.gate)} · ${escapeHtml(formatLatency(p.val))} · ${escapeHtml(p.run.model || "model")}</title>
        </circle>
        <text x="${p.x}" y="${h - 10}" text-anchor="middle" fill="var(--ink-muted)" font-family="JetBrains Mono, monospace" font-size="10.5">${escapeHtml(p.gate)}</text>`,
      )
      .join("");

    trendEl.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" class="analytics-trend-svg" role="img" aria-label="Runtime trend line chart">
        <defs>
          <linearGradient id="anAreaGrad" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stop-color="var(--brand)" stop-opacity="0.22"/>
            <stop offset="100%" stop-color="var(--brand)" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${gridTicks.join("")}
        ${areaD ? `<path d="${areaD}" fill="url(#anAreaGrad)"/>` : ""}
        ${points.length > 1 ? `<path d="${lineD}" fill="none" stroke="var(--brand)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
        ${dotsHtml}
      </svg>`;
  }

  // Run Performance Breakdown Table
  if (filtered.length === 0) {
    tableEl.innerHTML = '<div class="empty-bay"><p class="empty-lead">No runs match this filter.</p></div>';
  } else {
    tableEl.innerHTML = `
      <table class="analytics-table">
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">Prompt</th>
            <th scope="col">Mode</th>
            <th scope="col">Model</th>
            <th scope="col">Calls</th>
            <th scope="col">Tokens</th>
            <th scope="col">Runtime</th>
            <th scope="col">Status</th>
          </tr>
        </thead>
        <tbody>
          ${filtered
            .slice(0, 15)
            .map((r) => {
              const rid = String(r.run_id);
              const gate = state.gateCodeByRun.get(rid) || "--";
              const promptTxt = (r.prompt_preview || rid).replace(/\s+/g, " ").trim();
              const isBase = String(r.run_type || "").toLowerCase() === "baseline";
              const toks = Number(r.input_tokens || 0) + Number(r.output_tokens || 0);
              return `
              <tr class="analytics-row-btn" data-user-pick-run="${escapeHtml(rid)}">
                <td><span class="gate-code-pill">${escapeHtml(gate)}</span></td>
                <td class="analytics-prompt-cell" title="${escapeHtml(promptTxt)}">${escapeHtml(promptTxt)}</td>
                <td><span class="badge">${isFaultRunId(rid) ? "Drill" : isBase ? "Baseline" : "Team"}</span></td>
                <td><code>${escapeHtml(r.model || "--")}</code></td>
                <td>${formatNumber(r.llm_calls)}</td>
                <td>${formatNumber(toks)}</td>
                <td>${escapeHtml(formatLatency(r.latency_sec))}</td>
                <td><span class="${badgeClassForStatus(r.state, r.run_type, rid)}">${escapeHtml(friendlyRunLabel(r.state, r.run_type, rid))}</span></td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }
}

/* ---------- Proof Plate Inspector Builder (Proofs Rail + Node Modal) ---------- */
function buildInspectorHtml(entry) {
  const r = entry.raw;
  const upIds = [...(state.adjUpstream.get(entry.id) || [])];
  const downIds = [...(state.adjDownstream.get(entry.id) || [])];
  const blocks = [];

  blocks.push(`
    <div class="plate-header">
      <span class="plate-id">${entry.kind === "task" ? "" : "@"}${escapeHtml(entry.id)}</span>
      <span class="${badgeClassForStatus(entry.status)}">${escapeHtml(entry.status)}</span>
    </div>`);

  if (entry.kind === "figure") {
    blocks.push(`
      <div class="plate-kv-grid">
        <div class="plate-kv"><span class="plate-kv-label">Value</span><span class="plate-kv-val">${escapeHtml(r.raw_text || r.value)}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Origin</span><span class="plate-kv-val">${escapeHtml(r.origin || "COMPUTED")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Entity</span><span class="plate-kv-val">${escapeHtml(r.entity || "--")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Metric / Unit</span><span class="plate-kv-val">${escapeHtml(formatMetricWithUnit(r.metric, r.unit))}</span></div>
      </div>`);
  } else if (entry.kind === "evidence") {
    blocks.push(`
      <div class="plate-kv-grid">
        <div class="plate-kv"><span class="plate-kv-label">Source Type</span><span class="plate-kv-val">${escapeHtml(r.source_type || "EVIDENCE")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Owner</span><span class="plate-kv-val">${escapeHtml(r.owner_agent || "system")}</span></div>
        <div class="plate-kv plate-kv-wide"><span class="plate-kv-label">Locator</span><span class="plate-kv-val">${escapeHtml(r.locator || "--")}</span></div>
      </div>`);
    if (r.url) {
      blocks.push(`<h3 class="plate-section-title">Verified Source URL</h3><pre class="plate-code">${escapeHtml(r.url)}</pre>`);
    }
    if (r.code) {
      blocks.push(`<h3 class="plate-section-title">Sandbox Verification Script</h3><pre class="plate-code">${escapeHtml(r.code)}</pre>`);
    }
    if (r.quote_or_stdout) {
      blocks.push(`<h3 class="plate-section-title">Verbatim Quote / Stdout</h3><pre class="plate-code">${escapeHtml(r.quote_or_stdout)}</pre>`);
    }
  } else if (entry.kind === "claim") {
    blocks.push(`
      <div class="plate-kv-grid">
        <div class="plate-kv"><span class="plate-kv-label">Epistemic Tier</span><span class="plate-kv-val">${escapeHtml(r.epistemic_tier || "DERIVED")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Owner</span><span class="plate-kv-val">${escapeHtml(r.owner_agent || "specialist")}</span></div>
      </div>
      <h3 class="plate-section-title">Claim Statement</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.text || "")}</span></div>`);
  } else if (entry.kind === "prompt_fact") {
    blocks.push(`<h3 class="plate-section-title">Verbatim Prompt Fact</h3><pre class="plate-code">${escapeHtml(r.quote || "")}</pre>`);
  } else if (entry.kind === "assumption") {
    blocks.push(`
      <h3 class="plate-section-title">Explicit Assumption</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.statement || "")}</span></div>
      <h3 class="plate-section-title">Decision Flip Threshold</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.sensitivity_threshold || "Not specified")}</span></div>`);
  } else if (entry.kind === "decision") {
    const conds = Array.isArray(r.conditional_on) ? r.conditional_on : r.condition ? [r.condition] : [];
    blocks.push(`
      <h3 class="plate-section-title">Decision Action</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.action || r.recommendation || "")}</span></div>
      ${conds.length > 0 ? `<h3 class="plate-section-title">Conditional On</h3><div class="plate-kv"><span class="plate-kv-val">${escapeHtml(conds.join(", "))}</span></div>` : ""}`);
  } else if (entry.kind === "constraint") {
    const boundKeys = Array.isArray(r.bound_keys) ? r.bound_keys : [];
    blocks.push(`
      <div class="plate-kv-grid">
        <div class="plate-kv"><span class="plate-kv-label">Owner</span><span class="plate-kv-val">${escapeHtml(r.owner_agent || "lead")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Bound Keys</span><span class="plate-kv-val">${escapeHtml(boundKeys.join(", ") || "--")}</span></div>
      </div>
      <h3 class="plate-section-title">Constraint Description</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.description || r.rule || "")}</span></div>
      ${r.expression_py ? `<h3 class="plate-section-title">Executable Expression</h3><pre class="plate-code">${escapeHtml(r.expression_py)}</pre>` : ""}`);
  } else if (entry.kind === "task") {
    blocks.push(`
      <div class="plate-kv-grid">
        <div class="plate-kv plate-kv-wide"><span class="plate-kv-label">Meta-Skill</span><span class="plate-kv-val">${escapeHtml(r.meta_skill || "--")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Assigned Agent</span><span class="plate-kv-val">${escapeHtml(r.assigned_agent || "--")}</span></div>
        <div class="plate-kv"><span class="plate-kv-label">Rework Cycles</span><span class="plate-kv-val">${escapeHtml(r.rework_count ?? 0)}</span></div>
      </div>
      <h3 class="plate-section-title">Objective</h3>
      <div class="plate-kv"><span class="plate-kv-val">${escapeHtml(r.objective || r.title || "")}</span></div>`);
  }

  const nodeRejections = (state.detail?.snapshot?.rejections || []).filter((t) => t.target_node_id === entry.id);
  if (nodeRejections.length > 0) {
    blocks.push(`
      <h3 class="plate-section-title">Gate Rejection Reasons (${nodeRejections.length})</h3>
      ${nodeRejections
        .map(
          (t) => `<div class="plate-kv" style="margin-bottom:6px;border-color:var(--sig-fault);">
            <span class="plate-kv-label" style="color:var(--sig-fault);">${escapeHtml(t.defect_class || "DEFECT")} · ${escapeHtml(t.auditor_name || "gate")}</span>
            <span class="plate-kv-val">${escapeHtml(t.concrete_evidence || "")}</span>
          </div>`,
        )
        .join("")}`);
  }

  if (upIds.length > 0) {
    blocks.push(`
      <h3 class="plate-section-title">Supported By (Upstream)</h3>
      <div class="plate-links">
        ${upIds.map((uid) => `<button type="button" class="cite-chip" data-cite-id="${escapeHtml(uid)}">@${escapeHtml(uid)}</button>`).join("")}
      </div>`);
  }

  if (downIds.length > 0) {
    blocks.push(`
      <h3 class="plate-section-title">Cited By (Downstream)</h3>
      <div class="plate-links">
        ${downIds.map((did) => `<button type="button" class="cite-chip" data-cite-id="${escapeHtml(did)}">@${escapeHtml(did)}</button>`).join("")}
      </div>`);
  }

  blocks.push(`
    <details class="raw-json-details">
      <summary><span>Inspect Raw Node JSON</span><svg class="ic ic-xs" aria-hidden="true"><use href="#ic-chevron-right"/></svg></summary>
      <pre>${escapeHtml(JSON.stringify(r, null, 2))}</pre>
    </details>`);

  return blocks.join("");
}

function renderInspector() {
  const titleEl = $("inspector-title");
  const bodyEl = $("inspector-body");
  if (!bodyEl) return;

  const id = state.inspectedNodeId;
  const entry = id ? state.nodeIndex.get(id) : null;
  if (!entry) {
    if (titleEl) titleEl.textContent = "Proof Plate Inspector";
    bodyEl.innerHTML =
      '<div class="empty-inspector"><p class="empty-lead">Click any inline citation (<code>@F1</code>, <code>@E_sbx</code>), DAG task, or SCADG node to inspect its verbatim proof plate.</p></div>';
    return;
  }
  if (titleEl) titleEl.textContent = `Proof Plate · ${entry.kind === "task" ? entry.id : "@" + entry.id}`;
  bodyEl.innerHTML = buildInspectorHtml(entry);
}

function openNodeDetailModal(nodeId) {
  const entry = state.nodeIndex.get(nodeId);
  const dlg = $("node-detail-dialog");
  const body = $("node-detail-dialog-body");
  const title = $("node-detail-dialog-title");
  if (!entry || !dlg || !body) return;
  if (title) title.textContent = `Proof Plate · @${entry.id}`;
  body.innerHTML = buildInspectorHtml(entry);
  dlg.showModal();
}

function inspectNode(nodeId) {
  if (!nodeId || !state.nodeIndex.has(nodeId)) return;
  state.inspectedNodeId = nodeId;
  renderInspector();
  if (!$("view-scadg")?.hasAttribute("hidden")) renderScadgView();
  if (!$("view-dag")?.hasAttribute("hidden")) renderDagView();
  syncUrlState();
}

/* ---------- Launch & Cancel Actions ---------- */
function openLaunchDialog(prefillPrompt = "") {
  const dlg = $("launch-dialog");
  if (!dlg) return;
  applyLauncherDefaults();
  $("launch-error")?.setAttribute("hidden", "");
  if (prefillPrompt && $("launch-prompt")) {
    $("launch-prompt").value = prefillPrompt;
  }
  dlg.showModal();
  $("launch-prompt")?.focus();
}

async function handleLaunchSubmit(event) {
  event.preventDefault();
  const form = $("launch-form");
  const errBox = $("launch-error");
  const submitBtn = $("btn-launch-submit");
  errBox?.setAttribute("hidden", "");

  const fd = new FormData(form);
  const ownerEmail = String(getAuthSession()?.email || "").trim().toLowerCase();
  const payload = {
    mode: String(fd.get("mode") || "team"),
    prompt: String(fd.get("prompt") || "").trim(),
    provider: String(fd.get("provider") || "").trim() || undefined,
    model: String(fd.get("model") || "").trim() || undefined,
    profile: String(fd.get("profile") || "").trim() || undefined,
    workspace_path: String(fd.get("workspace_path") || "").trim() || undefined,
    apply_patches: Boolean($("launch-apply-patches")?.checked),
    enable_web_search: Boolean($("launch-web-search")?.checked),
    owner_profile: ownerEmail || undefined,
  };

  if (!payload.prompt) {
    errBox.textContent = "Please enter a task prompt before dispatching a run.";
    errBox.removeAttribute("hidden");
    return;
  }

  submitBtn.disabled = true;
  try {
    const res = await apiJson("/api/runs/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("launch-dialog")?.close();
    showToast(
      res.mode === "ab_pair"
        ? `Dispatched A/B race: ${res.team_run_id} vs ${res.baseline_run_id}`
        : `Dispatched ${res.mode} run: ${res.primary_run_id}`,
    );
    await fetchRuns({ autoSelect: false });
    if (res.primary_run_id) {
      await selectRun(res.primary_run_id);
      navigatePage("runs", { subTab: "overview" });
    }
  } catch (err) {
    errBox.textContent = err.message;
    errBox.removeAttribute("hidden");
  } finally {
    submitBtn.disabled = !state.capabilities.can_launch;
  }
}

async function handleWorkbenchSubmit(event) {
  event.preventDefault();
  const input = $("user-prompt-input");
  const errBox = $("user-launch-error");
  const askBtn = $("btn-user-ask");
  const askLbl = $("btn-user-ask-label");
  errBox?.setAttribute("hidden", "");

  const prompt = String(input?.value || "").trim();
  if (!prompt) {
    if (errBox) {
      errBox.textContent = "Please type a verification question or task above before running.";
      errBox.removeAttribute("hidden");
    }
    input?.focus();
    return;
  }

  if (!state.capabilities.can_launch) {
    if (errBox) {
      errBox.textContent =
        "This Observatory is running in read-only mode. Start via `coc ui` or `coc serve --ui-port` to launch live runs.";
      errBox.removeAttribute("hidden");
    }
    return;
  }

  const ownerEmail = String(getAuthSession()?.email || "").trim().toLowerCase();
  const payload = {
    mode: state.userMode || "team",
    prompt,
    provider: String($("user-provider")?.value || "").trim() || undefined,
    model: String($("user-model")?.value || "").trim() || undefined,
    profile: String($("user-profile")?.value || "").trim() || undefined,
    workspace_path: String($("user-workspace")?.value || "").trim() || undefined,
    apply_patches: Boolean($("user-apply-patches")?.checked),
    enable_web_search: Boolean($("user-web-search")?.checked),
    owner_profile: ownerEmail || undefined,
  };

  if (askBtn) askBtn.disabled = true;
  if (askLbl) askLbl.textContent = "Starting…";
  try {
    const res = await apiJson("/api/runs/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast(
      res.mode === "ab_pair"
        ? "A/B Race started — tracking live response below!"
        : "Verification started — answer will appear below!",
    );
    state.workbenchRunId = res.primary_run_id || null;
    state.workbenchMode = res.mode || payload.mode || "team";
    state.workbenchPromptDraft = prompt;
    state.workbenchComparePair =
      res.mode === "ab_pair" && res.team_run_id && res.baseline_run_id
        ? { team: res.team_run_id, baseline: res.baseline_run_id }
        : null;
    if (input) input.value = "";
    renderWorkbenchThread();
    $("wb-active-thread")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    await fetchRuns({ autoSelect: false });
    if (res.primary_run_id) {
      await selectRun(res.primary_run_id);
    }
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.removeAttribute("hidden");
    }
  } finally {
    if (askBtn) askBtn.disabled = false;
    if (askLbl) askLbl.textContent = "Run Verification";
  }
}

async function handleCancelActiveRun() {
  const runId = state.activeRunId;
  if (!runId) return;
  try {
    const res = await apiJson(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    });
    showToast(res.cancelled ? `Cancelled run ${runId}` : `Run ${runId} is already ${res.state}`);
    await loadRunDetail(runId);
    await fetchRuns({ autoSelect: false });
    attachSseIfActive();
  } catch (err) {
    showToast(`Cancel failed: ${err.message}`);
  }
}

/* ---------- Light-Dismiss Backdrop Helper for Native Dialogs ---------- */
function wireDialogBackdropDismiss(dialogEl) {
  if (!dialogEl) return;
  let pressedOutside = false;
  const isOutside = (e) => {
    const r = dialogEl.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  dialogEl.addEventListener("pointerdown", (e) => {
    pressedOutside = isOutside(e);
  });
  dialogEl.addEventListener("pointerup", (e) => {
    if (pressedOutside && isOutside(e)) dialogEl.close();
  });
}

/* ---------- Event Wiring ---------- */
function wireEvents() {
  // Public Launch / Demo / Auth triggers
  document.querySelectorAll("[data-enter-app]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      const targetPage = btn.dataset.enterApp || "workbench";
      const demoPrompt = btn.dataset.demoPrompt || null;
      const preloadDemo = btn.dataset.preloadDemo === "1";

      if (!PUBLIC_PAGES.has(targetPage) && !["login", "register"].includes(targetPage) && !getAuthSession()) {
        state.pendingRedirect = { page: targetPage, subTab: null, demoPrompt, preloadDemo };
        navigatePage("auth");
        return;
      }

      navigatePage(targetPage);
      if (demoPrompt) {
        const inp = $("user-prompt-input");
        if (inp) {
          inp.value = demoPrompt;
          inp.focus();
          showToast("Scenario prompt loaded — click Run Verification");
        }
      } else if (preloadDemo) {
        const inp = $("user-prompt-input");
        if (inp) {
          if (!inp.value.trim()) {
            inp.value =
              "Verify whether monthly cloud costs of $9,200 compute, $4,100 storage, and $2,950 network stay under an $18,000 budget cap and compute the exact traffic surge % that breaks the cap.";
          }
          inp.focus();
        }
      }
    });
  });

  document.querySelectorAll("[data-landing-scroll]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      const targetId = btn.dataset.landingScroll;
      if (state.page !== "landing") navigatePage("landing");
      document.querySelectorAll(".lp-nav-link").forEach((link) => {
        if (btn.classList.contains("lp-nav-link")) {
          link.classList.toggle("is-active", link === btn);
        }
      });
      requestAnimationFrame(() => {
        document.getElementById(targetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  });

  // Standalone Sign In / Sign Up handlers
  document.querySelectorAll("[data-auth-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchAuthTab(btn.dataset.authTab));
  });
  document.querySelectorAll("[data-pw-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = document.getElementById(btn.dataset.pwToggle);
      if (!inp) return;
      const show = inp.type === "password";
      inp.type = show ? "text" : "password";
      btn.classList.toggle("is-revealed", show);
      btn.setAttribute("aria-pressed", show ? "true" : "false");
    });
  });
  $("btn-auth-forgot")?.addEventListener("click", () => {
    if ($("signin-email")) $("signin-email").value = "evaluator@chainofcommand.local";
    if ($("signin-password")) $("signin-password").value = "demo2026";
    showAuthFeedback(
      "Demo account pre-filled (evaluator@chainofcommand.local / demo2026) — click Sign In, or click Enter as Evaluator below.",
      "ok",
    );
  });
  $("btn-auth-eval-login")?.addEventListener("click", async () => {
    const email = "evaluator@chainofcommand.local";
    const password = "demo2026";
    showAuthFeedback("");
    let profile = null;
    try {
      const res = await apiJson("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password, remember: true }),
      });
      profile = res.profile || null;
    } catch (err) {
      showAuthFeedback(err?.message || "Could not sign in with evaluator access.");
      return;
    }
    if (!profile) {
      showAuthFeedback("Could not sign in with evaluator access.");
      return;
    }
    setAuthSession(profile, { remember: true });
    applyAuthProfile();
    resetWorkspaceForProfile();
    await fetchRuns({ autoSelect: true });
    showToast("Signed in with Evaluator Access");
    completeAuthRedirect();
  });
  $("auth-signin-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthFeedback("");
    const email = String($("signin-email")?.value || "").trim().toLowerCase();
    const password = String($("signin-password")?.value || "");
    const remember = Boolean($("signin-remember")?.checked);
    if (!email || !password) {
      showAuthFeedback("Enter both your email and password.");
      return;
    }

    let profile = null;
    try {
      const res = await apiJson("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password, remember }),
      });
      profile = res.profile || null;
    } catch {
      profile = null;
    }

    if (!profile) {
      showAuthFeedback("Invalid email or password — click Forgot password? for Demo or switch to Sign Up.");
      return;
    }

    setAuthSession(profile, { remember });
    applyAuthProfile();
    resetWorkspaceForProfile();
    await fetchRuns({ autoSelect: true });
    if ($("signin-password")) $("signin-password").value = "";
    showToast(`Signed in as ${profile.name}`);
    completeAuthRedirect();
  });
  $("auth-register-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthFeedback("");
    const name = String($("reg-name")?.value || "").trim();
    const email = String($("reg-email")?.value || "").trim().toLowerCase();
    const password = String($("reg-password")?.value || "");
    const confirm = String($("reg-confirm")?.value || "");
    if (!name || !email) {
      showAuthFeedback("Enter your full name and email address.");
      return;
    }
    if (password.length < 6) {
      showAuthFeedback("Password must be at least 6 characters.");
      return;
    }
    if (password !== confirm) {
      showAuthFeedback("Passwords do not match.");
      return;
    }
    const role = "Verification Engineer";
    let profile = null;
    try {
      const res = await apiJson("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, email, password, role }),
      });
      profile = res.profile || { name, email, role };
    } catch (err) {
      showAuthFeedback(err?.message || "Could not create account.");
      return;
    }

    setAuthSession(profile, { remember: true });
    applyAuthProfile();
    resetWorkspaceForProfile();
    await fetchRuns({ autoSelect: true });
    e.target.reset();
    showToast(`Welcome to Chain of Command, ${profile.name}!`);
    completeAuthRedirect();
  });

  // Primary & breadcrumb navigation
  document.querySelectorAll("[data-nav-page]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      navigatePage(btn.dataset.navPage);
    });
  });

  // Single sidebar collapse/expand control
  $("btn-sidebar-toggle")?.addEventListener("click", toggleSidebar);
  $("drawer-backdrop")?.addEventListener("click", closeSidebarDrawer);

  // Notifications popover
  $("btn-notifications")?.addEventListener("click", (e) => {
    e.stopPropagation();
    closeProfilePopover();
    const pop = $("notif-popover");
    const btn = $("btn-notifications");
    if (!pop || !btn) return;
    const isHidden = pop.hasAttribute("hidden");
    pop.toggleAttribute("hidden", !isHidden);
    btn.setAttribute("aria-expanded", isHidden ? "true" : "false");
  });

  // Compact Profile Popover & Clean Server Settings Dialog
  $("btn-profile-settings")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const notifPop = $("notif-popover");
    if (notifPop && !notifPop.hasAttribute("hidden")) {
      notifPop.setAttribute("hidden", "");
      $("btn-notifications")?.setAttribute("aria-expanded", "false");
    }
    applyAuthProfile();
    const pop = $("profile-popover");
    const btn = $("btn-profile-settings");
    if (!pop || !btn) return;
    const isHidden = pop.hasAttribute("hidden");
    pop.toggleAttribute("hidden", !isHidden);
    btn.setAttribute("aria-expanded", isHidden ? "true" : "false");
  });
  $("btn-profile-switch")?.addEventListener("click", () => {
    closeProfilePopover();
    navigatePage("login");
  });
  $("btn-profile-signout")?.addEventListener("click", async () => {
    closeProfilePopover();
    try {
      await apiJson("/api/auth/logout", { method: "POST" });
    } catch {
      // ignore network error on local signout
    }
    setAuthSession(null);
    state.pendingRedirect = null;
    applyAuthProfile();
    resetWorkspaceForProfile();
    showToast("Signed out");
    navigatePage("auth");
  });
  $("btn-open-settings")?.addEventListener("click", () => {
    closeProfilePopover();
    $("settings-dialog")?.showModal();
  });
  $("btn-settings-close")?.addEventListener("click", () => $("settings-dialog")?.close());
  $("btn-settings-done")?.addEventListener("click", () => $("settings-dialog")?.close());
  $("btn-settings-edit-model")?.addEventListener("click", () => {
    $("settings-dialog")?.close();
    navigatePage("workbench");
    $("user-settings-tray")?.removeAttribute("hidden");
    $("btn-user-settings-toggle")?.setAttribute("aria-expanded", "true");
    $("btn-wb-model-pill")?.setAttribute("aria-expanded", "true");
    $("user-provider")?.focus();
  });

  // Workbench prompt & options
  $("user-prompt-form")?.addEventListener("submit", handleWorkbenchSubmit);
  $("user-prompt-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("user-prompt-form")?.requestSubmit();
    }
  });
  document.querySelectorAll(".wb-mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.userMode = pill.dataset.userMode || "team";
      document.querySelectorAll(".wb-mode-pill").forEach((p) => {
        const active = p === pill;
        p.classList.toggle("active", active);
        p.setAttribute("aria-pressed", active ? "true" : "false");
      });
    });
  });

  const toggleWbSettings = () => {
    const tray = $("user-settings-tray");
    const btn = $("btn-user-settings-toggle");
    const pill = $("btn-wb-model-pill");
    if (!tray) return;
    const show = tray.hasAttribute("hidden");
    tray.toggleAttribute("hidden", !show);
    btn?.setAttribute("aria-expanded", show ? "true" : "false");
    pill?.setAttribute("aria-expanded", show ? "true" : "false");
  };
  $("btn-user-settings-toggle")?.addEventListener("click", toggleWbSettings);
  $("btn-wb-model-pill")?.addEventListener("click", toggleWbSettings);
  $("user-model")?.addEventListener("input", updateModelPillLabel);
  $("user-web-search")?.addEventListener("change", syncTopbarStatus);

  const syncProfileForProvider = (providerEl, profileEl, modelEl) => {
    if (!providerEl || !profileEl) return;
    const prov = String(providerEl.value || "").trim().toLowerCase();
    if (prov === "ollama") profileEl.value = "low_mem";
    else if (prov === "vllm" || prov === "sglang") profileEl.value = "slm";
    else profileEl.value = "standard";
    const defaults = {
      openai: "gpt-4.1-mini",
      anthropic: "claude-sonnet-4-5",
      gemini: "gemini-3.5-flash-lite",
      openrouter: "openai/gpt-4.1-mini",
      ollama: "qwen2.5:7b-instruct",
      vllm: "Qwen/Qwen2.5-7B-Instruct",
      sglang: "Qwen/Qwen2.5-7B-Instruct",
    };
    if (modelEl) {
      modelEl.value = defaults[prov] || "";
      updateModelPillLabel();
    }
  };
  $("user-provider")?.addEventListener("change", () =>
    syncProfileForProvider($("user-provider"), $("user-profile"), $("user-model")),
  );
  $("launch-provider")?.addEventListener("change", () =>
    syncProfileForProvider($("launch-provider"), $("launch-profile"), $("launch-model")),
  );
  $("btn-wb-view-all")?.addEventListener("click", () => {
    if (state.activeRunId) navigatePage("runs", { subTab: "overview" });
    else $("runs-archive-dialog")?.showModal();
  });

  // Runs tabs & keyboard arrow navigation
  const wireTablist = (selector, onActivate) => {
    const tabs = [...document.querySelectorAll(selector)];
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => onActivate(tab));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          const nxt = tabs[(idx + 1) % tabs.length];
          nxt.focus();
          onActivate(nxt);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          const prv = tabs[(idx - 1 + tabs.length) % tabs.length];
          prv.focus();
          onActivate(prv);
        } else if (e.key === "Home") {
          e.preventDefault();
          tabs[0].focus();
          onActivate(tabs[0]);
        } else if (e.key === "End") {
          e.preventDefault();
          tabs[tabs.length - 1].focus();
          onActivate(tabs[tabs.length - 1]);
        }
      });
    });
  };
  wireTablist("[data-run-tab]", (tab) => switchRunTab(tab.dataset.runTab));
  wireTablist("#page-observatory-head .nav-tab", (tab) => switchObsTab(tab.dataset.view));

  // Runs actions & archive dialog
  $("btn-runs-archive-open")?.addEventListener("click", () => $("runs-archive-dialog")?.showModal());
  $("btn-archive-close")?.addEventListener("click", () => $("runs-archive-dialog")?.close());
  $("btn-launch-open")?.addEventListener("click", () => openLaunchDialog());
  $("btn-launch-close")?.addEventListener("click", () => $("launch-dialog")?.close());
  $("btn-launch-cancel-dialog")?.addEventListener("click", () => $("launch-dialog")?.close());
  $("launch-form")?.addEventListener("submit", handleLaunchSubmit);
  $("btn-cancel-run")?.addEventListener("click", handleCancelActiveRun);
  $("btn-node-detail-close")?.addEventListener("click", () => $("node-detail-dialog")?.close());

  wireDialogBackdropDismiss($("runs-archive-dialog"));
  wireDialogBackdropDismiss($("settings-dialog"));
  wireDialogBackdropDismiss($("node-detail-dialog"));
  wireDialogBackdropDismiss($("launch-dialog"));

  // Observatory run selector & SCADG zoom/ledger controls
  $("obs-run-select")?.addEventListener("change", (e) => {
    if (e.target.value) selectRun(e.target.value);
  });
  $("btn-scadg-zoom-in")?.addEventListener("click", () => {
    state.scadgZoom = Math.min(1.8, Number((state.scadgZoom + 0.15).toFixed(2)));
    renderScadgView();
  });
  $("btn-scadg-zoom-out")?.addEventListener("click", () => {
    state.scadgZoom = Math.max(0.6, Number((state.scadgZoom - 0.15).toFixed(2)));
    renderScadgView();
  });
  $("btn-scadg-zoom-reset")?.addEventListener("click", () => {
    state.scadgZoom = 1;
    renderScadgView();
  });
  $("btn-scadg-fit")?.addEventListener("click", () => {
    state.scadgZoom = state.scadgFitZoom || 0.85;
    renderScadgView();
  });
  $("btn-scadg-ledger-jump")?.addEventListener("click", () => {
    $("scadg-ledger-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // Concourse search & filter pills
  $("run-search")?.addEventListener("input", (e) => {
    state.runSearch = e.target.value;
    renderRunConcourse();
  });
  $("btn-refresh-runs")?.addEventListener("click", async () => {
    await fetchRuns({ autoSelect: false });
    if (state.activeRunId) await loadRunDetail(state.activeRunId);
    showToast("Refreshed run archive");
  });
  document.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.runFilter = pill.dataset.runFilter || "all";
      document.querySelectorAll(".filter-pill").forEach((p) => {
        p.classList.toggle("active", p === pill);
      });
      renderRunConcourse();
    });
  });

  // SCADG filters
  const onScadgSearch = (e) => {
    state.scadgSearch = e.target.value;
    renderScadgView();
  };
  $("scadg-search")?.addEventListener("input", onScadgSearch);
  $("scadg-search")?.addEventListener("search", onScadgSearch);
  $("scadg-kind-filter")?.addEventListener("change", (e) => {
    state.scadgKind = e.target.value;
    renderScadgView();
  });
  $("scadg-status-filter")?.addEventListener("change", (e) => {
    state.scadgStatus = e.target.value;
    renderScadgView();
  });
  $("btn-clear-trace")?.addEventListener("click", () => {
    state.tracedNodeId = null;
    renderScadgView();
  });

  // Prompt collapse & copy helpers
  $("btn-prompt-toggle")?.addEventListener("click", () => {
    const body = $("verdict-prompt-body");
    const btn = $("btn-prompt-toggle");
    const hint = $("prompt-toggle-hint");
    if (!body || !btn) return;
    const nextExpanded = body.hasAttribute("hidden");
    if (state.activeRunId) state.promptToggledByRun.set(state.activeRunId, nextExpanded);
    body.toggleAttribute("hidden", !nextExpanded);
    btn.setAttribute("aria-expanded", nextExpanded ? "true" : "false");
    if (hint) hint.textContent = nextExpanded ? "Hide" : "Show";
  });

  $("btn-copy-prompt")?.addEventListener("click", async () => {
    if (state.detail?.prompt && navigator.clipboard) {
      await navigator.clipboard.writeText(state.detail.prompt);
      showToast("Prompt copied");
    }
  });
  $("btn-relaunch-prompt")?.addEventListener("click", () => openLaunchDialog(state.detail?.prompt || ""));
  $("btn-delete-run")?.addEventListener("click", () => handleDeleteRunClick(state.activeRunId));

  const copyAnswerFn = async () => {
    if (state.detail?.final_answer && navigator.clipboard) {
      await navigator.clipboard.writeText(state.detail.final_answer);
      showToast("Final answer copied");
    }
  };
  $("btn-copy-answer")?.addEventListener("click", copyAnswerFn);
  $("btn-overview-copy-answer")?.addEventListener("click", copyAnswerFn);

  $("analytics-range-filter")?.addEventListener("change", (e) => {
    state.analyticsRange = e.target.value || "all";
    renderAnalytics();
  });

  $("btn-copy-mcp-config")?.addEventListener("click", async () => {
    const txt = $("mcp-client-config-pre")?.textContent;
    if (txt && navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showToast("MCP client JSON copied");
    }
  });
  $("btn-copy-quickstart")?.addEventListener("click", async () => {
    const txt = $("docs-quickstart-pre")?.textContent;
    if (txt && navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showToast("Quick Start commands copied");
    }
  });
  $("btn-copy-eval-http")?.addEventListener("click", async () => {
    const txt = $("docs-eval-http-pre")?.textContent;
    if (txt && navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showToast("Streamable HTTP MCP config copied");
    }
  });
  $("btn-copy-eval-stdio")?.addEventListener("click", async () => {
    const txt = $("docs-eval-stdio-pre")?.textContent;
    if (txt && navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showToast("Stdio MCP config copied");
    }
  });

  // Workbench Inline Chatbot Answer Actions
  $("btn-wb-goto-run")?.addEventListener("click", async () => {
    const rid = state.workbenchRunId;
    if (rid && state.activeRunId !== rid) await selectRun(rid);
    navigatePage("runs", { subTab: "overview" });
  });
  $("btn-wb-goto-scadg")?.addEventListener("click", async () => {
    const rid = state.workbenchRunId;
    if (rid && state.activeRunId !== rid) await selectRun(rid);
    navigatePage("observatory", { subTab: "scadg" });
  });
  $("btn-wb-goto-proofs")?.addEventListener("click", async () => {
    const rid = state.workbenchRunId;
    if (rid && state.activeRunId !== rid) await selectRun(rid);
    navigatePage("runs", { subTab: "proofs" });
  });
  $("btn-wb-goto-compare")?.addEventListener("click", () => {
    if (state.workbenchComparePair) {
      const tSel = $("compare-team-select");
      const bSel = $("compare-base-select");
      if (tSel) tSel.value = state.workbenchComparePair.team;
      if (bSel) bSel.value = state.workbenchComparePair.baseline;
    }
    navigatePage("compare");
    loadBlindComparison({ freshSeed: true });
  });
  $("btn-wb-copy-answer")?.addEventListener("click", async () => {
    const txt = state.detail?.run_id === state.workbenchRunId ? state.detail?.final_answer : "";
    if (txt && navigator.clipboard) {
      await navigator.clipboard.writeText(txt);
      showToast("Verified answer copied");
    }
  });
  $("btn-wb-thread-cancel")?.addEventListener("click", handleCancelActiveRun);
  $("btn-wb-thread-dismiss")?.addEventListener("click", () => {
    state.workbenchRunId = null;
    state.workbenchPromptDraft = "";
    state.workbenchComparePair = null;
    renderWorkbenchThread();
  });

  // Product Demo YouTube embed swapper & timestamp chapters
  $("demo-yt-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const inputEl = $("demo-yt-url-input");
    const errEl = $("demo-embed-error");
    const raw = inputEl?.value || "";
    const vid = parseYouTubeVideoId(raw);
    if (!vid) {
      const msg = String(raw).trim()
        ? "Enter a valid YouTube URL or 11-character video ID."
        : "Paste a YouTube walkthrough link or 11-character video ID first.";
      if (errEl) {
        errEl.textContent = msg;
        errEl.removeAttribute("hidden");
      }
      inputEl?.focus();
      showToast(msg);
      return;
    }
    applyDemoVideo(vid, { persist: true });
    showToast(`Loaded YouTube video ${vid}`);
  });
  $("btn-demo-reset-video")?.addEventListener("click", () => {
    if ($("demo-yt-url-input")) $("demo-yt-url-input").value = "";
    try {
      window.localStorage.removeItem("coc_demo_youtube_id");
    } catch {
      // ignore
    }
    applyDemoVideo("");
    showToast("Unloaded external video preview (offline mode)");
  });
  document.querySelectorAll("[data-demo-seek]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const vid = getSavedDemoVideoId();
      if (!vid) {
        const msg = "Load a YouTube walkthrough video first to jump to timestamps.";
        $("demo-yt-url-input")?.focus();
        showToast(msg);
        return;
      }
      const sec = Number(btn.dataset.demoSeek || 0);
      applyDemoVideo(vid, { startSec: sec, autoplay: true });
      $("demo-yt-iframe")?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });

  // Blind A/B Gate controls
  $("btn-toggle-compare-picker")?.addEventListener("click", () => {
    const pnl = $("compare-picker-panel");
    const btn = $("btn-toggle-compare-picker");
    if (!pnl || !btn) return;
    const show = pnl.hasAttribute("hidden");
    pnl.toggleAttribute("hidden", !show);
    btn.setAttribute("aria-expanded", show ? "true" : "false");
  });
  $("compare-team-select")?.addEventListener("change", () => loadBlindComparison({ freshSeed: true }));
  $("compare-base-select")?.addEventListener("change", () => loadBlindComparison({ freshSeed: true }));
  $("btn-load-compare")?.addEventListener("click", () => loadBlindComparison({ freshSeed: true }));
  $("btn-compare-shuffle")?.addEventListener("click", () => loadBlindComparison({ freshSeed: true }));
  $("btn-reveal-identities")?.addEventListener("click", () => {
    state.compareRevealed = !state.compareRevealed;
    renderBlindComparison();
  });

  // Delegated click handlers across workspace
  document.addEventListener("click", (e) => {
    const pop = $("notif-popover");
    if (pop && !pop.hasAttribute("hidden") && !e.target.closest(".notif-wrap")) {
      pop.setAttribute("hidden", "");
      $("btn-notifications")?.setAttribute("aria-expanded", "false");
    }
    if (!e.target.closest(".profile-wrap")) {
      closeProfilePopover();
    }

    const sampleBtn = e.target.closest("[data-sample-prompt]");
    if (sampleBtn) {
      const inp = $("user-prompt-input");
      if (inp) {
        inp.value = sampleBtn.dataset.samplePrompt || "";
        inp.focus();
        showToast("Sample prompt loaded — click Run Verification");
      }
      return;
    }

    const userPickRun = e.target.closest("[data-user-pick-run]");
    if (userPickRun) {
      selectRun(userPickRun.dataset.userPickRun);
      navigatePage("runs", { subTab: "overview" });
      return;
    }

    const jumpRunTab = e.target.closest("[data-jump-run-tab]");
    if (jumpRunTab) {
      const targetTab = jumpRunTab.dataset.jumpRunTab;
      if (jumpRunTab.dataset.inspectId) state.inspectedNodeId = jumpRunTab.dataset.inspectId;
      switchRunTab(targetTab);
      return;
    }

    const deleteBtn = e.target.closest("[data-delete-run]");
    if (deleteBtn) {
      e.preventDefault();
      e.stopPropagation();
      handleDeleteRunClick(deleteBtn.dataset.deleteRun);
      return;
    }

    const runBtn = e.target.closest("[data-run-id]");
    if (runBtn) {
      state.pendingDeleteRunId = null;
      selectRun(runBtn.dataset.runId);
      $("runs-archive-dialog")?.close();
      if (state.page !== "observatory") navigatePage("runs", { subTab: "overview" });
      return;
    }

    const graphNode = e.target.closest("[data-scadg-graph-id]");
    if (graphNode) {
      const nid = graphNode.dataset.scadgGraphId;
      state.tracedNodeId = nid;
      inspectNode(nid);
      return;
    }

    const openModalBtn = e.target.closest("[data-open-node-modal]");
    if (openModalBtn) {
      openNodeDetailModal(openModalBtn.dataset.openNodeModal);
      return;
    }

    const citeBtn = e.target.closest("[data-cite-id]");
    if (citeBtn) {
      const nid = citeBtn.dataset.citeId;
      inspectNode(nid);
      if (state.page === "workbench" || $("node-detail-dialog")?.open) openNodeDetailModal(nid);
      return;
    }

    const inspectBtn = e.target.closest("[data-inspect-id]");
    if (inspectBtn) {
      inspectNode(inspectBtn.dataset.inspectId);
      return;
    }

    const scadgBtn = e.target.closest("[data-scadg-id]");
    if (scadgBtn) {
      const nid = scadgBtn.dataset.scadgId;
      state.tracedNodeId = state.tracedNodeId === nid ? null : nid;
      inspectNode(nid);
      return;
    }

    const jumpNode = e.target.closest("[data-jump-node]");
    if (jumpNode) {
      const nid = jumpNode.dataset.jumpNode;
      const targetEntry = state.nodeIndex.get(nid);
      state.tracedNodeId = nid;
      state.inspectedNodeId = nid;
      if (state.page === "runs") {
        switchRunTab(targetEntry?.kind === "task" ? "execution" : "scadg");
      } else {
        navigatePage("observatory", { subTab: targetEntry?.kind === "task" ? "dag" : "scadg" });
      }
      return;
    }

    const jumpPatch = e.target.closest("[data-jump-patch]");
    if (jumpPatch) {
      const pid = jumpPatch.dataset.jumpPatch;
      state.highlightedPatchId = pid;
      if (state.page === "runs") switchRunTab("logs");
      else navigatePage("observatory", { subTab: "rework" });
      requestAnimationFrame(() => {
        document.getElementById(`diff-card-${pid}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      return;
    }

    const clearFilter = e.target.closest("[data-clear-filter]");
    if (clearFilter) {
      const key = clearFilter.dataset.clearFilter;
      if (key === "all" || key === "kind") {
        state.scadgKind = "all";
        if ($("scadg-kind-filter")) $("scadg-kind-filter").value = "all";
      }
      if (key === "all" || key === "status") {
        state.scadgStatus = "all";
        if ($("scadg-status-filter")) $("scadg-status-filter").value = "all";
      }
      if (key === "all" || key === "search") {
        state.scadgSearch = "";
        if ($("scadg-search")) $("scadg-search").value = "";
      }
      renderScadgView();
      return;
    }

    const pairBtn = e.target.closest("[data-pair-team]");
    if (pairBtn) {
      if ($("compare-team-select")) $("compare-team-select").value = pairBtn.dataset.pairTeam;
      if ($("compare-base-select")) $("compare-base-select").value = pairBtn.dataset.pairBase;
      loadBlindComparison({ freshSeed: true });
      return;
    }

    const voteBtn = e.target.closest(".btn-vote");
    if (voteBtn && state.compareData) {
      const vote = voteBtn.dataset.vote;
      state.compareVote = vote;
      try {
        window.localStorage.setItem(
          `coc_vote:${state.compareData.team_run_id}:${state.compareData.baseline_run_id}:${state.compareData.seed}`,
          vote,
        );
      } catch {
        // ignore storage errors
      }
      renderBlindComparison();
      showToast(`Recorded blind vote: ${vote === "TIE" ? "Tie" : `Response ${vote}`}`);
    }
  });

  // Keyboard activation & Escape dismiss across popovers/drawers
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeSidebarDrawer();
      closeProfilePopover();
      const notifPop = $("notif-popover");
      if (notifPop && !notifPop.hasAttribute("hidden")) {
        notifPop.setAttribute("hidden", "");
        $("btn-notifications")?.setAttribute("aria-expanded", "false");
      }
      return;
    }
    if (e.key !== "Enter" && e.key !== " ") return;
    const gNode = e.target.closest?.("[data-scadg-graph-id]");
    if (gNode) {
      e.preventDefault();
      state.tracedNodeId = gNode.dataset.scadgGraphId;
      inspectNode(gNode.dataset.scadgGraphId);
      return;
    }
    const dNode = e.target.closest?.(".dag-node-group[data-inspect-id]");
    if (dNode) {
      e.preventDefault();
      inspectNode(dNode.dataset.inspectId);
    }
  });
}

/* ---------- Boot ---------- */
async function init() {
  applyTheme();

  let savedSidebar = null;
  try {
    savedSidebar = window.localStorage.getItem("coc_sidebar_collapsed");
  } catch {
    savedSidebar = null;
  }
  const initialCollapsed =
    window.innerWidth <= 900 ? true : savedSidebar === "1";
  applySidebarCollapsed(initialCollapsed);
  if ($("demo-video-id-pill")) $("demo-video-id-pill").textContent = getSavedDemoVideoId() || "Offline Preview";
  applyAuthProfile();

  wireEvents();
  await fetchCapabilities();
  await syncServerAuthSession();
  applyAuthProfile();
  if (getAuthSession()) {
    await fetchRuns({ autoSelect: true });
  } else {
    resetWorkspaceForProfile();
  }

  const params = new URLSearchParams(window.location.search);
  const reqPage = (params.get("page") || "").toLowerCase();
  const reqTab = (params.get("tab") || "").toLowerCase();
  const reqRtab = (params.get("rtab") || "").toLowerCase();
  const reqPanel = (params.get("panel") || "").toLowerCase();

  if (reqTab === "compare" || reqPage === "compare") {
    navigatePage("compare");
  } else if (reqPage === "observatory" || ["scadg", "dag", "comms", "rework"].includes(reqTab)) {
    navigatePage("observatory", { subTab: reqTab || "scadg" });
  } else if (reqPage === "runs" || reqPanel === "admin") {
    navigatePage("runs", { subTab: reqRtab || "overview" });
  } else if (["workbench", "analytics", "demo", "auth", "login", "register", "mcp", "docs"].includes(reqPage)) {
    navigatePage(reqPage);
  } else {
    navigatePage("landing");
  }
}

init();
