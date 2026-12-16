/* Spire UI — vanilla JS, no build step, no external requests (PLAN.md §4.8).
 *
 * Views: Ingest (drop zones + SSE stage progress + count chips), Explore (search, node card, call tree,
 * related objects, definition) and Cascade (events, blocker / info strips, Hop 1 / 2 / 3+ cards, inspector with
 * the streamed audit). All DOM is built with h(); API text is never parsed as HTML.
 */
"use strict";

(() => {
  // ------------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "dataset") Object.assign(el.dataset, v);
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  /** Flatten and drop null / false, for append() and replaceChildren() (which stringify null and arrays). */
  const kids = (...xs) => xs.flat(Infinity).filter((x) => x != null && x !== false);

  const short = (id) => (id && id.includes(":") ? id.slice(id.indexOf(":") + 1) : id || "");
  const kindOf = (id) => (id && id.includes(":") ? id.slice(0, id.indexOf(":")) : "");
  const enc = encodeURIComponent;
  const fmt = (x, d = 2) => (typeof x === "number" ? x.toFixed(d) : "–");

  const SEV_LABEL = {
    HARD_BREAK: "Hard break", SOFT_IMPACT: "Soft impact", FALSE_POSITIVE: "False positive",
    hard: "hard", soft: "soft", pending_ollama: "Pending Ollama", queued: "Queued", running: "Auditing…",
    failed: "Failed", unparsed: "Unparsed", skipped: "Skipped",
  };
  const PATH_ICON = { schema: "◆", data: "⇢", call: "↑", app: "‹›" };
  const LANG_BADGE = { csharp: "C#", python: "Py" };
  const LANG_NAME = { sql: "T-SQL", csharp: "C#", python: "Python" };
  const langBadge = (lang) => (LANG_BADGE[lang]
    ? h("span", { class: "badge lang-badge", "data-lang": lang, title: LANG_NAME[lang] }, LANG_BADGE[lang]) : null);
  const FLAG_KEYS = ["has_select_star", "has_dynamic_sql", "uses_temp_tables", "uses_table_vars", "has_insert_exec",
    "has_positional_insert", "uses_synonyms", "has_try_catch", "is_schemabound", "schemabound"];

  const state = {
    health: null,
    events: [],
    eventId: null,
    radius: null,
    cards: new Map(),          // node_id -> {el, node}
    inspected: null,           // node_id in the inspector
    auditSource: null,         // EventSource of the inspector's audit
    auditSeq: 0,               // verdict arrival counter (data-audit-seq on cards)
    lastHealthKey: "",
  };

  async function api(path, opts = {}) {
    const r = await fetch(path, opts);
    let body = null;
    try { body = await r.json(); } catch { /* empty or non-JSON body */ }
    if (!r.ok) {
      const d = body && body.detail;
      const msg = typeof d === "string" ? d : d ? JSON.stringify(d) : `${r.status} ${r.statusText}`;
      const err = new Error(msg);
      err.status = r.status;
      err.body = body;
      throw err;
    }
    return body;
  }

  let toastTimer = null;
  function toast(msg, kind = "info") {
    const t = $("#toast");
    t.textContent = msg;
    t.dataset.kind = kind;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, kind === "error" ? 7000 : 3500);
  }

  /** Read an SSE stream until one of `terminal` arrives (or the server closes it). The server replays a job's
   *  events from the start on every connect, so the source is closed at the end instead of letting EventSource
   *  reconnect. Resolves with {event, data}. */
  function stream(url, handlers, terminal = ["complete", "error"]) {
    return new Promise((resolve) => {
      const es = new EventSource(url);
      let done = false;
      const finish = (event, data) => {
        if (done) return;
        done = true;
        es.close();
        resolve({ event, data, source: es });
      };
      const names = new Set([...Object.keys(handlers), ...terminal, "error"]);
      for (const name of names) {
        es.addEventListener(name, (ev) => {
          if (!(ev instanceof MessageEvent) || ev.data === undefined) {
            if (name === "error") finish("closed", null);   // connection closed / failed
            return;
          }
          let data = null;
          try { data = JSON.parse(ev.data); } catch { data = ev.data; }
          try { handlers[name] && handlers[name](data); } catch (e) { console.error(e); }
          if (terminal.includes(name)) finish(name, data);
        });
      }
      handlers._source && handlers._source(es);
    });
  }

  // ------------------------------------------------------------------ views
  const VIEWS = ["ingest", "explore", "cascade"];
  function showView(name) {
    if (!VIEWS.includes(name)) name = "ingest";
    for (const v of VIEWS) $(`#view-${v}`).hidden = v !== name;
    for (const b of $$(".nav-tab")) {
      if (b.dataset.view === name) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    }
    if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
    if (name !== "cascade") closeInspector();
  }

  // ------------------------------------------------------------------ theme
  function initTheme() {
    const saved = localStorage.getItem("spire-theme");
    if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
    $("#theme-toggle").addEventListener("click", () => {
      const cur = document.documentElement.dataset.theme
        || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      localStorage.setItem("spire-theme", next);
      restyleGraphs();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => restyleGraphs());
  }

  // ------------------------------------------------------------------ health
  let healthTimer = null;
  async function refreshHealth() {
    clearTimeout(healthTimer);
    try {
      const hl = await api("/api/health");
      const prev = state.health;
      state.health = hl;
      const q = $("#qdrant-pill");
      q.dataset.status = hl.qdrant === "ready" ? "ready" : hl.qdrant === "memory" ? "memory" : "offline";
      q.textContent = `Qdrant ${hl.qdrant}`;
      q.title = hl.qdrant === "memory" ? "In-memory vector index (Qdrant unreachable or fake services)"
        : "Vector index";
      if (hl.pending_embeddings) q.title += ` · ${hl.pending_embeddings} objects waiting for embeddings`;
      const o = $("#ollama-pill");
      o.dataset.status = hl.ollama;
      o.textContent = `Ollama ${hl.ollama}`;
      o.title = (hl.audit_model ? `Audit model ${hl.audit_model}` : "No audit model resolved")
        + (state.digest ? ` @ ${state.digest.slice(0, 12)}` : "") + " · click to re-check now";
      $("#resume-audits").hidden = !(hl.pending_audits > 0);
      $("#resume-audits").textContent = `Resume audits (${hl.pending_audits})`;
      $("#drop-batch2").setAttribute("aria-disabled", hl.batch1 ? "false" : "true");
      updateAuditButtons();
      const key = `${hl.ollama}|${hl.pending_audits}`;
      if (prev && key !== state.lastHealthKey && state.eventId) loadRadius({ quiet: true });
      state.lastHealthKey = key;
    } catch (e) {
      for (const id of ["#qdrant-pill", "#ollama-pill"]) {
        $(id).dataset.status = "offline";
      }
      $("#ollama-pill").textContent = "API unreachable";
    }
    healthTimer = setTimeout(refreshHealth, 5000);
  }

  async function loadOllamaDetails() {
    try {
      const rep = await api("/api/health/ollama");
      const model = rep.resolved_audit_model;
      state.digest = model && rep.digests ? rep.digests[model] : null;
      const warn = (rep.checks || []).filter((c) => c.status !== "ok").map((c) => `${c.name}: ${c.message}`);
      if (warn.length) $("#ollama-pill").title += "\n" + warn.join("\n");
    } catch { /* health pill already shows the state */ }
  }

  async function recheckOllama({ quiet = false } = {}) {
    const o = $("#ollama-pill");
    o.textContent = "Ollama …";
    try {
      const rep = await api("/api/health/ollama/recheck", { method: "POST" });
      if (!quiet) toast(`Ollama ${rep.status}${rep.resolved_audit_model ? ` · ${rep.resolved_audit_model}` : ""}`);
      await refreshHealth();
      await loadOllamaDetails();
      return rep;
    } catch (e) {
      toast(`Re-check failed: ${e.message}`, "error");
      await refreshHealth();
      return null;
    }
  }

  async function resumeAudits() {
    const btn = $("#resume-audits");
    btn.disabled = true;
    try {
      const rep = await recheckOllama({ quiet: true });
      if (!rep || rep.status === "offline") {
        toast("Ollama is still offline; audits stay pending.", "error");
        return;
      }
      let jobId = rep.resume_job;
      if (!jobId) jobId = (await api("/api/audit/queue/resume", { method: "POST" })).job_id;
      toast("Resuming pending audits…");
      await followAuditJob(jobId);
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      refreshHealth();
    }
  }

  // ------------------------------------------------------------------ ingest
  const CHIP_LABELS = [
    ["files", "files"], ["tables", "tables"], ["columns", "columns"], ["views", "views"], ["procs", "procs"],
    ["funcs", "functions"], ["triggers", "triggers"], ["constraints", "constraints"], ["synonyms", "synonyms"],
    ["result_set_columns", "result-set columns"], ["output_params", "output params"],
    ["call_edges", "call edges"], ["code_files", "code files"], ["cs_classes", "C# classes"],
    ["cs_methods", "C# methods"], ["py_modules", "Py modules"], ["py_classes", "Py classes"],
    ["py_functions", "Py functions"], ["app_edges", "app edges"], ["warnings", "warnings"],
  ];
  // application-code chips only show when the upload had application code
  const APP_CHIPS = new Set(["code_files", "cs_classes", "cs_methods", "py_modules", "py_classes", "py_functions",
    "app_edges"]);

  function renderChips(counts) {
    const box = $("#count-chips");
    box.replaceChildren(...CHIP_LABELS.filter(([k]) => counts[k] != null && !(APP_CHIPS.has(k) && !counts[k]))
      .map(([k, label]) =>
      h("span", { class: "chip", "data-key": k }, h("b", {}, counts[k]), ` ${label}`)));
  }

  function setupDropzone(batch) {
    const zone = $(`#drop-batch${batch}`);
    const input = $(`#file-batch${batch}`);
    const open = () => {
      if (zone.getAttribute("aria-disabled") === "true") {
        toast("Upload Batch 1 first.", "error");
        return;
      }
      input.click();
    };
    zone.addEventListener("click", (e) => { if (!e.target.closest("input, button")) open(); });
    zone.addEventListener("keydown", (e) => {
      if (e.target === zone && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); open(); }
    });
    const folder = $(`#folder-batch${batch}`);
    if (folder) {
      $(`#pick-folder-batch${batch}`).addEventListener("click", (e) => { e.stopPropagation(); folder.click(); });
      folder.addEventListener("change", () => {
        // a folder brings everything: keep what Batch 1 accepts (the server still applies code.exclude_globs)
        const files = [...folder.files].filter((f) => /\.(sql|cs|py)$/i.test(f.name));
        folder.value = "";
        if (!files.length) { toast("The folder has no .sql, .cs or .py files.", "error"); return; }
        uploadBatch(batch, files);
      });
    }
    input.addEventListener("change", () => {
      const files = [...input.files];
      input.value = "";
      uploadBatch(batch, files);
    });
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      if (zone.getAttribute("aria-disabled") === "true") { toast("Upload Batch 1 first.", "error"); return; }
      uploadBatch(batch, [...e.dataTransfer.files]);
    });
  }

  function stageText(d) {
    const st = d.status && !["done"].includes(d.status) ? ` · ${d.status}` : "";
    const extra = d.stage === "index" && d.indexed != null ? ` (${d.indexed}/${d.objects})`
      : d.stage === "events" && d.events != null ? ` (${d.events})`
        : d.stage === "scan_code" && d.objects != null ? ` (${d.files} files, ${d.objects} objects, ${d.refs} refs)`
          : "";
    return `${d.stage}${st}${extra}`;
  }

  async function uploadBatch(batch, files) {
    if (!files.length) return;
    const list = $(`#stages-batch${batch}`);
    list.replaceChildren();
    const fd = new FormData();
    // a folder upload keeps relative paths: they become the app nodes' file_path and Python package names
    for (const f of files) fd.append("files", f, f.webkitRelativePath || f.name);
    let res;
    try {
      res = await api(`/api/batches/${batch}`, { method: "POST", body: fd });
    } catch (e) {
      list.append(h("li", { class: "stage", "data-status": "error" }, e.message));
      toast(e.message, "error");
      return;
    }
    const stages = new Map();
    const markDone = () => {
      for (const li of stages.values()) {
        if (li.dataset.status !== "running") continue;
        li.dataset.status = "done";
        li.textContent = li.textContent.replace(" · running", "");
      }
    };
    const out = await stream(`/api/jobs/${res.job_id}/events`, {
      stage: (d) => {
        markDone();
        let li = stages.get(d.stage);
        if (!li) {
          li = h("li", { class: "stage", "data-stage": d.stage });
          stages.set(d.stage, li);
          list.append(li);
        }
        li.dataset.status = d.status === "indexed" ? "done" : d.status || "running";
        li.textContent = stageText(d);
        li.title = d.notice || d.reason || "";
      },
      counts: (d) => { if (batch === 1) renderChips(d); },
      warning: (d) => $("#ingest-warnings").append(h("li", {}, d.message || JSON.stringify(d))),
    });
    markDone();
    if (out.event === "complete") {
      list.append(h("li", { class: "stage", "data-status": "done" }, "complete"));
      if (batch === 1) {
        renderChips(out.data.counts);
        toast(`Batch 1 loaded: ${out.data.counts.tables} tables, ${out.data.counts.procs} procs.`);
        resetCascade();
        await refreshHealth();
        await loadSummary();
      } else {
        toast(`Migration loaded: ${out.data.events.length} events.`);
        await refreshHealth();
        await loadEvents();
        showView("cascade");
        if (state.events.length) selectEvent(state.events[0].id);
      }
    } else {
      const msg = out.data && (out.data.message || out.data.detail) || "the job ended without a result";
      list.append(h("li", { class: "stage", "data-status": "error" }, `error: ${msg}`));
      toast(`Batch ${batch} failed: ${msg}`, "error");
    }
  }

  async function loadSummary() {
    let s;
    try { s = await api("/api/summary"); } catch { return; }
    renderChips(s.counts || {});
    const list = (title, items) => h("section", { class: "panel" }, h("h4", {}, title),
      h("ol", {}, items.map((it) => h("li", {},
        h("button", { type: "button", class: "linkish", onclick: () => { showView("explore"); showNode(it.node_id); } },
          short(it.node_id)), ` ${fmt(it.score, 3)}`))));
    const flags = Object.entries(s.flags || {}).filter(([, v]) => v);
    const idx = s.index || {};
    $("#ingest-summary").replaceChildren(
      list("Top authority (most depended on)", s.top_authority || []),
      list("Top hub (most dependencies)", s.top_hub || []),
      h("section", { class: "panel" }, h("h4", {}, "Flags"),
        h("ul", {}, flags.map(([k, v]) => h("li", {}, `${k.replace(/^(has|uses|is)_/, "")}: ${v}`))),
        h("h4", {}, "Search index"),
        h("p", {}, `${idx.status || "–"}${idx.indexed != null ? ` · ${idx.indexed}/${idx.objects} objects` : ""}`
          + (idx.pending ? ` · ${idx.pending} pending embeddings` : "")),
        idx.notice ? h("p", { class: "notice" }, idx.notice) : null),
    );
    $("#ingest-warnings").replaceChildren(...(s.warnings || []).map((w) =>
      h("li", {}, typeof w === "string" ? w : w.message || JSON.stringify(w))));
  }

  // ------------------------------------------------------------------ explore
  const checked = (sel) => $$(`${sel} input:checked`).map((i) => i.value).join(",");

  async function runSearch() {
    const params = new URLSearchParams({ q: $("#search-q").value.trim(), mode: $("#search-mode").value, limit: 25 });
    const types = checked("#search-types");
    const flags = checked("#search-flags");
    const languages = checked("#search-languages");
    if (types) params.set("types", types);
    if (languages) params.set("languages", languages);
    if (flags) params.set("flags", flags);
    const notice = $("#search-notice");
    let res;
    try {
      res = await api(`/api/search?${params}`);
    } catch (e) {
      if (e.status === 503 && e.body) res = e.body;
      else { toast(e.status === 409 ? "Upload Batch 1 first." : e.message, "error"); return; }
    }
    notice.hidden = !res.notice;
    notice.textContent = res.notice || "";
    const ol = $("#search-results");
    ol.replaceChildren(...res.hits.map((hit) => {
      const p = hit.payload || {};
      const flagList = FLAG_KEYS.filter((k) => p[k]).map((k) => k.replace(/^(has|uses|is)_/, ""));
      return h("li", {}, h("button", {
        type: "button", class: "result", "data-node": hit.node_id,
        onclick: (e) => {
          for (const b of $$(".result")) b.removeAttribute("aria-selected");
          e.currentTarget.setAttribute("aria-selected", "true");
          showNode(hit.node_id);
        },
      },
      h("div", { class: "name" }, p.object_name || hit.object_name || short(hit.node_id)),
      h("div", { class: "meta" },
        h("span", { class: "kind" }, p.object_type || hit.object_type || kindOf(hit.node_id)),
        langBadge(p.language),
        hit.score != null ? h("span", {}, `score ${fmt(hit.score, 3)}`) : null,
        h("span", {}, hit.match),
        hit.target ? h("span", {}, `→ ${short(hit.target)}`) : null,
        flagList.map((f) => h("span", { class: "flag" }, f)))));
    }));
    if (!res.hits.length) ol.append(h("li", { class: "placeholder" }, "No matches."));
  }

  // ------------------------------------------------------------------ syntax highlighting
  // A small tokenizer per language (keywords, strings, comments, numbers, variables / attributes), no library.
  // Groups: 1 comment, 2 string, 3 variable (SQL) or attribute / decorator, 4 number, 5 word.
  const words = (s) => new Set(s.split(/\s+/).filter(Boolean));
  const SYNTAX = {
    sql: {
      rx: /(--[^\n]*|\/\*[\s\S]*?\*\/)|(N?'(?:[^']|'')*')|(@@?[A-Za-z_]\w*)|(\b\d+(?:\.\d+)?\b)|(\[[^\]\n]*\]|\b[A-Za-z_]\w*\b)/g,
      kw: words(`add all alter and as asc begin between by case cast catch check close column commit constraint
        create cross cursor declare default delete desc distinct drop else end exec execute exists fetch for foreign
        from full function go group having if in index inner insert into is join key left like merge not null of on
        open or order outer output over partition primary print proc procedure raiserror references return returns
        right rollback schemabinding select set table then throw top tran transaction trigger truncate try union
        unique update use values view when where while with`),
      ci: true,
    },
    csharp: {
      rx: /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("{3}[\s\S]*?"{3}|\$?@\$?"(?:[^"]|"")*"|\$?"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)')|((?<=\[)[A-Z]\w*(?=[(\]]))|(\b\d+(?:\.\d+)?[mMdDfFlLuU]?\b)|(\b[A-Za-z_]\w*\b)/g,
      kw: words(`abstract as async await base bool break byte case catch char checked class const continue decimal
        default delegate do double else enum event explicit extern false finally fixed float for foreach get goto if
        implicit in init int interface internal is lock long namespace new null object operator out override params
        private protected public readonly record ref return sbyte sealed set short sizeof static string struct
        switch this throw true try typeof uint ulong unchecked unsafe ushort using var virtual void volatile when
        where while yield`),
    },
    python: {
      rx: /(#[^\n]*)|([rRbBfFuU]{0,2}(?:"{3}[\s\S]*?"{3}|'{3}[\s\S]*?'{3}|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'))|(@[A-Za-z_][\w.]*)|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*\b)/g,
      kw: words(`False None True and as assert async await break class continue def del elif else except finally
        for from global if import in is lambda nonlocal not or pass raise return try while with yield self`),
    },
  };

  /** Tokens per line: [[{cls, text}, …], …]. The whole text is tokenized, so block comments and multi-line
   *  strings (verbatim C#, triple-quoted Python) keep their colour across lines. */
  function tokenizeLines(text, language) {
    const syn = SYNTAX[language] || SYNTAX.sql;
    const out = [[]];
    const push = (cls, chunk) => chunk.split("\n").forEach((part, i) => {
      if (i) out.push([]);
      if (part) out[out.length - 1].push({ cls, text: part });
    });
    const rx = new RegExp(syn.rx.source, "g");
    let last = 0;
    for (let m; (m = rx.exec(text));) {
      if (!m[0]) { rx.lastIndex++; continue; }
      push(null, text.slice(last, m.index));
      const cls = m[1] !== undefined ? "tok-com" : m[2] !== undefined ? "tok-str"
        : m[3] !== undefined ? (language === "python" || language === "csharp" ? "tok-attr" : "tok-var")
          : m[4] !== undefined ? "tok-num"
            : syn.kw.has(syn.ci ? m[5].toLowerCase() : m[5]) ? "tok-kw" : null;
      push(cls, m[0]);
      last = rx.lastIndex;
    }
    push(null, text.slice(last));
    return out;
  }

  function renderCode(container, lines, { highlights = [], affected = [], language = "sql" } = {}) {
    const hl = new Map(highlights.map((x) => [x.line, x.bindings]));
    const aff = new Set(affected);
    const toks = tokenizeLines(lines.map((ln) => ln.text).join("\n"), language);
    container.dataset.lang = language;
    container.replaceChildren(...lines.map((ln, i) => {
      const b = hl.get(ln.n);
      const cls = ["code-line", b ? "hl-ref" : "", aff.has(ln.n) ? "hl-affected" : ""].filter(Boolean).join(" ");
      const title = b ? b.map((x) => `${x.text} → ${x.binds_to.map(short).join(", ")}`
        + (x.clause ? ` (${x.clause})` : "")).join("\n") : null;
      // the tokens share one span: .code-line is a flex box, which would drop whitespace-only text between items
      return h("div", { class: cls, "data-line": ln.n, title }, h("span", { class: "ln" }, ln.n),
        h("span", { class: "code-text" },
          (toks[i] || []).map((t) => (t.cls ? h("span", { class: t.cls }, t.text) : t.text))));
    }));
  }

  function callTree(nodes, label) {
    if (!nodes.length) return null;
    const render = (list) => h("ul", {}, list.map((c) => h("li", {},
      h("button", { type: "button", class: "linkish call-node", onclick: () => showNode(c.node_id) }, short(c.node_id)),
      c.sites.map((s) => {
        const args = Object.values(s.arg_bindings || {}).map((a) =>
          `${a.param}=${a.kind === "literal" ? a.value : a.kind === "variable" ? a.var : a.kind}`
          + (a.output ? " OUTPUT" : ""));
        const outs = Object.entries(s.output_bindings || {}).map(([p, v]) => `${p}→${v}`);
        const bits = [`line ${s.line}`, s.in_try ? "in TRY" : null, s.return_var ? `${s.return_var} =` : null,
          s.insert_exec_target ? `INSERT ${s.insert_exec_target} EXEC` : null,
          args.length ? `(${args.join(", ")})` : null, outs.length ? `outputs ${outs.join(", ")}` : null];
        return h("span", { class: "call-site" }, bits.filter(Boolean).join(" · "));
      }),
      c.cycle ? h("span", { class: "muted" }, " (cycle)") : null,
      c.children && c.children.length ? render(c.children) : null)));
    return h("div", {}, h("span", { class: "tree-label" }, label), render(nodes));
  }

  async function showNode(nodeId) {
    const card = $("#node-card");
    let n;
    try { n = await api(`/api/nodes/${enc(nodeId)}`); } catch (e) { toast(e.message, "error"); return; }
    card.replaceChildren($("#tpl-node-card").content.cloneNode(true));
    const p = n.payload || {};
    const flags = FLAG_KEYS.filter((k) => n[k] || p[k]).map((k) => k.replace(/^(has|uses|is)_/, ""));
    $(".card-head", card).append(...kids(
      h("span", { class: "kind" }, n.kind + (n.func_type ? ` · ${n.func_type}` : "")),
      h("h3", {}, n.name || short(nodeId)),
      langBadge(n.language),
      [...new Set(flags)].map((f) => h("span", { class: "flag" }, f))));
    const facts = [
      ["Language", n.language && n.language !== "sql" ? LANG_NAME[n.language] || n.language : null],
      ["Frameworks", (n.framework_tags || []).join(", ") || null],
      ["Role", n.class_role || null],
      ["Parent", n.parent ? short(n.parent) : null],
      ["File", n.file_path ? `${n.file_path}${n.start_line ? `:${n.start_line}–${n.end_line}` : ""}` : null],
      ["Signature", n.signature || null],
      ["Source", n.source_file && !n.file_path ? `${n.source_file}:${n.start_line}–${n.end_line}` : null],
      ["Authority / hub", `${fmt(n.hits_authority, 3)} / ${fmt(n.hits_hub, 3)}`],
      ["Type", n.data_type ? `${n.data_type}${n.nullable === false ? " NOT NULL" : ""}` : null],
      ["Target", n.target || null],
      ["Params", (p.params || []).join(", ") || null],
      ["Reads tables", (p.reads_tables || []).join(", ") || null],
      ["Writes tables", (p.writes_tables || []).join(", ") || null],
      ["Reads functions", (p.reads_functions || []).join(", ") || null],
      ["Reads views", (p.reads_views || []).join(", ") || null],
      ["Calls", (p.calls_procs || []).join(", ") || null],
      ["Called by", (p.called_by || []).join(", ") || null],
      ["Unresolved", (n.unresolved_refs || []).map((u) => (typeof u === "string" ? u : u.name || JSON.stringify(u)))
        .join(", ") || null],
    ].filter(([, v]) => v);
    $(".facts", card).append(...facts.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));

    const tree = $("#call-tree", card);
    if (n.kind === "proc") {
      try {
        const cg = await api(`/api/nodes/${enc(nodeId)}/call-graph?depth=4`);
        const parts = [callTree(cg.callees, "Calls"), callTree(cg.callers, "Called by")].filter(Boolean);
        tree.replaceChildren(...(parts.length ? parts : [h("p", { class: "placeholder" }, "No procedure calls.")]));
      } catch (e) { tree.replaceChildren(h("p", { class: "placeholder" }, e.message)); }
    } else {
      tree.replaceChildren(h("p", { class: "placeholder" }, "Only procedures have a call tree."));
    }
    const rel = $("#related", card);
    rel.replaceChildren(...(n.related || []).map((r) => h("li", {},
      h("button", { type: "button", class: "linkish", onclick: () => showNode(r.node_id) }, short(r.node_id)),
      ` · ${r.shared} shared`)));
    if (!rel.children.length) rel.append(h("li", { class: "placeholder" }, "None."));

    const src = $("#node-source", card);
    if (n.has_definition) {
      try {
        const s = await api(`/api/nodes/${enc(nodeId)}/source`);
        renderCode(src, s.lines);
      } catch (e) { src.replaceChildren(h("p", { class: "placeholder" }, e.message)); }
    } else {
      src.replaceChildren(h("p", { class: "placeholder" }, "No definition."));
    }
  }

  // ------------------------------------------------------------------ cascade
  function resetCascade() {
    state.events = [];
    state.eventId = null;
    state.radius = null;
    state.cards.clear();
    $("#event-list").replaceChildren(h("p", { class: "placeholder" }, "Upload a migration (Batch 2) to list its events."));
    $("#event-header").replaceChildren(h("p", { class: "placeholder" }, "Select an event."));
    for (const id of ["#blocker-strip", "#info-strip", "#hop-1", "#hop-2", "#hop-3"]) $(id).replaceChildren();
    closeInspector();
    updateAuditButtons();
    invalidateGraphs();
  }

  async function loadEvents() {
    let res;
    try { res = await api("/api/events"); } catch { return; }
    state.events = res.events;
    $("#event-list").replaceChildren(...res.events.map((ev) => h("button", {
      type: "button", class: `event-item${ev.resolved ? "" : " unresolved"}`, "data-event": ev.id,
      onclick: () => selectEvent(ev.id),
    },
    h("div", { class: "etype" }, ev.type.replaceAll("_", " ")),
    h("div", { class: "etarget" }, short(ev.target)),
    h("div", { class: "ecounts" },
      h("span", {}, `${ev.blockers} blockers`), h("span", {}, `${ev.impacted} impacted`),
      h("span", {}, `${ev.hard} hard`)))));
  }

  function selectEvent(eventId) {
    state.eventId = eventId;
    for (const b of $$(".event-item")) b.setAttribute("aria-current", String(b.dataset.event === eventId));
    const ev = state.events.find((e) => e.id === eventId);
    if (ev) {
      const change = ev.before || ev.after ? `${describe(ev.before)} → ${describe(ev.after)}` : null;
      $("#event-header").replaceChildren(...kids(
        h("div", { class: "card-head" }, h("span", { class: "kind" }, ev.type), h("h3", {}, short(ev.target)),
          (ev.flags || []).map((f) => h("span", { class: "flag" }, f))),
        change ? h("p", { class: "muted" }, change) : null,
        ev.diff ? h("p", { class: "muted" }, `Redefinition diff: ${JSON.stringify(ev.diff)}`) : null,
        h("pre", { class: "code-block" }, ev.statement),
        h("p", { class: "muted" }, `${ev.source_file}:${ev.start_line}`)));
    }
    closeInspector();
    for (const id of ["#blocker-strip", "#info-strip", "#hop-1", "#hop-2", "#hop-3"]) $(id).replaceChildren();
    state.cards.clear();
    $("#audit-progress").textContent = "";
    loadRadius();
    invalidateGraphs();
  }

  function describe(side) {
    if (!side) return "–";
    if (side.data_type) return `${side.data_type}${side.nullable === false ? " NOT NULL" : side.nullable ? " NULL" : ""}`;
    if (side.name) return side.name;
    return Object.entries(side).filter(([k]) => k !== "table").map(([k, v]) => `${k}=${v}`).join(" ");
  }

  function radiusParams() {
    return new URLSearchParams({
      max_hops: $("#param-hops").value || 4, decay: $("#param-decay").value || 0.6,
      data_paths: $("#param-data").checked,
    });
  }

  async function loadRadius({ quiet = false } = {}) {
    if (!state.eventId) return;
    const eventId = state.eventId;
    let br, queue;
    try {
      [br, queue] = await Promise.all([
        api(`/api/events/${enc(eventId)}/blast-radius?${radiusParams()}`),
        api("/api/audit/queue").catch(() => null),
      ]);
    } catch (e) {
      if (!quiet) toast(e.message, "error");
      return;
    }
    if (eventId !== state.eventId) return;
    state.radius = br;
    state.cards.clear();

    const strip = (sel, label, items) => {
      $(sel).replaceChildren(...(items.length ? [h("span", { class: "strip-label" }, label),
        ...items.map((b) => h("span", { class: "chip", "data-node": b.node_id, title: b.remediation_hint || b.reason },
          `${short(b.node_id)} · ${b.reason}`))] : []));
    };
    strip("#blocker-strip", `Blockers (${br.blockers.length})`, br.blockers);
    strip("#info-strip", "Info", br.info || []);

    const pending = new Set((queue ? queue.pending_ollama : []).filter((x) => x.event_id === eventId)
      .map((x) => x.node_id));
    const cols = { 1: $("#hop-1"), 2: $("#hop-2"), 3: $("#hop-3") };
    for (const c of Object.values(cols)) c.replaceChildren();
    for (const [bucket, nodes] of Object.entries(br.hops)) {
      const col = cols[bucket === "1" ? 1 : bucket === "2" ? 2 : 3];
      if (!nodes.length) { col.append(h("p", { class: "placeholder" }, "—")); continue; }
      for (const n of nodes) {
        const el = impactCard(n);
        col.append(el);
        state.cards.set(n.node_id, { el, node: n });
        if (n.audit) setCardAudit(n.node_id, n.audit.status === "done" ? n.audit.severity : n.audit.status, n.audit);
        else if (pending.has(n.node_id)) setCardAudit(n.node_id, "pending_ollama");
      }
    }
    updateAuditButtons();
    if (state.inspected && !state.cards.has(state.inspected)) closeInspector();
  }

  function aliasLines(n, target) {
    const out = [];
    const seen = new Set();
    const refs = [...(n.resolved_refs || [])].sort((a, b) => (a.line || 0) - (b.line || 0));
    for (const r of refs) {
      if (!r.alias) continue;
      const refCol = r.text.split(".").pop().toLowerCase();
      for (const b of r.binds_to) {
        const parts = short(b).split(".");
        if (parts.pop() !== refCol || !parts.length) continue;
        const s = `${r.alias} → ${parts.join(".")}`;
        if (!seen.has(s)) { seen.add(s); out.push(s); }
      }
    }
    const chain = [];
    for (const r of refs) {
      if (r.binds_to.includes(target) && r.clause !== "set_target" && !chain.includes(r.text)) chain.push(r.text);
    }
    for (let i = 1; i < chain.length; i++) out.push(`${chain[i]} ← ${chain[i - 1]}`);
    for (const r of refs.slice(0, 6)) {
      out.push(`line ${r.line}: ${r.text} → ${r.binds_to.map(short).join(", ")}`);
    }
    return out;
  }

  function impactCard(n) {
    const target = state.radius.event.target;
    const best = [...(n.paths || [])].sort((a, b) => a.nodes.length - b.nodes.length)[0];
    const crumb = best ? best.nodes.map(short).join(" → ") : short(n.node_id);
    const tip = [...aliasLines(n, target),
      ...(n.paths || []).slice(0, 4).map((p) => `${p.kind}: ${p.nodes.map(short).join(" → ")}`)].join("\n");
    const kinds = n.path_kinds && n.path_kinds.length ? n.path_kinds : [n.path_kind];
    return h("button", {
      type: "button", class: "impact-card", "data-node": n.node_id, "data-sev": n.severity,
      "data-path-kind": n.path_kind, onclick: () => openInspector(n.node_id),
    },
    h("div", { class: "row" },
      kinds.map((k) => h("span", { class: `pk pk-${k}`, title: `${k} path`, "aria-label": `${k} path` },
        PATH_ICON[k] || "•")),
      h("span", { class: "name" }, short(n.node_id)),
      langBadge(n.language),
      h("span", { class: "kind" }, n.kind)),
    h("div", { class: "badges" },
      h("span", { class: "badge audit-badge", "data-sev": "none", hidden: true }),
      h("span", { class: "badge badge-outline heuristic", "data-sev": n.severity, title: "Static heuristic" },
        n.severity),
      n.needs_review ? h("span", { class: "badge badge-review" }, "needs review") : null,
      (n.flags || []).slice(0, 3).map((f) => h("span", { class: "flag" }, f))),
    h("div", { class: "nums" }, `impact ${fmt(n.impact)} · A ${fmt(n.hits_authority)} · H ${fmt(n.hits_hub)}`),
    h("div", { class: "breadcrumb", title: tip }, crumb));
  }

  /** status: a severity (HARD_BREAK…), or queued / running / pending_ollama / failed / unparsed. */
  function setCardAudit(nodeId, status, rec, label) {
    const c = state.cards.get(nodeId);
    if (!c) return;
    const b = $(".audit-badge", c.el);
    b.hidden = false;
    b.dataset.sev = status;
    let text = label || SEV_LABEL[status] || status;
    if (rec && rec.confidence != null && SEV_LABEL[status] && status === status.toUpperCase()) {
      text += ` ${Math.round(rec.confidence * 100)}%`;
    }
    b.textContent = text;
    b.title = rec && rec.error ? `error: ${rec.error}` : rec && rec.cached ? "cached verdict" : "";
    if (["HARD_BREAK", "SOFT_IMPACT", "FALSE_POSITIVE", "failed", "unparsed"].includes(status)) {
      c.el.dataset.auditSeq = String(++state.auditSeq);
    }
  }

  function recordBadge(rec) {
    const v = rec.verdict;
    return {
      status: rec.status === "done" && v ? v.severity : rec.status,
      info: { confidence: v ? v.confidence : null, cached: rec.cached, error: rec.error && rec.error.kind },
    };
  }

  function updateAuditButtons() {
    const can = !!(state.radius && state.cards.size);
    $("#audit-all").disabled = !can;
  }

  async function auditAll() {
    if (!state.eventId) return;
    const btn = $("#audit-all");
    btn.disabled = true;
    try {
      const res = await api(`/api/events/${enc(state.eventId)}/audit-all`, { method: "POST" });
      $("#audit-progress").textContent = `0/${res.total}`;
      await followAuditJob(res.job_id);
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      refreshHealth();
    }
  }

  async function followAuditJob(jobId) {
    const open = new Set();
    const progress = $("#audit-progress");
    const mine = (d) => d && d.event_id === state.eventId;
    const out = await stream(`/api/jobs/${enc(jobId)}/events`, {
      queued: (d) => d.order.forEach((nid, i) => {
        open.add(nid);
        setCardAudit(nid, "queued", null, `Queued #${i + 1}`);
      }),
      audit_started: (d) => { if (mine(d)) setCardAudit(d.node_id, "running"); },
      severity: (d) => { if (mine(d)) setCardAudit(d.node_id, "running", null, `${SEV_LABEL[d.severity]}…`); },
      verdict: (rec) => {
        open.delete(rec.node_id);
        if (rec.event_id !== state.eventId) return;
        const { status, info } = recordBadge(rec);
        setCardAudit(rec.node_id, status, info);
        if (state.inspected === rec.node_id) renderAudit(rec);
      },
      audit_error: (d) => {
        open.delete(d.node_id);
        if (mine(d)) setCardAudit(d.node_id, d.status, { error: d.kind });
      },
      progress: (d) => { progress.textContent = `${d.done}/${d.total} audited`; },
      pending_ollama: (d) => {
        for (const nid of open) setCardAudit(nid, "pending_ollama");
        progress.textContent = `${d.remaining} pending Ollama`;
        toast(`Ollama unavailable: ${d.remaining} audits parked until it is back.`, "error");
      },
    });
    if (out.event === "complete" && out.data) {
      const st = out.data.by_status || {};
      progress.textContent = Object.entries(st).map(([k, v]) => `${v} ${k}`).join(" · ")
        + (out.data.pending ? ` · ${out.data.pending} pending` : "");
    } else if (out.event === "error") {
      toast(`Audit job failed: ${out.data && out.data.message}`, "error");
    }
  }

  // ------------------------------------------------------------------ graph + vector map (PLAN.md §11.3)
  // Cytoscape.js is vendored under /static/vendor (no network). Layouts are computed here and applied as
  // "preset", so the same radius always draws the same picture.
  const graph = {
    tab: "cards", cy: null, view: null, layout: "swimlane", loadedFor: null,
    vcy: null, vmap: null, vLoadedFor: null, cluster: null, dash: 0, dashTimer: null, seq: 0, busy: 0,
  };
  window.__spire = {
    get graph() { return graph.cy; },
    get vectorMap() { return graph.vcy; },
    get graphView() { return graph.view; },
    get vectorView() { return graph.vmap; },
    get graphBusy() { return graph.busy > 0; },       // a graph-view / vector-map request is in flight
  };
  const SHAPE = {
    table: "barrel", column: "barrel", ocol: "barrel", temp: "barrel", view: "diamond", func: "diamond",
    proc: "hexagon", trigger: "hexagon", constraint: "tag", synonym: "round-tag",
    cs_class: "round-rectangle", cs_method: "round-rectangle",
    py_module: "ellipse", py_class: "ellipse", py_function: "ellipse",
  };
  const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function nodeLabel(n) {
    const base = n.label || short(n.id);
    if (LANG_BADGE[n.layer]) return `${LANG_BADGE[n.layer]} ${base.split(".").slice(-2).join(".")}`;
    return base;
  }

  function baseStyle() {
    const c = {};
    for (const k of ["surface", "surface-2", "border", "text", "muted", "accent", "info-bg", "hard", "hard-bg",
      "soft", "soft-bg", "fp", "fp-bg", "pending", "pending-bg", "pk-schema", "pk-data", "pk-call", "pk-app",
      "info", "lang-cs", "lang-py"]) c[k] = cssVar(`--${k}`);
    return [c, [
      { selector: "node", style: {
        shape: "data(shape)", width: "data(px)", height: "data(px)", label: "data(display)",
        "background-color": c["surface-2"], "border-width": 2, "border-color": c.border,
        color: c.text, "font-size": 10, "text-valign": "bottom", "text-margin-y": 4, "text-wrap": "ellipsis",
        "text-max-width": 150, "text-background-color": c.surface, "text-background-opacity": 0.75,
        "text-background-padding": 1, "transition-property": "opacity", "transition-duration": 0 } },
      { selector: 'node[severity="hard"]', style: { "background-color": c["hard-bg"], "border-color": c.hard } },
      { selector: 'node[severity="soft"]', style: { "background-color": c["soft-bg"], "border-color": c.soft } },
      { selector: 'node[severity="false_positive"]', style: { "background-color": c["fp-bg"], "border-color": c.fp } },
      { selector: 'node[severity="pending"]',
        style: { "background-color": c["pending-bg"], "border-color": c.pending, "border-style": "dashed" } },
      { selector: "node.blocker", style: { "background-color": c["hard-bg"], "border-color": c.hard,
        "border-style": "double", "border-width": 6 } },
      { selector: "node.seed", style: { "background-color": c["info-bg"], "border-color": c.accent, "border-width": 5,
        "font-weight": "bold" } },
      { selector: "node.via", style: { "border-style": "dotted", opacity: 0.85 } },
      { selector: "node.lane", style: { shape: "rectangle", width: 1, height: 1, "background-opacity": 0,
        "border-width": 0, label: "data(display)", "font-size": 13, "font-weight": "bold", color: c.muted,
        "text-valign": "center", "text-background-opacity": 0, events: "no" } },
      { selector: "edge", style: { width: 2, "curve-style": "bezier", "line-color": c["pk-schema"],
        "target-arrow-color": c["pk-schema"], "target-arrow-shape": "triangle", "arrow-scale": 0.8, opacity: 0.8,
        label: "", "font-size": 9, color: c.text, "text-rotation": "autorotate", "text-background-color": c.surface,
        "text-background-opacity": 0.9, "text-background-padding": 2 } },
      { selector: "edge.data", style: { "line-style": "dashed", "line-dash-pattern": [6, 4], "line-color": c["pk-data"],
        "target-arrow-color": c["pk-data"] } },
      { selector: "edge.call", style: { "line-style": "dotted", "line-color": c["pk-call"],
        "target-arrow-color": c["pk-call"] } },
      { selector: "edge.app", style: { width: 5, "line-color": c["pk-app"], "target-arrow-color": c["pk-app"],
        "line-outline-width": 1.5, "line-outline-color": c.surface } },
      { selector: "edge.blocker", style: { "line-color": c.hard, "target-arrow-color": c.hard,
        "target-arrow-shape": "tee", width: 3 } },
      { selector: "edge.hover, edge.on-path", style: { label: "data(label)", opacity: 1, "z-index": 10 } },
      { selector: "edge.on-path", style: { width: 4 } },
      { selector: "node.on-path", style: { "border-color": c.accent, "border-width": 5, "z-index": 10 } },
      { selector: ".dimmed", style: { opacity: 0.15 } },
    ]];
  }

  function vectorStyle() {
    const [c, base] = baseStyle();
    const layer = { tsql: c["pk-call"], csharp: c["lang-cs"], python: c["lang-py"] };
    return [...base.filter((r) => r.selector === "node" || r.selector === ".dimmed"),
      ...Object.entries(layer).map(([k, col]) => ({ selector: `node[layer="${k}"]`,
        style: { "background-color": col, "border-color": col } })),
      { selector: "node", style: { "font-size": 9, "background-opacity": 0.85 } },
      { selector: "node.in-radius", style: { "underlay-color": c.accent, "underlay-padding": 7,
        "underlay-opacity": 0.3, "underlay-shape": "ellipse" } },
      { selector: "node.semantic-only", style: { "border-style": "dashed", "border-width": 3, "border-color": c.soft } },
      { selector: "node.seed", style: { "border-color": c.text, "border-width": 3 } },
    ];
  }

  function restyleGraphs() {
    if (graph.cy) graph.cy.style(baseStyle()[1]);
    if (graph.vcy) graph.vcy.style(vectorStyle());
  }

  /** Swimlane: Mutation seed (with the blockers stacked under it) | Hop 1 | Hop 2 | Hop 3+. Within a lane,
   *  nodes go to the mean row of their parents (barycenter), pushed down to avoid overlaps; ties by impact.
   *  A lane with more than MAX_ROWS nodes wraps into sub-columns (row-major, so the barycenter order holds). */
  function swimlanePositions(nodes, edges) {
    const LANE_GAP = 300;
    const SUB = 190;
    const ROW = 66;
    const MAX_ROWS = 10;
    const laneOf = (n) => (n.is_seed || n.is_blocker ? 0 : Math.min(Math.max(n.hop, 1), 3));
    const parents = new Map();
    for (const e of edges) if (!e.is_blocker) (parents.get(e.target) || parents.set(e.target, []).get(e.target)).push(e.source);
    const lanes = [[], [], [], []];
    for (const n of nodes) lanes[laneOf(n)].push(n);
    const pos = {};
    const cols = lanes.map((ln) => Math.max(1, Math.ceil(ln.length / MAX_ROWS)));
    const laneX = [0];
    for (let l = 1; l <= 3; l++) laneX[l] = laneX[l - 1] + (cols[l - 1] - 1) * SUB + LANE_GAP;
    lanes[0].sort((a, b) => (b.is_seed - a.is_seed) || a.id.localeCompare(b.id));
    lanes[0].forEach((n, i) => { pos[n.id] = { x: 0, y: i * ROW }; });
    for (let l = 1; l <= 3; l++) {
      const bary = (n) => {
        const ys = (parents.get(n.id) || []).filter((p) => pos[p]).map((p) => pos[p].y);
        return ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : Infinity;
      };
      const items = lanes[l].map((n) => ({ n, b: bary(n) }))
        .sort((a, b) => (a.b - b.b) || (b.n.impact_score - a.n.impact_score) || a.n.id.localeCompare(b.n.id));
      if (cols[l] > 1) {
        items.forEach(({ n }, i) => {
          const col = i % cols[l];
          pos[n.id] = { x: laneX[l] + col * SUB, y: Math.floor(i / cols[l]) * ROW + col * (ROW / cols[l]) };
        });
        continue;
      }
      let prev = -Infinity;
      for (const { n, b } of items) {
        const y = Math.max(Number.isFinite(b) ? b : prev + ROW, prev + ROW);
        pos[n.id] = { x: laneX[l], y: Number.isFinite(y) ? y : 0 };
        prev = pos[n.id].y;
      }
    }
    const top = Math.min(0, ...Object.values(pos).map((p) => p.y)) - 70;
    const lanesUsed = lanes.map((ln, i) => (ln.length ? i : -1)).filter((i) => i >= 0);
    return { pos, headers: lanesUsed.map((i) => ({ id: `lane:${i}`, label: ["Mutation", "Hop 1", "Hop 2", "Hop 3+"][i],
      x: laneX[i] + ((cols[i] - 1) * SUB) / 2, y: top })) };
  }

  /** Radial: the seed in the centre, blockers on a small inner ring, then rings for Hop 1, Hop 2 and Hop 3+.
   *  A node's angle follows the circular mean of its parents' angles, so edges stay short. */
  function radialPositions(nodes, edges) {
    const pos = {};
    const angle = {};
    const parents = new Map();
    for (const e of edges) if (!e.is_blocker) (parents.get(e.target) || parents.set(e.target, []).get(e.target)).push(e.source);
    const seed = nodes.find((n) => n.is_seed);
    if (seed) pos[seed.id] = { x: 0, y: 0 };
    const blockers = nodes.filter((n) => n.is_blocker);
    blockers.forEach((n, i) => {
      const a = Math.PI / 2 + (2 * Math.PI * i) / Math.max(blockers.length, 1);
      pos[n.id] = { x: 80 * Math.cos(a), y: 80 * Math.sin(a) };
    });
    let radius = 80;
    for (let ring = 1; ring <= 3; ring++) {
      const members = nodes.filter((n) => !n.is_seed && !n.is_blocker && Math.min(Math.max(n.hop, 1), 3) === ring);
      if (!members.length) continue;
      radius = Math.max(radius + 150, (members.length * 70) / (2 * Math.PI));
      const mean = (n) => {
        const as = (parents.get(n.id) || []).filter((p) => angle[p] !== undefined).map((p) => angle[p]);
        if (!as.length) return Infinity;
        const sx = as.reduce((s, a) => s + Math.cos(a), 0);
        const sy = as.reduce((s, a) => s + Math.sin(a), 0);
        return (Math.atan2(sy, sx) + 2 * Math.PI) % (2 * Math.PI);
      };
      const sorted = members.map((n) => ({ n, m: mean(n) }))
        .sort((a, b) => (a.m - b.m) || (b.n.impact_score - a.n.impact_score) || a.n.id.localeCompare(b.n.id));
      sorted.forEach(({ n }, i) => {
        const a = (2 * Math.PI * i) / sorted.length - Math.PI / 2;
        angle[n.id] = (a + 2 * Math.PI) % (2 * Math.PI);
        pos[n.id] = { x: radius * Math.cos(a), y: radius * Math.sin(a) };
      });
    }
    return { pos, headers: [] };
  }

  function graphQuery() {
    const params = radiusParams();
    params.set("max_hops", $("#graph-hops").value);
    const layers = checked("#graph-layers");
    const kinds = checked("#graph-kinds");
    const sevs = checked("#graph-sevs");
    // an empty selection means "nothing": send a value the server accepts but that matches no node
    params.set("layers", layers || "tsql");
    params.set("path_kinds", kinds || "schema");
    params.set("severities", sevs || "blocker");
    params.set("via", $("#graph-via").checked);
    return { params, empty: !layers || !kinds || !sevs };
  }

  async function loadGraph() {
    if (!state.eventId) return;
    if (typeof cytoscape !== "function") {
      $("#graph-summary").textContent = "The graph library (static/vendor/cytoscape.min.js) did not load.";
      return;
    }
    const eventId = state.eventId;
    const seq = ++graph.seq;
    const { params, empty } = graphQuery();
    let view;
    graph.busy++;
    try { view = await api(`/api/events/${enc(eventId)}/graph-view?${params}`); } catch (e) { toast(e.message, "error"); return; }
    finally { graph.busy--; }
    if (seq !== graph.seq || eventId !== state.eventId) return;
    const showBlockers = $('#graph-sevs input[value="blocker"]').checked;
    let nodes = view.nodes.filter((n) => showBlockers || !n.is_blocker);
    if (empty) nodes = nodes.filter((n) => n.is_seed || (n.is_blocker && showBlockers));
    const ids = new Set(nodes.map((n) => n.id));
    const edges = view.edges.filter((e) => ids.has(e.source) && ids.has(e.target));
    graph.view = { ...view, nodes, edges };
    graph.loadedFor = eventId;
    renderGraph();
  }

  function renderGraph() {
    const v = graph.view;
    if (!v) return;
    const container = $("#graph-canvas");
    if (!graph.cy) {
      graph.cy = cytoscape({ container, elements: [], style: baseStyle()[1],
        minZoom: 0.1, maxZoom: 3, boxSelectionEnabled: false });
      graph.cy.on("tap", "node", (e) => onGraphNode(e.target));
      graph.cy.on("tap", (e) => { if (e.target === graph.cy) clearGraphPath(); });
      graph.cy.on("mouseover", "edge", (e) => e.target.addClass("hover"));
      graph.cy.on("mouseout", "edge", (e) => e.target.removeClass("hover"));
    }
    const cy = graph.cy;
    const { pos, headers } = (graph.layout === "radial" ? radialPositions : swimlanePositions)(v.nodes, v.edges);
    const els = [
      ...v.nodes.map((n) => ({ group: "nodes", data: { ...n, display: nodeLabel(n), shape: SHAPE[n.asset_kind] || "ellipse",
        px: 24 + 40 * (n.size || 0) }, classes: [n.is_seed ? "seed" : "", n.is_blocker ? "blocker" : "",
        n.is_via ? "via" : ""].filter(Boolean).join(" "), position: pos[n.id] || { x: 0, y: 0 } })),
      ...headers.map((hd) => ({ group: "nodes", data: { id: hd.id, display: hd.label, lane: true }, classes: "lane",
        position: { x: hd.x, y: hd.y }, selectable: false, grabbable: false })),
      ...v.edges.map((e) => ({ group: "edges", data: { ...e }, classes: [e.path_kind, e.is_blocker ? "blocker" : ""]
        .filter(Boolean).join(" ") })),
    ];
    cy.batch(() => { cy.elements().remove(); cy.add(els); });
    cy.resize();
    cy.layout({ name: "preset", fit: true, padding: 40, animate: false }).run();
    if ($("#graph-relax").checked && graph.layout === "radial") {
      cy.layout({ name: "cose", randomize: false, animate: false, fit: true, padding: 40 }).run();
    }
    const real = v.nodes;
    const count = (f) => real.filter(f).length;
    const bits = [`${real.length} nodes`, `${count((n) => n.is_blocker)} blockers`,
      `${count((n) => n.severity === "hard")} hard`, `${count((n) => n.severity === "soft")} soft`,
      `${count((n) => n.layer === "csharp")} C#`, `${count((n) => n.layer === "python")} Python`];
    $("#graph-summary").textContent = `${bits.join(" · ")} · ${v.edges.length} edges`;
    container.setAttribute("aria-label", `Blast-radius dependency graph: ${bits.join(", ")}`);
    if (state.inspected && cy.$id(state.inspected).nonempty()) highlightGraphPath(state.inspected);
    startDash();
  }

  function startDash() {
    clearInterval(graph.dashTimer);
    if (reducedMotion() || !graph.cy) return;
    graph.dashTimer = setInterval(() => {
      if (graph.tab !== "graph" || !graph.cy) return;
      graph.dash = (graph.dash + 1) % 1000;
      graph.cy.edges(".data").style("line-dash-offset", -graph.dash);
    }, 80);
  }

  function highlightGraphPath(nodeId) {
    const cy = graph.cy;
    if (!cy) return;
    const node = cy.$id(nodeId);
    if (node.empty()) return;
    const bp = node.data("best_path") || [nodeId];
    let path = cy.collection();
    bp.forEach((id, i) => {
      path = path.union(cy.$id(id));
      if (i) path = path.union(cy.edges().filter((e) => e.data("source") === bp[i - 1] && e.data("target") === id));
    });
    cy.batch(() => {
      cy.elements().removeClass("on-path").addClass("dimmed");
      cy.nodes(".lane").removeClass("dimmed");
      path.removeClass("dimmed").addClass("on-path");
    });
  }

  function clearGraphPath() {
    if (graph.cy) graph.cy.elements().removeClass("on-path dimmed");
  }

  function onGraphNode(node) {
    if (node.data("lane")) return;
    const id = node.id();
    highlightGraphPath(id);
    if (node.data("is_seed") || node.data("is_blocker") || node.data("is_via")) {
      showView("explore");
      showNode(id);
    } else {
      openInspector(id);
    }
  }

  async function exportPng() {
    if (!graph.cy || !graph.view) return;
    const blob = graph.cy.png({ full: true, scale: 2, bg: cssVar("--surface") || "#ffffff", output: "blob" });
    const a = h("a", { href: URL.createObjectURL(blob),
      download: `spire-${(state.eventId || "event").replace(/[^\w.-]+/g, "-")}-blast-radius.png` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }

  // ------------------------------------------------------------------ vector map
  async function loadVectorMap() {
    if (!state.eventId) return;
    if (typeof cytoscape !== "function") {
      $("#vector-summary").textContent = "The graph library (static/vendor/cytoscape.min.js) did not load.";
      return;
    }
    const eventId = state.eventId;
    let m;
    graph.busy++;
    try { m = await api(`/api/events/${enc(eventId)}/vector-map`); } catch (e) { toast(e.message, "error"); return; }
    finally { graph.busy--; }
    if (eventId !== state.eventId) return;
    graph.vmap = m;
    graph.vLoadedFor = eventId;
    graph.cluster = null;
    const notice = $("#vector-notice");
    notice.hidden = !m.notice;
    notice.textContent = m.notice || "";
    if (!graph.vcy) {
      graph.vcy = cytoscape({ container: $("#vector-canvas"), elements: [], style: vectorStyle(),
        minZoom: 0.1, maxZoom: 4, boxSelectionEnabled: false, autoungrabify: true });
      graph.vcy.on("tap", "node", (e) => {
        const p = e.target.data();
        if (p.in_radius) openInspector(p.id);
        else { showView("explore"); showNode(p.id); }
      });
      graph.vcy.on("mouseover", "node", (e) => { $("#vector-summary").textContent = pointText(e.target.data()); });
      graph.vcy.on("mouseout", "node", () => { $("#vector-summary").textContent = vectorSummary(); });
    }
    const S = 320;
    const vcy = graph.vcy;
    vcy.batch(() => {
      vcy.elements().remove();
      vcy.add(m.points.map((p) => ({ group: "nodes", data: { ...p, id: p.node_id,
        display: nodeLabel({ id: p.node_id, label: p.label, layer: p.layer }), shape: SHAPE[p.asset_kind] || "ellipse",
        px: p.in_radius ? 22 : 16 },
      classes: [p.in_radius ? "in-radius" : "", p.semantic_only ? "semantic-only" : "", p.role === "seed" ? "seed" : ""]
        .filter(Boolean).join(" "), position: { x: p.x * S, y: -p.y * S } })));
    });
    vcy.resize();
    vcy.layout({ name: "preset", fit: true, padding: 40, animate: false }).run();
    const colors = { tsql: cssVar("--pk-call"), csharp: cssVar("--lang-cs"), python: cssVar("--lang-py") };
    $("#vector-legend").replaceChildren(...m.clusters.map((c) => {
      const layers = m.points.filter((p) => p.cluster === c.id).map((p) => p.layer);
      const top = ["tsql", "csharp", "python"].sort((a, b) => layers.filter((x) => x === b).length
        - layers.filter((x) => x === a).length)[0];
      return h("li", {}, h("button", { type: "button", "data-cluster": c.id, "aria-pressed": "false",
        onclick: (e) => toggleCluster(c.id, e.currentTarget) },
      h("span", { class: "swatch", style: `background:${colors[top]}` }), `${c.label || `cluster ${c.id}`} (${c.size})`));
    }));
    $("#vector-summary").textContent = vectorSummary();
  }

  function vectorSummary() {
    const m = graph.vmap;
    if (!m || !m.points.length) return "";
    const n = (f) => m.points.filter(f).length;
    const ev = m.explained_variance || [0, 0];
    return `${m.points.length} objects · ${n((p) => p.in_radius)} in the blast radius · `
      + `${n((p) => p.semantic_only)} semantic-only · ${m.clusters.length} clusters · `
      + `PC1 ${Math.round(ev[0] * 100)}% / PC2 ${Math.round(ev[1] * 100)}% of the variance`;
  }

  function pointText(p) {
    const c = (graph.vmap.clusters.find((x) => x.id === p.cluster) || {}).label || `cluster ${p.cluster}`;
    const near = p.nearest_in_radius ? ` · ${fmt(p.similarity, 2)} similar to ${short(p.nearest_in_radius)}` : "";
    return `${p.label} · ${LANG_NAME[{ tsql: "sql" }[p.layer] || p.layer]} · ${c}${near}`
      + (p.semantic_only ? " · semantic coupling without a dependency" : "");
  }

  function toggleCluster(id, button) {
    const vcy = graph.vcy;
    const on = graph.cluster !== id;
    graph.cluster = on ? id : null;
    for (const b of $$("#vector-legend button")) b.setAttribute("aria-pressed", String(on && b === button));
    vcy.batch(() => {
      vcy.nodes().removeClass("dimmed");
      if (on) vcy.nodes().filter((n) => n.data("cluster") !== id).addClass("dimmed");
    });
  }

  // ------------------------------------------------------------------ cascade tabs
  function showCascadeTab(name) {
    graph.tab = name;
    for (const b of $$("#cascade-tabs .tab")) {
      const on = b.dataset.tab === name;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    }
    $("#cards-view").hidden = name !== "cards";
    $("#graph-view").hidden = name !== "graph";
    $("#vector-map").hidden = name !== "vector";
    if (name === "graph") {
      if (graph.loadedFor !== state.eventId) loadGraph();
      else if (graph.cy) {
        graph.cy.resize();
        graph.cy.fit(undefined, 40);
        if (state.inspected) highlightGraphPath(state.inspected);
      }
    } else if (name === "vector") {
      if (graph.vLoadedFor !== state.eventId) loadVectorMap();
      else if (graph.vcy) { graph.vcy.resize(); graph.vcy.fit(undefined, 40); }
    }
  }

  function invalidateGraphs() {
    graph.loadedFor = null;
    graph.vLoadedFor = null;
    graph.view = null;
    graph.vmap = null;
    if (graph.cy) graph.cy.elements().remove();
    if (graph.vcy) graph.vcy.elements().remove();
    $("#graph-summary").textContent = "";
    $("#vector-summary").textContent = "";
    $("#vector-legend").replaceChildren();
    $("#vector-notice").hidden = true;
    if (state.eventId && graph.tab === "graph") loadGraph();
    if (state.eventId && graph.tab === "vector") loadVectorMap();
  }

  // ------------------------------------------------------------------ inspector
  function closeInspector() {
    $("#inspector").hidden = true;
    state.inspected = null;
    if (state.auditSource) { state.auditSource.close(); state.auditSource = null; }
    for (const c of $$(".impact-card[aria-current]")) c.removeAttribute("aria-current");
  }

  async function openInspector(nodeId) {
    if (!state.eventId) return;
    if (state.auditSource) { state.auditSource.close(); state.auditSource = null; }
    state.inspected = nodeId;
    for (const c of $$(".impact-card")) {
      if (c.dataset.node === nodeId) c.setAttribute("aria-current", "true");
      else c.removeAttribute("aria-current");
    }
    const card = state.cards.get(nodeId);
    const n = card ? card.node : null;
    const drawer = $("#inspector");
    drawer.hidden = false;
    $("#inspector-title").textContent = short(nodeId);
    $("#inspector-sub").textContent = n
      ? `${n.kind} · hop ${n.hop} · ${n.path_kind} path`
        + (n.upstream_kind ? ` (via ${n.upstream_kind})` : "")
        + ` · impact ${fmt(n.impact)} · ${n.file_path || n.source_file || ""}`
      : "";
    const hb = $("#heuristic-badge");
    hb.dataset.sev = n ? n.severity : "none";
    hb.textContent = n ? `heuristic: ${n.severity}${n.needs_review ? " · needs review" : ""}` : "";
    resetAuditPanel();
    let src;
    try {
      src = await api(`/api/nodes/${enc(nodeId)}/source?event_id=${enc(state.eventId)}`);
    } catch (e) { toast(e.message, "error"); return; }
    if (state.inspected !== nodeId) return;
    $("#stmt-pane").textContent = src.event ? src.event.statement : "";
    state.sourceDoc = src;
    const affected = src.audit && src.audit.verdict ? src.audit.verdict.affected_lines : [];
    renderCode($("#source-pane"), src.lines,
      { highlights: src.highlights, affected, language: src.language || "sql" });
    $("#inspector-close").focus({ preventScroll: true });
    if (src.audit) {
      renderAudit(src.audit);
    } else if (state.health && state.health.ollama !== "offline") {
      runAudit(false);
    } else {
      $("#audit-badge").dataset.sev = "pending_ollama";
      $("#audit-badge").textContent = "Pending Ollama";
      $("#reason").textContent = "Ollama is offline. The static heuristic stands until it is back.";
    }
  }

  function resetAuditPanel() {
    const b = $("#audit-badge");
    b.dataset.sev = "none";
    b.textContent = "Not audited";
    $("#confidence").value = 0;
    $("#confidence-value").textContent = "–";
    $("#reason").textContent = "";
    $("#reason").classList.remove("streaming");
    $("#audit-meta").textContent = "";
    $("#slice-notice").hidden = true;
    $("#fix-box").hidden = true;
    $("#fix").textContent = "";
    $("#app-fix-box").hidden = true;
    $("#app-fix").textContent = "";
    $("#stmt-pane").textContent = "";
    $("#source-pane").replaceChildren();
  }

  function showSlice(ranges, truncated) {
    const el = $("#slice-notice");
    if (!ranges || !ranges.length) { el.hidden = true; return; }
    el.hidden = false;
    el.textContent = `Context sliced to fit the model: kept lines ${ranges.map(([a, b]) => (a === b ? a : `${a}–${b}`))
      .join(", ")}${truncated ? " (truncated: confidence capped at 0.6)" : ""}.`;
  }

  function renderAudit(rec) {
    const v = rec.verdict;
    const b = $("#audit-badge");
    const { status, info } = recordBadge(rec);
    b.dataset.sev = status;
    b.textContent = (SEV_LABEL[status] || status) + (rec.cached ? " · cached" : "");
    $("#confidence").value = v ? v.confidence : 0;
    $("#confidence-value").textContent = v ? `${Math.round(v.confidence * 100)}%` : "–";
    const reason = $("#reason");
    reason.classList.remove("streaming");
    reason.textContent = v ? v.reason
      : rec.error ? `${rec.status}: ${rec.error.kind}${rec.error.message ? ` (${rec.error.message})` : ""}`
        + (rec.error.hint ? ` — ${rec.error.hint}` : "") : "";
    const meta = [rec.source, rec.model && `${rec.model}${rec.model_digest ? ` @ ${rec.model_digest.slice(0, 12)}` : ""}`,
      rec.prompt_version, rec.prompt_eval_count != null && `${rec.prompt_eval_count} prompt tokens`,
      rec.eval_ms != null && `${rec.eval_ms} ms`, ...(rec.flags || [])].filter(Boolean);
    $("#audit-meta").textContent = meta.join(" · ");
    showSlice(rec.sliced_ranges, rec.context_truncated);
    const fix = v && v.suggested_tsql_fix;
    $("#fix-box").hidden = !fix;
    $("#fix").textContent = fix || "";
    const caution = $(".fix-caution");
    if (caution) caution.remove();
    if (fix && (rec.flags || []).includes("fix_unparsed")) {
      $(".fix-head").append(h("span", { class: "fix-caution" }, "⚠ did not parse as T-SQL; review before use"));
    }
    const appFix = v && v.suggested_app_fix;
    const card = state.cards.get(rec.node_id);
    const lang = (state.sourceDoc && state.sourceDoc.node_id === rec.node_id && state.sourceDoc.language)
      || (card && card.node.language) || "";
    const langName = lang && lang !== "sql" ? LANG_NAME[lang] || lang : "application code";
    $("#app-fix-box").hidden = !appFix;
    $("#app-fix").textContent = appFix || "";
    $("#app-fix-box").dataset.lang = lang;
    $("#app-fix-title").textContent = `Suggested fix · ${langName}`;
    const appCaution = $("#app-fix-caution");
    appCaution.hidden = !(appFix && (rec.flags || []).includes("app_fix_unparsed"));
    appCaution.textContent = appCaution.hidden ? "" : `⚠ did not parse as ${langName}; review before use`;
    if (v && state.sourceDoc && state.sourceDoc.node_id === rec.node_id) {
      const aff = new Set(v.affected_lines);
      for (const line of $$("#source-pane .code-line")) {
        line.classList.toggle("hl-affected", aff.has(Number(line.dataset.line)));
      }
    }
    if (rec.event_id === state.eventId) setCardAudit(rec.node_id, status, info);
  }

  function runAudit(refresh) {
    const nodeId = state.inspected;
    const eventId = state.eventId;
    if (!nodeId || !eventId) return;
    if (state.auditSource) state.auditSource.close();
    const reason = $("#reason");
    const b = $("#audit-badge");
    reason.textContent = "";
    $("#fix-box").hidden = true;
    $("#app-fix-box").hidden = true;
    b.dataset.sev = "running";
    b.textContent = "Auditing…";
    const live = () => state.inspected === nodeId && state.eventId === eventId;
    stream(`/api/events/${enc(eventId)}/audit/${enc(nodeId)}?refresh=${refresh}`, {
      _source: (es) => { state.auditSource = es; },
      audit_started: (d) => {
        if (!live()) return;
        reason.classList.add("streaming");
        setCardAudit(nodeId, "running");
        showSlice(d.sliced_ranges, false);
      },
      severity: (d) => {
        if (!live()) return;
        b.dataset.sev = d.severity;
        b.textContent = `${SEV_LABEL[d.severity]}…`;
        setCardAudit(nodeId, "running", null, `${SEV_LABEL[d.severity]}…`);
      },
      reason_delta: (d) => { if (live()) reason.textContent += d.text; },
      verdict: (rec) => {
        if (live()) renderAudit(rec);
        else if (rec.event_id === state.eventId) {
          const { status, info } = recordBadge(rec);
          setCardAudit(rec.node_id, status, info);
        }
      },
      audit_error: (d) => {
        setCardAudit(nodeId, d.status, { error: d.kind });
        if (!live()) return;
        reason.classList.remove("streaming");
        b.dataset.sev = d.status;
        b.textContent = SEV_LABEL[d.status] || d.status;
        reason.textContent = d.kind === "offline" || d.kind === "unavailable"
          ? "Ollama is offline. The audit is parked; the static heuristic stands until it is back."
          : d.kind === "model_missing" ? "The audit model is missing: run python -m scripts.setup_env --pull-models."
            : `Audit ${d.status} (${d.kind}).`;
        refreshHealth();
      },
    }, ["verdict"]).then(() => {
      if (live()) reason.classList.remove("streaming");
    });
  }

  function copyFix(pre = "#fix", button = "#copy-fix") {
    return copyText($(pre).textContent, button, "Suggested fix copied.");
  }

  async function copyText(text, button, message) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = h("textarea", { style: "position:fixed;opacity:0" });
      ta.value = text;
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    const btn = $(button);
    btn.dataset.label = btn.dataset.label || btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = btn.dataset.label; }, 1500);
    toast(message);
  }

  // ------------------------------------------------------------------ wiring
  function wire() {
    for (const b of $$(".nav-tab")) b.addEventListener("click", () => showView(b.dataset.view));
    setupDropzone(1);
    setupDropzone(2);
    $("#search-form").addEventListener("submit", (e) => { e.preventDefault(); runSearch(); });
    for (const cb of $$("#search-types input, #search-languages input, #search-flags input")) cb.addEventListener("change", runSearch);
    $("#radius-params").addEventListener("submit", (e) => e.preventDefault());
    for (const id of ["#param-hops", "#param-decay", "#param-data"]) {
      $(id).addEventListener("change", () => { loadRadius(); invalidateGraphs(); });
    }
    $("#audit-all").addEventListener("click", auditAll);
    $("#ollama-pill").addEventListener("click", () => recheckOllama());
    $("#resume-audits").addEventListener("click", resumeAudits);
    $("#inspector-close").addEventListener("click", closeInspector);
    $("#run-audit").addEventListener("click", () => runAudit(false));
    $("#refresh-audit").addEventListener("click", () => runAudit(true));
    $("#copy-fix").addEventListener("click", () => copyFix("#fix", "#copy-fix"));
    for (const b of $$("#cascade-tabs .tab")) b.addEventListener("click", () => showCascadeTab(b.dataset.tab));
    $("#cascade-tabs").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const tabs = $$("#cascade-tabs .tab");
      const i = tabs.findIndex((t) => t.dataset.tab === graph.tab);
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      showCascadeTab(next.dataset.tab);
      next.focus();
    });
    $("#graph-toolbar").addEventListener("submit", (e) => e.preventDefault());
    for (const b of $$("#graph-toolbar [data-layout]")) {
      b.addEventListener("click", () => {
        graph.layout = b.dataset.layout;
        for (const o of $$("#graph-toolbar [data-layout]")) o.setAttribute("aria-pressed", String(o === b));
        renderGraph();
      });
    }
    $("#graph-relax").addEventListener("change", () => renderGraph());
    for (const cb of $$("#graph-layers input, #graph-kinds input, #graph-sevs input, #graph-via")) {
      cb.addEventListener("change", () => loadGraph());
    }
    $("#graph-hops").addEventListener("input", () => { $("#graph-hops-value").textContent = $("#graph-hops").value; });
    $("#graph-hops").addEventListener("change", () => loadGraph());
    $("#export-png").addEventListener("click", exportPng);
    $("#copy-mermaid").addEventListener("click", () => {
      if (graph.view) copyText(graph.view.mermaid, "#copy-mermaid", "Mermaid flowchart copied.");
    });
    $("#copy-app-fix").addEventListener("click", () => copyFix("#app-fix", "#copy-app-fix"));
    document.addEventListener("keydown", (e) => {
      const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName);
      if (e.key === "Escape" && !$("#inspector").hidden) { closeInspector(); return; }
      if (e.key === "Escape" && graph.tab === "graph") { clearGraphPath(); return; }
      if (e.key === "/" && !typing) {
        e.preventDefault();
        showView("explore");
        $("#search-q").focus();
      }
    });
    window.addEventListener("hashchange", () => showView(location.hash.slice(1)));
  }

  async function init() {
    initTheme();
    wire();
    showView(location.hash.slice(1) || "ingest");
    await refreshHealth();
    loadOllamaDetails();
    if (state.health && state.health.batch1) await loadSummary();
    if (state.health && state.health.batch2) await loadEvents();
    document.body.dataset.ready = "true";
  }

  document.addEventListener("DOMContentLoaded", init);
})();
