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
    });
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
      return h("div", { class: cls, "data-line": ln.n, title }, h("span", { class: "ln" }, ln.n),
        (toks[i] || []).map((t) => (t.cls ? h("span", { class: t.cls }, t.text) : t.text)));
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

  async function copyFix(pre = "#fix", button = "#copy-fix") {
    const text = $(pre).textContent;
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
    $(button).textContent = "Copied";
    setTimeout(() => { $(button).textContent = "Copy"; }, 1500);
    toast("Suggested fix copied.");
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
      $(id).addEventListener("change", () => loadRadius());
    }
    $("#audit-all").addEventListener("click", auditAll);
    $("#ollama-pill").addEventListener("click", () => recheckOllama());
    $("#resume-audits").addEventListener("click", resumeAudits);
    $("#inspector-close").addEventListener("click", closeInspector);
    $("#run-audit").addEventListener("click", () => runAudit(false));
    $("#refresh-audit").addEventListener("click", () => runAudit(true));
    $("#copy-fix").addEventListener("click", () => copyFix("#fix", "#copy-fix"));
    $("#copy-app-fix").addEventListener("click", () => copyFix("#app-fix", "#copy-app-fix"));
    document.addEventListener("keydown", (e) => {
      const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName);
      if (e.key === "Escape" && !$("#inspector").hidden) { closeInspector(); return; }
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
