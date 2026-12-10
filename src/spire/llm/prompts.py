"""Audit prompts (PLAN.md §4.6, §9.4, §9.8).

The user message carries exactly three pieces of SQL:

1. the Batch 2 statement;
2. the Batch 1 effective DDL of the affected table (when the event targets a table, column or constraint);
3. the candidate's definition, line-numbered and sliced to the token budget (``llm/slicer.py``).

Everything else the static analysis knows goes into a short **Known facts** list (no further SQL): blockers,
the heuristic severity and its evidence, alias-resolved reference lines, the alias / CTE chain, parameter
types, literal conflicts, call paths (callee, its predicted severity, the call line, TRY/CATCH, OUTPUT
bindings) and data paths. A callee's SQL is never included.

**Application candidates** (C# / Python, §10.5) get their own template (``build_app_prompt``): the system
prompt names the language; the user message carries the Batch 2 statement, the table DDL and the sliced
application code, and the Known facts list mappings (property ↔ column, CLR / ORM type vs. the new type),
whole-entity and ``SELECT *`` materialization, the candidate's own embedded SQL with its resolved refs,
parameter bindings against the procedure's new signature, the callee's predicted severity, the upstream
path and the heuristic flags. A callee's SQL is never included.

``PROMPT_VERSION`` is part of every audit cache key; bump it whenever these templates or the schema change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spire.llm.budget import estimate_tokens
from spire.llm.slicer import SliceResult

PROMPT_VERSION = "audit-v2"
MAX_FACT_TOKENS = 400

SYSTEM_PROMPT = """You are a senior SQL Server engineer reviewing the impact of a schema migration on one \
dependent database object (the candidate).

Classify the candidate:
- HARD_BREAK: after the migration the candidate fails at run time or compile time (invalid column or object, \
conversion error, column-count mismatch, broken result-set contract that callers rely on positionally).
- SOFT_IMPACT: the candidate still runs, but behaviour, results, data quality, performance or a contract \
changes (implicit conversion, truncation or overflow risk, stale data, an error that is caught and handled).
- FALSE_POSITIVE: the candidate is not affected by this migration.

Rules:
- Judge only the candidate shown. Use the known facts; they come from static analysis and are reliable.
- A value that still converts implicitly (for example an INT column compared with a VARCHAR parameter or variable) is SOFT_IMPACT; it is HARD_BREAK only when a known fact reports a literal or count conflict.
- When a called procedure fails but the call is inside BEGIN TRY … END TRY, the CATCH block handles the error: the candidate is SOFT_IMPACT, not HARD_BREAK.
- If the candidate never references the changed column, directly or through the paths in the known facts, answer FALSE_POSITIVE. Effects on other objects do not count.
- The static heuristic is a conservative first guess; overrule it when the code shows otherwise.
- affected_lines must use the line numbers printed at the left of the candidate's code.
- reason: at most 3 short sentences naming the concrete construct.
- suggested_tsql_fix: a minimal T-SQL change for the candidate, or null when none is needed.
- suggested_app_fix: null (the candidate is a database object).
- Answer with the JSON object only."""

_APP_LANG = {"csharp": ("C#", "C#/.NET", "csharp"), "python": ("Python", "Python", "python")}

APP_SYSTEM_PROMPT = """You are a senior {stack} engineer reviewing the impact of a SQL Server schema migration on \
one piece of {lang} application code (the candidate) that maps, queries or calls the changed database object.

Classify the candidate:
- HARD_BREAK: after the migration the code fails at run time: an ORM mapping or query names a column or \
object that no longer exists, a value can no longer be materialized into the mapped property's type (EF Core \
throws InvalidCastException), a literal in its SQL no longer converts to the column type, or a stored \
procedure call passes a parameter the procedure no longer declares, omits a new required one, or passes the \
wrong number of positional arguments.
- SOFT_IMPACT: the code still runs, but behaviour, data or a contract changes (values that now arrive with \
another type or as NULL, a result column it reads that changes type, data it reads that is computed differently).
- FALSE_POSITIVE: the candidate is not affected by this migration.

Rules:
- Judge only the candidate shown. Use the known facts; they come from static analysis and are reliable.
- EF Core and Dapper bind result columns to properties by name: a result column that no property maps is \
ignored. SQLAlchemy and DB-API rows pass values through without converting them.
- Dropping a column that the code never names and that no mapped property reads (for example one that only \
arrives through SELECT * into an entity without that property) does not affect the code: answer \
FALSE_POSITIVE, even when the static heuristic flagged it for review.
- If the candidate never touches the changed object, directly or through the paths in the known facts, answer \
FALSE_POSITIVE. Effects on other code do not count.
- The static heuristic is a conservative first guess; overrule it when the code shows otherwise.
- affected_lines must use the line numbers printed at the left of the candidate's code.
- reason: at most 3 short sentences naming the concrete construct.
- suggested_app_fix: a minimal {lang} change to the candidate, or null when none is needed.
- suggested_tsql_fix: null.
- Answer with the JSON object only."""

_APP_KIND = {"cs_class": "C# CLASS", "cs_method": "C# METHOD", "py_module": "PYTHON MODULE",
             "py_class": "PYTHON CLASS", "py_function": "PYTHON FUNCTION"}

_KIND = {"proc": "PROCEDURE", "view": "VIEW", "func": "FUNCTION", "trigger": "TRIGGER", "column": "COMPUTED COLUMN",
         "constraint": "CONSTRAINT"}


def _short(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


def event_table(sg: Any, ev: Any) -> str | None:
    """Table node id whose DDL accompanies the event, or None (object redefinitions, unresolved targets)."""
    if not ev.resolved:
        return None
    kind = ev.target.split(":", 1)[0]
    if kind == "table":
        return ev.target
    if kind == "column":
        return (ev.before or {}).get("table") or "table:" + _short(ev.target).rsplit(".", 1)[0]
    if kind == "constraint" and ev.target in sg:
        t = sg.node(ev.target).get("table")
        return t if t is None or t.startswith("table:") else f"table:{t}"
    return None


def describe_event(ev: Any) -> str:
    b, a = ev.before or {}, ev.after or {}
    s = f"{ev.type} {_short(ev.target)}"
    if ev.type == "TYPE_CHANGE":
        s += (f": {b.get('data_type')} {'NULL' if b.get('nullable') else 'NOT NULL'} → "
              f"{a.get('data_type')} {'NULL' if a.get('nullable') else 'NOT NULL'}")
    elif ev.type in ("RENAME_COLUMN", "RENAME_TABLE") and a.get("name"):
        s += f" → {a['name']}"
    if ev.flags:
        s += f" (flags: {', '.join(ev.flags)})"
    return s


@dataclass
class Facts:
    items: list[str] = field(default_factory=list)

    def add(self, text: str) -> None:
        if text not in self.items:
            self.items.append(text)


def known_facts(sg: Any, model: Any, br: Any, node_id: str, *, chars_per_token: float = 3.0,
                max_tokens: int = MAX_FACT_TOKENS) -> list[str]:
    ev = br.event
    imp = br.node(node_id)
    f = Facts()
    f.add(f"Event: {describe_event(ev)}.")
    if br.blockers:
        mine = any(b.node_id == node_id for b in br.blockers)
        f.add("Blockers (other objects that make the migration statement itself fail until dropped; "
              + ("this candidate is one of them" if mine else "they say nothing about this candidate") + "): "
              + ", ".join(f"{_short(b.node_id)} ({b.reason})" for b in br.blockers[:6]) + ".")
    ev_lines = ", ".join(f"{k} at line{'s' if len(v) > 1 else ''} {', '.join(map(str, sorted(v)))}"
                         if v else k for k, v in sorted(imp.evidence.items()))
    f.add(f"Static heuristic: {imp.severity}" + (f" ({ev_lines})" if ev_lines else "")
          + f"; reached at hop {imp.hop} via a {imp.path_kind} path.")
    if imp.needs_review:
        dyn = getattr(model.programs.get(node_id), "dynamic", None) or []
        tgt_col = ev.target.split(":", 1)[1].rsplit(".", 1)[-1]
        if dyn and all(d.parsed for d in dyn) and not any(tgt_col in d.text.lower() for d in dyn):
            f.add(f"The dynamic SQL text was parsed statically (line{'s' if len(dyn) > 1 else ''} "
                  f"{', '.join(str(d.line) for d in dyn)}) and does not mention {tgt_col}; only the "
                  "placeholder parts are unknown at analysis time.")
        else:
            f.add("The candidate builds dynamic SQL; static analysis cannot see inside the runtime string.")

    tgt = ev.target
    affected = set(br.affected) | {tgt}
    refs = sorted(imp.resolved_refs, key=lambda r: (r["line"] or 0, r["text"]))
    for r in refs[:8]:
        binds = ", ".join(_short(b) for b in r["binds_to"])
        f.add(f"line {r['line']}: {r['text']} → {binds}" + (f" ({r['clause']})" if r.get("clause") else ""))
    chain: list[tuple[str, list[int]]] = []
    for r in refs:
        if tgt in r["binds_to"] and r.get("clause") != "set_target":
            if chain and chain[-1][0] == r["text"]:
                chain[-1][1].append(r["line"])
            elif r["text"] not in [c[0] for c in chain]:
                chain.append((r["text"], [r["line"]]))
    if len(chain) > 1:
        f.add(f"Alias chain for {_short(tgt)}: " + " → ".join(
            f"{t} (line{'s' if len(ls) > 1 else ''} {', '.join(map(str, ls))})" for t, ls in chain) + ".")

    node = sg.node(node_id) if node_id in sg else {}
    definition_lines = {}
    if node.get("definition") and node.get("start_line"):
        definition_lines = {node["start_line"] + i: t for i, t in enumerate(node["definition"].split("\n"))}
    for line in sorted(imp.evidence.get("literal_type_conflict", ())):
        text = definition_lines.get(line, "").strip()
        f.add(f"Literal conflict at line {line}: `{text}` compares or assigns the changed column to a literal "
              f"that does not convert to {(ev.after or {}).get('data_type') or 'the new type'}.")
    if "param_type_conflict" in imp.flags and node.get("params"):
        f.add("Parameters: " + ", ".join(f"{p['name']} {p.get('data_type')}"
                                         + (" OUTPUT" if p.get("direction") == "out" else "")
                                         for p in node["params"]) + ".")

    # call paths: callee → this caller (no callee SQL)
    callees: dict[str, list[str]] = {}
    for p in imp.paths:
        if p.kind != "call":
            continue
        progs = [n for n in p.nodes if n.split(":", 1)[0] in ("proc", "func", "view", "trigger")]
        if len(progs) >= 2 and progs[-1] == node_id:
            callees.setdefault(progs[-2], []).append(" → ".join(_short(n) for n in p.nodes))
    for callee, paths in sorted(callees.items()):
        e = sg.edge(callee, node_id, "exec_by") or {}
        sev = br.nodes[callee].severity if callee in br.nodes else "unknown"
        sites = e.get("sites") or []
        lines = ", ".join(str(s["line"]) for s in sites)
        in_try = any(s.get("in_try") for s in sites)
        outs = {k: v for s in sites for k, v in (s.get("output_bindings") or {}).items()}
        f.add(f"Calls {_short(callee)} (predicted {sev} after the migration) at line {lines}; "
              f"inside TRY/CATCH: {'yes' if in_try else 'no'}"
              + (f"; OUTPUT bindings {', '.join(f'{k} → {v}' for k, v in sorted(outs.items()))}" if outs else "")
              + ".")
        f.add(f"Call path: {sorted(paths, key=len)[0]}.")
    for p in imp.paths:
        if p.kind == "data":
            hops = [_short(n) for n in p.nodes]
            f.add(f"Data path: {' → '.join(hops)} (values written by an upstream program, read here).")
    for flag in sorted(imp.flags - {"literal_type_conflict"}):
        if flag in ("caught_by_try", "data_path"):
            continue
        if flag not in ev_lines:
            f.add(f"Flag: {flag}.")
    if affected - {tgt}:
        surf = sorted(_short(a) for a in affected if a.startswith("ocol:"))[:5]
        if surf:
            f.add("Changed contract surfaces: " + ", ".join(surf) + ".")
    # keep within the fact budget (the event and heuristic lines first)
    return _fit(f.items, chars_per_token, max_tokens)


def _fit(items: list[str], chars_per_token: float, max_tokens: int) -> list[str]:
    out: list[str] = []
    used = 0
    for item in items:
        t = estimate_tokens(item, chars_per_token) + 2
        if used + t > max_tokens:
            break
        out.append(item)
        used += t
    return out


def _lines(d: dict) -> str:
    ls = sorted(d.get("lines") or ())
    return f"line{'s' if len(ls) > 1 else ''} {', '.join(map(str, ls))}" if ls else "line ?"


def _entity_mapping(sg: Any, col: str, entity: str | None, lang: str | None) -> tuple[str, dict] | None:
    if not entity:
        return None
    for _, v, k, d in sg.g.out_edges(col, keys=True, data=True):
        if k == "app_maps_entity" and sg.node(v).get("language") == lang and (
                v.rsplit(".", 1)[-1] == entity or _short(v) == entity):
            return v, d
    return None


def _entity_properties(sg: Any, entity: str | None, lang: str | None) -> list[str] | None:
    """``Property → column`` pairs an entity class maps (None when the class is not in the graph)."""
    for n in sorted(sg.g.nodes):
        d = sg.node(n)
        if d.get("kind") in ("cs_class", "py_class") and d.get("language") == lang and (
                n.rsplit(".", 1)[-1] == entity or _short(n) == entity):
            out = []
            for u, _, k, e in sorted(sg.g.in_edges(n, keys=True, data=True), key=lambda x: x[0]):
                if k == "app_maps_entity" and u.startswith("column:"):
                    col = u.rsplit(".", 1)[-1]
                    prop = e.get("property") or col
                    out.append(prop if prop.lower() == col else f"{prop} → {col}")
            return out
    return None


def _prop(d: dict) -> str:
    typ = d.get("clr_type") or d.get("orm_type") or "?"
    null = "nullable" if d.get("nullable") else "not nullable"
    return f"{d.get('property') or '?'} ({typ}, {null})"


def _column_change(ev: Any, col: str) -> str:
    a = ev.after or {}
    if col != ev.target:
        return ""
    if ev.type == "TYPE_CHANGE":
        return f"; the column becomes {a.get('data_type')} {'NULL' if a.get('nullable') else 'NOT NULL'}"
    if ev.type == "RENAME_COLUMN":
        return f"; the column is renamed to {a.get('column') or a.get('name')}"
    if ev.type == "DROP_COLUMN":
        return "; the column is dropped"
    if ev.type == "NULLABILITY_TIGHTENED":
        return "; the column becomes NOT NULL"
    return ""


def _signature(params: dict | None) -> str:
    out = []
    for name, p in (params or {}).items():
        s = f"{name} {p.get('type') or ''}".strip()
        if p.get("direction") == "out":
            s += " OUTPUT"
        if p.get("default") is not None:
            s += f" = {p['default']}"
        out.append(s)
    return ", ".join(out) or "(no parameters)"


def app_known_facts(sg: Any, model: Any, br: Any, node_id: str, *, chars_per_token: float = 3.0,
                    max_tokens: int = MAX_FACT_TOKENS) -> list[str]:
    """Known facts for an application candidate (§10.5)."""
    ev = br.event
    imp = br.node(node_id)
    node = sg.node(node_id)
    lang = node.get("language")
    targets = set(br.affected) | {ev.target}
    tables = {t for t in (getattr(ev, "table", None),) if t}
    f = Facts()
    f.add(f"Event: {describe_event(ev)}.")
    if br.blockers:
        f.add("Blockers (database objects that make the migration statement itself fail until dropped; they say "
              "nothing about this candidate): " + ", ".join(f"{_short(b.node_id)} ({b.reason})" for b in br.blockers[:6])
              + ".")
    ev_lines = ", ".join(f"{k} at line{'s' if len(v) > 1 else ''} {', '.join(map(str, sorted(v)))}"
                         if v else k for k, v in sorted(imp.evidence.items()))
    up = imp.upstream_kind
    f.add(f"Static heuristic: {imp.severity}" + (f" ({ev_lines})" if ev_lines else "")
          + f"; reached at hop {imp.hop} through application code" + (f" after a {up} path" if up else "") + ".")
    if getattr(imp, "reach_weight", 1.0) <= 0.5:
        f.add("The candidate is linked only by a name-based heuristic (a result-column accessor or a name in a "
              "string that did not parse); static analysis is not certain it touches the target.")
    ins = [(u, k, d) for u, _, k, d in sg.g.in_edges(node_id, keys=True, data=True)
           if k.startswith("app_") and k != "app_contains"]
    # mappings of affected columns
    for u, k, d in sorted(ins, key=lambda e: (e[1], e[0])):
        if k == "app_maps_entity" and u in targets and u.startswith("column:"):
            f.add(f"Mapping ({d.get('mapping') or 'orm'}, {_lines(d)}): property {_prop(d)} ↔ {_short(u)}"
                  + _column_change(ev, u) + ".")
    # entity materialization
    for u, k, d in sorted(ins, key=lambda e: (e[1], e[0])):
        if k != "app_reads" or u not in targets or not u.startswith("column:"):
            continue
        entity = d.get("via_entity")
        if d.get("select_star_entity"):
            m = _entity_mapping(sg, u, entity, lang)
            if m is None:
                props = _entity_properties(sg, entity, lang)
                listed = f"{entity} maps only {', '.join(props)}; " if props else ""
                f.add(f"{_lines(d).capitalize()}: SELECT * is materialized into entity {entity}. {listed}it has no "
                      f"property for {_short(u)}, so no code reads that result column"
                      + _column_change(ev, u) + ".")
            else:
                f.add(f"{_lines(d).capitalize()}: SELECT * is materialized into entity {entity}, which maps "
                      f"{_short(u)} as {_prop(m[1])}" + _column_change(ev, u) + ".")
        elif d.get("whole_entity"):
            m = _entity_mapping(sg, u, entity, lang)
            mapped = f"; {entity} maps {_short(u)} as {_prop(m[1])}" if m else ""
            f.add(f"{_lines(d).capitalize()}: materializes whole {entity} entities" + mapped
                  + _column_change(ev, u) + ".")
    # the candidate's own embedded SQL
    app = getattr(model, "app", None)
    a = app.nodes.get(node_id) if app else None
    for q in (a.queries if a else []):
        refs: set[str] = set()
        for st in q.statements:
            refs |= set(st.reads) | set(st.object_reads) | set(st.writes)
            refs |= {b for r in st.refs for b in r.binds_to}
        hit = sorted(refs & (targets | tables | {x for p in imp.paths for x in p.nodes}))
        if hit:
            sql = " ".join(q.sql.split())
            f.add(f"Embedded SQL ({q.api}, line {q.line}): `{sql[:240]}` → resolves to "
                  + ", ".join(_short(h) for h in hit[:6]) + ".")
    for line in sorted(imp.evidence.get("literal_type_conflict", ())):
        text = ""
        if node.get("definition") and node.get("start_line"):
            ls = node["definition"].split("\n")
            i = line - node["start_line"]
            text = ls[i].strip() if 0 <= i < len(ls) else ""
        f.add(f"Literal conflict at line {line}: `{text}` compares or assigns the changed column to a literal that "
              f"does not convert to {(ev.after or {}).get('data_type') or 'the new type'}.")
    # writes of affected columns
    for u, k, d in sorted(ins, key=lambda e: (e[1], e[0])):
        if k == "app_writes" and u in targets:
            f.add(f"{_lines(d).capitalize()}: writes {_short(u)} ({', '.join(sorted(d.get('op') or ())) or 'write'})"
                  + _column_change(ev, u) + ".")
    # stored procedure calls
    for u, k, d in sorted(ins, key=lambda e: (e[1], e[0])):
        if k != "app_calls_proc":
            continue
        pos = d.get("positional_args")
        bound = sorted(d.get("param_bindings") or ())
        if pos:
            how = f"passes {pos} positional argument{'s' if pos != 1 else ''}"
        elif bound:
            how = "passes parameters by name: " + ", ".join(bound)
        else:
            how = "passes no arguments"
        outs = sorted(d.get("output_params") or ())
        if outs:
            how += "; reads OUTPUT " + ", ".join(outs)
        if u == ev.target and ev.type == "OBJECT_REDEFINED":
            sig = (ev.diff or {}).get("signature", {})
            removed = sig.get("removed") or []
            f.add(f"Calls {_short(u)} ({d.get('api') or 'call'}, {_lines(d)}); {how}.")
            f.add(f"Signature of {_short(u)} before the migration: {_signature((ev.before or {}).get('params'))}; "
                  f"after: {_signature((ev.after or {}).get('params'))}"
                  + (f" (removed: {', '.join(removed)})" if removed else "")
                  + (f" (new required: {', '.join(sig['added_required'])})" if sig.get("added_required") else "")
                  + ".")
        elif u in br.nodes:
            f.add(f"Calls {_short(u)} ({d.get('api') or 'call'}, {_lines(d)}; predicted {br.nodes[u].severity} "
                  f"after the migration); {how}.")
    # result columns read by name
    for u, k, d in sorted(ins, key=lambda e: (e[1], e[0])):
        if k == "app_reads" and u.startswith("ocol:") and u in br.affected:
            o = sg.node(u)
            t = br.affected.get(u)
            f.add(f"{_lines(d).capitalize()}: reads result column {o.get('column')} of {_short(o.get('owner') or u)}"
                  + (f" (accessor `{d.get('column')}`)" if d.get("column") else "")
                  + (f", which now carries {t} values" if t else ", whose values are affected") + ".")
    app_paths = [p for p in imp.paths if p.kind == "app"]
    if app_paths:
        best = min(app_paths, key=lambda p: (p.hop, -p.weight))
        f.add(f"Path: {' → '.join(_short(n) for n in best.nodes)} ({best.upstream or 'schema'} path into "
              "application code).")
    for flag in sorted(imp.flags - {"literal_type_conflict"}):
        if flag not in ev_lines and flag != "data_path":
            f.add(f"Flag: {flag}.")
    return _fit(f.items, chars_per_token, max_tokens)


@dataclass
class AuditPrompt:
    system: str
    user: str
    facts: list[str]
    candidate: SliceResult
    table_id: str | None

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]


def _table_ddl(model: Any, table_id: str | None, fence: str = "sql") -> list[str]:
    if not table_id:
        return []
    try:
        ddl = model.catalog.effective_ddl(_short(table_id))
    except KeyError:
        ddl = None
    if not ddl:
        return []
    return [f"Batch 1 definition of {_short(table_id)} (before the migration):", f"```{fence}", ddl.strip(), "```", ""]


def build_app_prompt(sg: Any, model: Any, br: Any, node_id: str, candidate: SliceResult, *,
                     chars_per_token: float = 3.0) -> AuditPrompt:
    ev = br.event
    node = sg.node(node_id)
    lang, stack, fence = _APP_LANG.get(node.get("language"), ("application", "software", ""))
    facts = app_known_facts(sg, model, br, node_id, chars_per_token=chars_per_token)
    table_id = event_table(sg, ev)
    parts = [f"Migration statement (Batch 2, {ev.source_file} line {ev.start_line}):", "```sql",
             ev.statement.strip(), "```", ""]
    parts += _table_ddl(model, table_id)
    where = f"{node.get('file_path')}, lines {node.get('start_line')}–{node.get('end_line')}"
    if candidate.sliced:
        kept = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in candidate.kept)
        where += f"; sliced to lines {kept}" + (" (truncated)" if candidate.truncated else "")
    parts += [f"Candidate {_APP_KIND.get(node['kind'], node['kind'].upper())} {_short(node_id)} ({where}):",
              f"```{fence}", candidate.text, "```", "",
              "Known facts (static analysis):", *[f"- {x}" for x in facts], "",
              "Does this migration break the candidate application code? Answer with the JSON object only."]
    system = APP_SYSTEM_PROMPT.format(lang=lang, stack=stack)
    return AuditPrompt(system, "\n".join(parts), facts, candidate, table_id)


def build_prompt(sg: Any, model: Any, br: Any, node_id: str, candidate: SliceResult, *,
                 chars_per_token: float = 3.0) -> AuditPrompt:
    ev = br.event
    node = sg.node(node_id)
    if node.get("language") in _APP_LANG:
        return build_app_prompt(sg, model, br, node_id, candidate, chars_per_token=chars_per_token)
    facts = known_facts(sg, model, br, node_id, chars_per_token=chars_per_token)
    table_id = event_table(sg, ev)
    parts = [f"Migration statement (Batch 2, {ev.source_file} line {ev.start_line}):", "```sql",
             ev.statement.strip(), "```", ""]
    parts += _table_ddl(model, table_id)
    kind = _KIND.get(node.get("kind", ""), node.get("kind", "").upper())
    where = f"{node.get('source_file')}, lines {node.get('start_line')}–{node.get('end_line')}"
    if candidate.sliced:
        kept = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in candidate.kept)
        where += f"; sliced to lines {kept}" + (" (truncated)" if candidate.truncated else "")
    parts += [f"Candidate {kind} {node.get('name') or _short(node_id)} ({where}):", "```sql", candidate.text, "```", "",
              "Known facts (static analysis):", *[f"- {x}" for x in facts], "",
              "Does this migration break the candidate? Answer with the JSON object only."]
    return AuditPrompt(SYSTEM_PROMPT, "\n".join(parts), facts, candidate, table_id)


__all__ = ["APP_SYSTEM_PROMPT", "AuditPrompt", "MAX_FACT_TOKENS", "PROMPT_VERSION", "SYSTEM_PROMPT",
           "app_known_facts", "build_app_prompt", "build_prompt", "describe_event", "event_table", "known_facts"]
