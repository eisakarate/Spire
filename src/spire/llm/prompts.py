"""Audit prompts (PLAN.md §4.6, §9.4, §9.8).

The user message carries exactly three pieces of SQL:

1. the Batch 2 statement;
2. the Batch 1 effective DDL of the affected table (when the event targets a table, column or constraint);
3. the candidate's definition, line-numbered and sliced to the token budget (``llm/slicer.py``).

Everything else the static analysis knows goes into a short **Known facts** list (no further SQL): blockers,
the heuristic severity and its evidence, alias-resolved reference lines, the alias / CTE chain, parameter
types, literal conflicts, call paths (callee, its predicted severity, the call line, TRY/CATCH, OUTPUT
bindings) and data paths. A callee's SQL is never included.

``PROMPT_VERSION`` is part of every audit cache key; bump it whenever these templates or the schema change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spire.llm.budget import estimate_tokens
from spire.llm.slicer import SliceResult

PROMPT_VERSION = "audit-v1"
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
- Answer with the JSON object only."""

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
    out: list[str] = []
    used = 0
    for item in f.items:
        t = estimate_tokens(item, chars_per_token) + 2
        if used + t > max_tokens:
            break
        out.append(item)
        used += t
    return out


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


def build_prompt(sg: Any, model: Any, br: Any, node_id: str, candidate: SliceResult, *,
                 chars_per_token: float = 3.0) -> AuditPrompt:
    ev = br.event
    node = sg.node(node_id)
    facts = known_facts(sg, model, br, node_id, chars_per_token=chars_per_token)
    table_id = event_table(sg, ev)
    parts = [f"Migration statement (Batch 2, {ev.source_file} line {ev.start_line}):", "```sql",
             ev.statement.strip(), "```", ""]
    if table_id:
        try:
            ddl = model.catalog.effective_ddl(_short(table_id))
        except KeyError:
            ddl = None
        if ddl:
            parts += [f"Batch 1 definition of {_short(table_id)} (before the migration):", "```sql", ddl.strip(),
                      "```", ""]
    kind = _KIND.get(node.get("kind", ""), node.get("kind", "").upper())
    where = f"{node.get('source_file')}, lines {node.get('start_line')}–{node.get('end_line')}"
    if candidate.sliced:
        kept = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in candidate.kept)
        where += f"; sliced to lines {kept}" + (" (truncated)" if candidate.truncated else "")
    parts += [f"Candidate {kind} {node.get('name') or _short(node_id)} ({where}):", "```sql", candidate.text, "```", "",
              "Known facts (static analysis):", *[f"- {x}" for x in facts], "",
              "Does this migration break the candidate? Answer with the JSON object only."]
    return AuditPrompt(SYSTEM_PROMPT, "\n".join(parts), facts, candidate, table_id)


__all__ = ["AuditPrompt", "MAX_FACT_TOKENS", "PROMPT_VERSION", "SYSTEM_PROMPT", "build_prompt", "describe_event",
           "event_table", "known_facts"]
