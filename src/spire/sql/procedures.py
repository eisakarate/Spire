"""Stored procedure call sites and contracts (PLAN.md §3.4).

- ``bind_call``: an ``EXEC`` / ``EXECUTE`` node → ``CallSite`` with the resolved callee (through synonyms,
  ``dbo`` default, current-db 3-part names), positional / named ``arg_bindings`` (literal / variable / default,
  declared vs actual type), ``output_bindings`` (``@param → @caller_var``), ``return_var`` (``EXEC @rc = …``)
  and TRY/CATCH placement. The graph turns each resolved call into an ``exec_by`` edge callee → caller.
- ``EXEC @procName`` is a **dynamic call**: no callee, ``has_dynamic_sql``.
- ``split_insert_exec``: sqlglot drops the EXEC part of ``INSERT … EXEC``; this recovers the target, its
  column list and the EXEC text from tokens. ``lineage.py`` maps the callee's first result set positionally.
- Result sets: each top-level SELECT of a proc that returns rows is ``rs<n>`` with ``ocol:<proc>.rs<n>.<col>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlglot import exp

from spire.sql.catalog import Catalog
from spire.sql.functions import ArgBinding, literal_type
from spire.sql.identifiers import ObjectName, from_table
from spire.sql.lexer import read_name, skip_parens, try_lex
from spire.sql.rewrite import _blank


@dataclass
class CallSite:
    caller: str                         # program id (or '<inline>')
    callee: str                         # as resolved / written, e.g. 'dbo.usp_writeauditentry' or '@procname'
    callee_id: str | None               # proc:… / func:… when it resolves to a catalog program
    line: int | None
    args: list[ArgBinding] = field(default_factory=list)
    output_bindings: dict[str, str] = field(default_factory=dict)   # callee param -> caller variable
    return_var: str | None = None
    in_try: bool = False
    in_catch: bool = False
    insert_exec_target: str | None = None   # '#batch' / '@t' / 'table:dbo.x'
    dynamic: bool = False
    external: bool = False
    system: bool = False
    via_synonym: str | None = None

    @property
    def in_try_catch(self) -> bool:
        return self.in_try or self.in_catch


def _callee(node: exp.Execute) -> ObjectName | str | None:
    t = node.this
    if isinstance(t, exp.Table):
        if isinstance(t.this, exp.Parameter):
            return "@" + t.this.name.lower()
        return from_table(t)
    return None


def bind_call(node: exp.Execute, catalog: Catalog, variables: dict, *, caller: str, line: int | None,
              in_try: bool = False, in_catch: bool = False, insert_target: str | None = None) -> CallSite:
    name = _callee(node)
    rs = node.args.get("return_status")
    ret = "@" + rs.this.name.lower() if isinstance(rs, exp.Parameter) else None
    if isinstance(name, str) or name is None:
        return CallSite(caller, name or "?", None, line, return_var=ret, in_try=in_try, in_catch=in_catch,
                        insert_exec_target=insert_target, dynamic=True)
    res = catalog.resolve(name)
    site = CallSite(caller, res.name.full if res.kind == "external" else res.name.canonical, None, line,
                    return_var=ret, in_try=in_try, in_catch=in_catch, insert_exec_target=insert_target,
                    via_synonym=res.via_synonym)
    params = []
    if res.kind in ("proc", "func"):
        site.callee_id = res.id
        params = list(res.info.params)
    elif res.kind == "external":
        site.external = True
    elif name.name.startswith(("sp_", "xp_")) or name.schema == "sys":
        site.system = True
    by_name = {p.name: p for p in params}
    for i, e in enumerate(node.expressions):
        output = False
        if isinstance(e, exp.Alias) and e.alias.upper() in ("OUTPUT", "OUT"):
            output, e = True, e.this
        pname = None
        if isinstance(e, exp.EQ) and isinstance(e.this, exp.Parameter):
            pname, e = "@" + e.this.name.lower(), e.expression
            p = by_name.get(pname)
        else:
            p = params[i] if i < len(params) else None
            pname = p.name if p else None
        b = ArgBinding(pname, "expression", output=output, param_type=p.data_type if p else None)
        if isinstance(e, exp.Column) and e.name.upper() == "DEFAULT" and not e.table:
            b.kind = "default"
        elif isinstance(e, exp.Parameter):
            b.kind, b.var = "variable", "@" + e.name.lower()
            v = variables.get(b.var)
            if v is not None:
                b.derives, b.arg_type = set(v.derives), v.data_type
        elif literal_type(e) is not None or isinstance(e, exp.Column):   # bare word = string literal in EXEC
            b.kind, b.value = "literal", e.sql(dialect="tsql")
            b.arg_type = literal_type(e) or "varchar"
        else:
            b.value = e.sql(dialect="tsql")
        if output and b.var and pname:
            site.output_bindings[pname] = b.var
        site.args.append(b)
    return site


@dataclass(frozen=True)
class InsertExec:
    target: ObjectName | str            # '#t' / '@t' or a catalog name
    columns: tuple[str, ...]
    exec_text: str                      # the statement text with everything before EXEC blanked (offsets kept)


def split_insert_exec(text: str) -> InsertExec | None:
    toks, err = try_lex(text)
    if err or not toks or not toks[0].kw("INSERT"):
        return None
    j = 1
    if j < len(toks) and toks[j].kw("INTO"):
        j += 1
    target, j = read_name(toks, j)
    if target is None:
        return None
    cols: tuple[str, ...] = ()
    if j < len(toks) and toks[j].type == "L_PAREN":
        close = skip_parens(toks, j)
        cols = tuple(t.text.lower() for t in toks[j + 1 : close - 1] if t.type in ("VAR", "IDENTIFIER"))
        j = close
    if j >= len(toks) or not (toks[j].type == "EXECUTE" or toks[j].kw("EXEC", "EXECUTE")):
        return None
    return InsertExec(target, cols, _blank(text, 0, toks[j].start))


def exec_string_inner(text: str) -> str | None:
    """``EXEC ( <expr> )`` / ``EXECUTE(<expr>)`` → ``<expr>`` text with offsets kept (prefix blanked)."""
    toks, err = try_lex(text)
    if err or len(toks) < 3 or toks[1].type != "L_PAREN":
        return None
    close = skip_parens(toks, 1) - 1
    if close >= len(toks):
        return None
    inner = _blank(text, 0, toks[1].end + 1)
    return inner[: toks[close].start]
