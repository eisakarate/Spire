"""Command line: ``python -m spire analyze <batch1 files/dirs…> --migration <batch2 files…> [--json]``.

Batch 1 takes ``.sql`` files and directories (``*.sql``); C# (``.cs``) and Python (``.py``) application files,
and those found recursively under the given directories (§10.1 excludes apply), are scanned and linked to the
catalog. Loads Batch 1 (catalog → lineage → scan_code → graph → HITS), extracts the Batch 2 mutation events and prints, per
event, the blockers and the blast radius bucketed by hop. ``--json`` prints the §4.7 ``blast-radius``
documents (one per event) instead. Exit code: 0 = no blockers, 1 = at least one blocker, 2 = usage / input
error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from spire.graph.builder import build_graph
from spire.graph.cascade import DECAY, MAX_HOPS, blast_radius
from spire.code.sources import CodeSource, discover
from spire.graph.model import APP_KINDS
from spire.graph.ranking import rank_graph
from spire.sql.batch1_loader import load_batch1
from spire.sql.batch2_extractor import extract_events


def _sql_files(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(p.glob("*.sql"))
        elif p.is_file():
            if p.suffix.lower() not in (".cs", ".py"):   # application code: _app_sources
                out.append(p)
        else:
            raise FileNotFoundError(it)
    return out


def _app_sources(items: list[str]) -> list[CodeSource]:
    """C# / Python sources among the Batch 1 arguments (files, or found under directories)."""
    found = discover([Path(it) for it in items if Path(it).is_dir() or Path(it).suffix.lower() in (".cs", ".py")])
    return found.code


_LANG_BADGE = {"csharp": "C#", "python": "Py"}


def _short(node_id: str) -> str:
    return node_id.split(":", 1)[1]


def _text_report(results, out) -> None:
    for br in results:
        ev = br["event"]
        flags = f" [{', '.join(ev['flags'])}]" if ev["flags"] else ""
        status = "" if ev["resolved"] else " (UNRESOLVED)"
        print(f"\n== {ev['type']} {ev['target']}{status}{flags}", file=out)
        print(f"   {ev['source_file']}:{ev['start_line']}  {ev['statement'][:100]}", file=out)
        if br["blockers"]:
            print("   BLOCKERS (the statement fails):", file=out)
            for b in br["blockers"]:
                print(f"     - {_short(b['node_id'])}: {b['reason']} - {b['remediation_hint']}", file=out)
        for i in br["info"]:
            print(f"   info: {_short(i['node_id'])}: {i['reason']} ({i['note']})", file=out)
        for bucket in ("1", "2", "3+"):
            nodes = br["hops"][bucket]
            if not nodes:
                continue
            print(f"   Hop {bucket}:", file=out)
            for n in nodes:
                badge = n["severity"].upper() + (" +review" if n["needs_review"] else "")
                flags = f"  {', '.join(n['flags'])}" if n["flags"] else ""
                lang = _LANG_BADGE.get(n.get("language") or "", "")
                kind = n["path_kind"] + (f" via {n['upstream_kind']}" if n.get("upstream_kind") else "")
                name = f"{lang} {_short(n['node_id'])}" if lang else _short(n["node_id"])
                print(f"     {badge:13s} {n['impact']:.3f}  {name:42s} ({kind}){flags}", file=out)
        if not any(br["hops"].values()):
            print("   no downstream impact", file=out)


def analyze(args: argparse.Namespace) -> int:
    try:
        b1 = _sql_files(args.batch1)
        b2 = _sql_files(args.migration)
        app = _app_sources(args.batch1)
    except FileNotFoundError as e:
        print(f"spire: no such file or directory: {e}", file=sys.stderr)
        return 2
    if not b1 or not b2:
        print("spire: need at least one Batch 1 and one migration .sql file", file=sys.stderr)
        return 2
    model = load_batch1([*b1, *app])
    sg = build_graph(model)
    rank_graph(sg)
    b2res = extract_events(model, b2)
    results = [blast_radius(sg, model, ev, max_hops=args.max_hops, decay=args.decay,
                            data_paths=args.data_paths).to_dict(sg) for ev in b2res.events]
    if args.json:
        json.dump({"events": results, "warnings": b2res.warnings}, sys.stdout, indent=1, default=str)
        print()
    else:
        counts = sg.node_counts()
        apps = sum(counts[k] for k in APP_KINDS)
        app_note = f", {apps} app objects ({len(model.app.files)} files)" if model.app else ""
        print(f"Batch 1: {counts.get('table', 0)} tables, {sum(counts[k] for k in ('view', 'proc', 'func', 'trigger'))} "
              f"programs{app_note}, {sg.g.number_of_edges()} edges; migration: {len(b2res.events)} event(s)")
        _text_report(results, sys.stdout)
        for w in (model.app.warnings if model.app else []) + b2res.warnings:
            print(f"warning: {w}", file=sys.stderr)
    return 1 if any(r["blockers"] for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spire", description="T-SQL change-impact cascade analyzer")
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="blast radius of a migration over a Batch 1 schema")
    a.add_argument("batch1", nargs="+", help="Batch 1 .sql / .cs / .py files or directories")
    a.add_argument("--migration", "-m", nargs="+", required=True, help="Batch 2 .sql files or directories")
    a.add_argument("--json", action="store_true", help="print blast-radius JSON")
    a.add_argument("--max-hops", type=int, default=MAX_HOPS)
    a.add_argument("--decay", type=float, default=DECAY)
    a.add_argument("--data-paths", action="store_true", help="also follow stale-data paths of hard writers")
    args = ap.parse_args(argv)
    if args.command == "analyze":
        return analyze(args)
    return 2   # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
