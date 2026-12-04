"""Environment preflight / bootstrap (PLAN.md §9.6).

    python -m scripts.setup_env                       # read-only checks
    python -m scripts.setup_env --pull-models         # pull missing models via /api/pull
    python -m scripts.setup_env --warmup              # load models, check dims, measure tokens/s
    python -m scripts.setup_env --recreate-collection --yes   # DESTRUCTIVE: drop + re-create the Qdrant collection

Exit codes: 0 ready, 1 warnings only, 2 blocking failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from spire.config import DEFAULT_DOTENV, DEFAULT_YAML, REPO_ROOT, load_settings
from spire.llm.ollama_client import OllamaClient, OllamaError
from spire.llm.preflight import (
    PreflightReport,
    QdrantProbe,
    append_ledger,
    detect_container_runtime,
    pull_missing,
    run_preflight,
    warmup,
)

LEDGER = REPO_ROOT / "data" / "perf_ledger.jsonl"
ICON = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m scripts.setup_env", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pull-models", action="store_true", help="pull missing models via /api/pull")
    p.add_argument("--warmup", action="store_true", help="1-token warmup, embedding dim check, timed probe")
    p.add_argument("--recreate-collection", action="store_true", help="drop and re-create the Qdrant collection")
    p.add_argument("--yes", action="store_true", help="confirm a destructive action")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--config", type=Path, default=DEFAULT_YAML, help="YAML config path")
    p.add_argument("--env-file", type=Path, default=DEFAULT_DOTENV, help=".env path")
    p.add_argument("--no-qdrant", action="store_true", help="skip the Qdrant checks")
    return p.parse_args(argv)


def _qdrant_probe(url: str) -> QdrantProbe:
    from qdrant_client import QdrantClient

    return QdrantProbe(QdrantClient(url=url, timeout=5))


async def main_async(argv: list[str] | None = None, *, client: OllamaClient | None = None,
                     qdrant: QdrantProbe | None = None, out=print) -> int:
    args = _parse(argv)
    if args.recreate_collection and not args.yes:
        out("refusing --recreate-collection without --yes (it deletes every indexed vector)")
        return 2

    settings = load_settings(yaml_path=args.config, dotenv_path=args.env_file)
    if not args.json:
        out("== effective configuration (value  <- source)")
        for path, value, source in settings.describe():
            out(f"  {path:<40} {value!s:<28} <- {source}")

    if qdrant is None and not args.no_qdrant:
        qdrant = _qdrant_probe(str(settings.qdrant.url))
    own_client = client is None
    client = client or OllamaClient(settings.ollama)
    try:
        rep = await run_preflight(settings, client, qdrant=qdrant, runtime_probe=detect_container_runtime)

        if args.pull_models and rep.reachable and rep.missing_models:
            try:
                await pull_missing(settings, client, rep, log=(lambda m: None) if args.json else out)
            except OllamaError as e:
                rep.add("pull", "fail", f"pull failed: {e}")
            else:  # re-check after pulling
                rep = await run_preflight(settings, client, qdrant=qdrant, runtime_probe=detect_container_runtime)

        if args.recreate_collection and qdrant is not None:
            qdrant.recreate(settings.qdrant.collection, settings.ollama.models.embed_dim)
            rep.checks = [c for c in rep.checks if c.name != "qdrant"]
            rep.indexing_enabled = True
            rep.add("qdrant", "ok", f"re-created {settings.qdrant.collection!r} with "
                    f"{settings.ollama.models.embed_dim}-dim vectors")

        if args.warmup and rep.reachable and rep.resolved_audit_model and not rep.missing_models:
            try:
                metrics = await warmup(settings, client, rep)
                append_ledger(LEDGER, {"kind": "warmup", "ollama": rep.ollama_version, **metrics})
            except OllamaError as e:
                rep.add("warmup", "fail", f"warmup failed: {e}")
        elif args.warmup:
            rep.add("warmup", "warn", "warmup skipped: Ollama offline or models missing")
    finally:
        if own_client:
            await client.aclose()

    _print_report(rep, args.json, out)
    return rep.exit_code


def _print_report(rep: PreflightReport, as_json: bool, out) -> None:
    if as_json:
        out(json.dumps(rep.to_dict(), indent=2, default=str))
        return
    out("\n== preflight")
    for c in rep.checks:
        out(f"  [{ICON[c.status]}] {c.name:<18} {c.message}")
    if rep.warmup:
        w = rep.warmup
        out("\n== warmup metrics")
        for k in ("model", "digest", "load_s", "embed_dims", "prompt_tokens", "prompt_tps", "eval_tokens", "eval_tps",
                  "chars_per_token", "projected_worst_ttft_s", "structured_output_valid", "gpu_offload"):
            out(f"  {k:<24} {w.get(k)}")
    out(f"\nstatus: {rep.status}   exit code: {rep.exit_code}")


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(main_async(argv))


if __name__ == "__main__":
    sys.exit(main())
