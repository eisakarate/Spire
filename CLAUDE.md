# CLAUDE.md

This file guides Claude Code (claude.ai/code) when it works in this repository.

## Project

Spire is a **T-SQL change-impact cascade analyzer**. It takes a baseline schema (Batch 1: `.sql` files, plus
optional C# `.cs` / Python `.py` application code) and a migration (Batch 2: `.sql` only). It builds a dependency
graph from sqlglot ASTs (application code: tree-sitter-c-sharp and stdlib `ast`). For each migration event it
reports:

- **blockers**: objects that make the migration statement itself fail
- a **blast radius**: impacted objects by hop, labelled with how the impact arrives:
  - `schema` (column reads, directly or through views, functions, CTEs and aliases)
  - `data` (values flowing through temp/staging tables)
  - `call` (a callee proc breaks)
  - `app` (C#/Python code maps, queries or calls an affected SQL object; PLAN.md §10)

A local LLM (Ollama `qwen3:8b`) audits each candidate. Qdrant provides hybrid search. A FastAPI backend serves a
vanilla JS UI.

- **[PLAN.md](PLAN.md)** is the design spec: parsing rules §3, contracts and graph schema §4, cascade and blocker
  rules §5, fixtures and expected outcomes §8, Ollama configuration §9, application code §10. Read the relevant section before changing
  behaviour.
- `archive/prototype/` is the original Co-HITS document search prototype. It is frozen and nothing imports it,
  except one regression test that loads `co_hits.py` by path.

## Commands

Windows with Git Bash or PowerShell; the virtualenv is `.venv`. Run tools through the venv's Python:

```sh
.venv/Scripts/python -m pytest -q -p no:cacheprovider          # default suite (~810 tests, no services)
.venv/Scripts/python -m pytest -q tests/test_cascade_engine.py -k "b2_06"   # a subset
.venv/Scripts/python -m pytest -m integration    # needs Qdrant on :6333
.venv/Scripts/python -m pytest -m live           # needs Ollama + qwen3:8b + nomic-embed-text
.venv/Scripts/python -m pytest -m e2e            # Playwright; needs the e2e extra + chromium headless shell
.venv/Scripts/python -m pytest -m mermaid        # renders graph-view Mermaid with mmdc (skips without it)
.venv/Scripts/python -m spire analyze tests/fixtures/batch1 -m tests/fixtures/batch2/06_status_to_int.sql
.venv/Scripts/python -m spire analyze tests/fixtures/batch1 tests/fixtures/app -m tests/fixtures/batch2/06_status_to_int.sql
.venv/Scripts/python -m scripts.setup_env [--pull-models] [--warmup] [--json]   # preflight, exit 0/1/2
SPIRE_FAKE_SERVICES=1 .venv/Scripts/python -m uvicorn spire.api.app:app       # UI over fakes
```

- `pyproject.toml` `addopts` deselects the `integration`, `live`, `e2e`, `sqlserver` and `mermaid` markers. Tests whose
  service is unreachable skip themselves.
- Set `PYTHONIOENCODING=utf-8` when printing output that contains `→`, `◆` and similar characters; the Windows
  console otherwise garbles or rejects them.
- To run anything against the real Qdrant without touching `spire_objects`, set
  `QDRANT_COLLECTION=<throwaway>` and delete that collection afterwards.

## Architecture (`src/spire/`)

The pipeline, in the order the API's Batch 1 job runs it:

1. **`sql/`: parsing and lineage.**
   - `batching.split_go_batches` splits files on `GO` and keeps file-absolute line numbers.
   - `catalog` (pass 1) is the **only place nodes come from**.
   - `rewrite` + `symbols` normalize synonyms, TVF calls, locals and `inserted`/`deleted`, then resolve every
     alias to a canonical catalog id.
   - `lineage`, `functions`, `procedures`, `local_relations` and `dynamic_sql` produce reads, writes and
     derivations.
   - `batch1_loader.load_batch1` orchestrates all of this. `batch2_extractor` turns the migration into
     `MutationEvent`s against a rolling catalog.
   - **`code/`** (stage `scan_code`, after lineage): `sources` (discovery, excludes, module ids),
     `csharp_scanner` (tree-sitter, pinned; `TestTreeSitterContract`), `python_scanner` (`ast`),
     `embedded_sql` (placeholders → `@__pN`, line mapping, then `Analyzer.analyze_sql`), `linker` (catalog
     lookups) and `app_loader` → `Batch1Model.app`. Scanners never create SQL nodes.
2. **`graph/`: the graph and the cascade.**
   - `builder` produces a `SpireGraph` (a `networkx.MultiDiGraph`). The edge key is the edge kind, and **edges
     point provider → consumer**.
   - `ranking` computes HITS on the dependency view, and holds the Co-HITS port.
   - `blockers` runs before the BFS in `cascade`, which yields a `BlastRadius` (hops, paths, severity,
     flags, resolved refs).
   - App kinds (`cs_class`, `cs_method`, `py_module`, `py_class`, `py_function`) sit in the program partition;
     `app_*` edges point SQL → app, and `app_contains` is structural only. `_AppPass` runs after the SQL BFS:
     app nodes are leaves with `path_kind="app"` and an `upstream_kind`.
   - Triggers carry `timing` (`AFTER` | `INSTEAD_OF` | `BEFORE`), `events` and `update_columns` (the
     `IF UPDATE(…)` guard, tracked by `segments`) on the node and on `fires`. A trigger's EXEC also gets a
     forward `trigger_exec` (trigger → proc), the only caller → callee edge; it is for the trigger-chain rules
     (PLAN.md §5.3) and HITS ignores it. Trigger fixtures live in `tests/fixtures/triggers/`.
   - Trigger chains (`cascade._Cascade.trigger_steps`, §5.3) fire on the write op and the `UPDATE` guard, and add
     `trigger_data` / `trigger_not_fired` / `invoked_by_trigger` / `intercepted` data hops. A chain starts at a
     trigger: a hard non-trigger writer's triggers need `data_paths`. A step graph gives `BlastRadius.cycles`;
     trigger nodes carry a `trigger` block (`rolls_back` writers). Expectations: `expected/trg_b2_*.json`.
3. **`vector/`**: `QdrantStore` (hybrid exact / lexical / semantic search; `vectors()` / `neighbors()` for the
   map), the Ollama embedder, and in-memory fakes. `projection` holds the numpy-only PCA (fixed sign
   convention), seeded k-means++ and `build_vector_map` (PLAN.md §11.2).
4. **`llm/`**: everything that talks to Ollama.
   - `ollama_client` is an async httpx client. `payloads` is **the only place request bodies are built**.
   - `preflight` holds the health, model and dimension checks.
   - `slicer` + `budget` fit the candidate definition into the context window. `prompts` builds the prompt
     (`PROMPT_VERSION`) and its Known facts.
   - `stream_extract` emits `severity` early, then `reason_delta`.
   - `auditor` handles retries, failure statuses and the cache. `queue` holds the priority queue and
     pending/resume.
   - `fake.FakeOllama` is a mock transport with canned verdicts and an `online` switch.
5. **`api/`**: the FastAPI layer.
   - `create_app(...)`; `app` is built lazily for uvicorn.
   - `state.AppState` holds the services, the workspace and the audit records. `jobs` holds the replayable SSE
     jobs.
   - `routes_*` hold the routes.
   - `graph_view` turns a `BlastRadius` into the `/graph-view` payload and its Mermaid text (§11.1). Filters hide
     nodes and the path is **collapsed** over hidden ones, so filtered views stay connected and the Mermaid text
     always matches the nodes / edges. `/blast-radius` is untouched by it.
   - The lifespan runs the preflight and the health poller in the background, so startup never waits on Ollama.
6. **`static/`**: `index.html`, `styles.css`, `app.js`. These are plain files: no build step, no external URLs,
   and DOM built with `h()`, never `innerHTML` (a test enforces this). Syntax highlighting is the built-in
   `tokenizeLines` (SQL / C# / Python), not a library. Every id `app.js` uses must exist in `index.html`, and
   new landmarks go in `LANDMARKS` in `test_api_ui.py`.
   - **`static/vendor/`** holds the only third-party browser code: Cytoscape.js 3.35.1 (MIT).
     - `MANIFEST.json` lists every file with its sha256 and license file.
     - `.gitattributes` stores the folder `-text`, so hashes survive `core.autocrlf`.
     - A test rejects unlisted files, hash drift, copyleft licenses and network calls.
     - To update: `npm pack cytoscape@<v> --ignore-scripts` into a scratch dir, copy `dist/cytoscape.min.js`,
       then re-hash.
     - No GPL code: `cytoscape-svg` was rejected for that reason, so there is no SVG export.
   - The graph and vector-map tabs compute their layouts in `app.js` (swimlane barycenter, radial circular mean)
     and apply them as `preset`. `window.__spire` exposes `graph` / `vectorMap` (Cytoscape instances),
     `graphView` / `vectorView` (payloads) and `graphBusy` for tests.

`config.py` holds the Pydantic settings. Precedence is kwargs > env > `.env` > `config/ollama.yaml` > defaults,
and `describe()` reports where each value came from.

## Invariants and conventions

- **Node ids are canonical**: lowercased, unquoted, schema defaulting to `dbo`, with kind prefixes such as
  `table:`, `column:`, `proc:`, `ocol:dbo.p.rs1.col` and `temp:##x`. Resolution never creates nodes: anything
  outside the pass-1 catalog goes to `unresolved_refs`. `test_no_phantom_nodes` guards this.
- **Call impact flows callee → caller only.** `exec_by` edges point from callee to caller. The one planned
  exception is `trigger_exec` (trigger → proc), followed as a data path only (PLAN.md §5.3).
- **Application code never changes SQL results.** SQL-node hops, severities, blockers and paths are identical
  with and without app files (asserted in `test_app_code_scanner.py` and `TestAppApi`). App ids keep source case
  (`cs_method:SpireSales.Data.OrderRepository.CountShipped`, `py_function:order_service.mark_shipped`).
- **sqlglot is pinned** (`sqlglot==30.37.0`), and `TestSqlglotContract` locks the AST shapes the parser relies
  on. Upgrading it means re-running that group and fixing what moved.
- **Expected results are hand-authored.** `tests/fixtures/expected/b2_*.json` and `batch1_catalog.json` come from
  the PLAN.md §8 tables (`app_b2_*.json` from §10.6). Do not regenerate them to make a test pass. Only `hits_scores.json` is generated, with
  `pytest --update-golden`; review its diff.
- **Ollama request bodies come only from `llm/payloads.py`.** `think`, `keep_alive` and `format` are top-level
  `/api/chat` fields, not `options`. Changing a prompt or the verdict schema means bumping `PROMPT_VERSION`,
  which is part of the audit cache key.
- **API tests use fakes.** `tests/conftest.py` provides `make_api(online=..., preflight=...)` and `loaded_api`
  fixtures. They turn the poller off; trigger `POST /api/health/ollama/recheck` instead.
- **Line endings.** On Windows, `Path.write_text` writes CRLF. When scripting edits, prefer
  `write_bytes(s.encode())` or the Edit tool. Git normalizes line endings (`core.autocrlf=true`).
- `*.json` and `*.png` are gitignored, except `tests/fixtures/**/*.json`.

## Project notes

- [PLAN.md](PLAN.md) §7 has the milestone tracker (M0–M18 done; M19, trigger surfacing, open).
- Decisions, measurements and gotchas per milestone go in
  [claud_processing_notes.md](claud_processing_notes.md), newest first. PLAN.md only gets the tick.
