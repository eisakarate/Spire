# Spire: T-SQL change-impact cascade analyzer

Spire tells you what a SQL Server migration will break before you run it. You give it two things:

1. **Batch 1**, the baseline schema: the `.sql` files that create the tables, views, functions, procedures,
   triggers and synonyms of the current database. Optionally, it can also include the **C# (`.cs`) and Python
   (`.py`) application code** that talks to that database.
2. **Batch 2**, the migration script: `ALTER TABLE … DROP / ALTER COLUMN`, `sp_rename`, `ALTER PROCEDURE`, and
   so on.

For every change in the migration, Spire reports:

- **Blockers.** These are objects that make the migration statement itself fail at deploy time: a
  `SCHEMABINDING` view or function, a DEFAULT or CHECK constraint, a computed column, an index or key on the
  column.
- **The blast radius.** These are objects the statement does not stop, but that fail or change behaviour once it
  has run. They are grouped by hop (Hop 1, Hop 2, Hop 3+), ranked by impact, and labelled with how the impact
  reaches them:
  - **schema**: the object reads the column, directly or through views, functions, CTEs, aliases or synonyms
  - **data**: values flow through temp or staging tables into persisted columns that the object reads
  - **call**: a procedure it calls breaks
  - **app**: C# or Python code that maps, queries or calls the changed object breaks. This covers EF Core
    entities and LINQ, Dapper, ADO.NET, SQLAlchemy, Django and SQLModel models, DB-API cursors and SQL embedded
    in strings.
- **A second opinion from a local LLM** (`qwen3:8b` via Ollama). For each object in the blast radius the model
  answers `HARD_BREAK`, `SOFT_IMPACT` or `FALSE_POSITIVE`, with the affected lines and a suggested fix. No SQL
  leaves your machine.

Everything runs locally: a FastAPI backend with a browser UI, Qdrant for search, and Ollama for embeddings and
audits. Without Ollama or Qdrant, Spire still parses, ranks and computes blast radii; only the LLM audits and
semantic search are deferred until they return.

## How it works

1. **Parse.** Spire parses the T-SQL with [sqlglot](https://github.com/tobymao/sqlglot) and builds a catalog of
   tables, columns, constraints, indexes, synonyms and object signatures. A scope-aware symbol table then
   resolves every column reference to a real catalog column. This covers:
   - table aliases, CTE chains and derived tables
   - `APPLY`, `UPDATE alias … FROM` and `MERGE`
   - `#temp` tables, table variables and output parameters
   - `INSERT … EXEC`
   - dynamic SQL, as far as it can be resolved

   Application code is scanned next. C# is parsed with tree-sitter and Python with the standard `ast` module.
   Spire links what the code touches to the same catalog:
   - ORM mappings (`[Table]`/`[Column]`, the fluent API, conventions, `__tablename__`, `db_column`)
   - stored-procedure calls with their parameter bindings
   - SQL embedded in string literals, which goes through the same T-SQL resolver
2. **Graph.** The result is a bipartite dependency graph between *entities* (tables, columns, result-set columns)
   and *programs* (views, procedures, functions, triggers), plus typed call edges between procedures. **HITS**
   scores how central each object is:
   - *authority*: how much is built on it
   - *hub*: how much it depends on
3. **Cascade.** For each migration event, a breadth-first walk from the changed object follows schema, data and
   call edges, then the application code that depends on each affected SQL object. Adding application code
   never changes the SQL results. Each hop decays the impact score. Before the walk, a blocker pass checks the rules SQL Server
   enforces at deploy time.
4. **Audit.** Spire sends each candidate to Ollama with a small prompt:
   - the migration statement
   - the affected table's DDL
   - the candidate's definition, sliced to fit the context window
   - a list of facts from the static analysis

   Ollama's `format` constrains the answer to a JSON schema, and Pydantic validates it again. Audits are
   cached by model digest, prompt version and inputs.

Spire grew out of a research prototype: a Co-HITS document search engine over a bipartite document–keyword
graph. That code is frozen in [archive/prototype/](archive/prototype/). Its Co-HITS implementation lives on,
rewritten on sparse matrices, in `spire.graph.ranking`.

## Requirements

- **Python 3.12+**, tested on 3.14.
- **Qdrant** (optional but recommended), for example in Docker:

  ```sh
  docker run -d --name qdrant-local --restart unless-stopped -p 6333:6333 -p 6334:6334 \
    -v qdrant_data:/qdrant/storage qdrant/qdrant
  ```

  Without it, the app falls back to an in-memory index for the session.
- **Ollama** (optional but recommended), installed natively. Container setups on Windows and macOS add VM
  overhead. Get it from [ollama.com/download](https://ollama.com/download); on Windows PowerShell you can run
  `irm https://ollama.com/install.ps1 | iex`. Spire uses two models:
  - `qwen3:8b` (about 5 GB) audits.
  - `nomic-embed-text` (about 0.3 GB) produces the 768-dimension search vectors.

  The setup script below can pull both.

**Hardware.** Development used a Ryzen 7 5700X with 32 GB RAM and both models fully offloaded to the GPU. On that
machine, one audit takes about 25–35 s: prompt evaluation runs at about 70 tokens/s and generation at about
27 tokens/s. CPU-only inference also works, but it is slower; see `OLLAMA_NUM_THREAD` in `.env.example`.

## Getting started

```sh
git clone <this repo> spire && cd spire
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest -q                      # 637 tests, no services needed
python -m scripts.setup_env --pull-models --warmup   # check Ollama/Qdrant, pull models, measure speed
```

`setup_env` exits with `0` when everything is ready, `1` when there are only warnings, and `2` when something
blocks. It prints each check, along with the effective configuration and where each value came from.

### Try it from the command line

The test fixtures contain a small sales database and a set of migrations:

```sh
python -m spire analyze tests/fixtures/batch1 -m tests/fixtures/batch2/06_status_to_int.sql
```

```text
== TYPE_CHANGE column:dbo.orders.status [data_conversion_risk, family_change, implicit_nullability_change]
   06_status_to_int.sql:1  ALTER TABLE dbo.Orders ALTER COLUMN Status INT;
   BLOCKERS (the statement fails):
     - dbo.df_orders_status: DEFAULT_CONSTRAINT - drop the default constraint first and recreate it afterwards if still wanted
     - dbo.orders.ix_orders_customerid_orderdate: INDEX - drop the index first, then recreate it (INCLUDE columns count too)
   Hop 1:
     HARD          1.000  dbo.usp_processorderbatch                  (schema)  implicit_conversion, literal_type_conflict, param_type_conflict
     HARD          0.890  dbo.usp_refreshstatusranking               (schema)  implicit_conversion, literal_type_conflict
     ...
   Hop 2:
     SOFT          0.492  dbo.usp_runnightlybatch                    (call)  caught_by_try
     SOFT          0.433  dbo.usp_getcustomerstatusreport            (data)  data_path
```

Options:

- `--json` prints the full blast radius as JSON.
- `--max-hops` and `--decay` tune the walk.
- `--data-paths` also follows whole-table stale-data paths.

The CLI does not call the LLM.

Add application code by passing its files or folders with Batch 1. Folders are searched recursively, and
`bin/`, `obj/`, virtualenvs and EF/Django `Migrations/` folders are skipped:

```sh
python -m spire analyze tests/fixtures/batch1 tests/fixtures/app -m tests/fixtures/batch2/06_status_to_int.sql
```

```text
   Hop 1:
     ...
     HARD          0.880  C# SpireSales.Data.Order                   (app via schema)  clr_type_mismatch, nullable_mismatch
     SOFT          0.842  Py order_service.Order                     (app via schema)  orm_type_mismatch
     HARD          0.529  C# SpireSales.Data.OrderRepository.CountShipped (app via schema)  literal_type_conflict
   Hop 2:
     SOFT +review  0.153  Py order_service.orders_by_status          (app via schema)  result_set_type_change
```

### Run the web app

```sh
uvicorn spire.api.app:app --reload        # real Ollama + Qdrant
SPIRE_FAKE_SERVICES=1 uvicorn spire.api.app:app   # demo mode: in-memory index, hash embeddings, canned LLM
```

(On Windows PowerShell, set the variable first: `$env:SPIRE_FAKE_SERVICES=1; uvicorn spire.api.app:app`.)

Open <http://localhost:8000>. The UI has three views:

- **Ingest.** Drop the Batch 1 files (try `tests/fixtures/batch1/*.sql`), then the migration (try
  `tests/fixtures/batch2/00_full_migration.sql`). Each stage shows its progress, followed by counts and the most
  central objects.
  - Batch 1 also takes `.cs` and `.py` files.
  - **Choose a folder…** uploads a whole source tree, keeping relative paths, so Python packages and file names
    survive.
  - Files that match the exclude globs, or that are too large, are listed as skipped.
- **Explore.** Search in hybrid, exact, lexical or semantic mode, and filter by object type (including C#
  classes and methods and Python modules, classes and functions), language (SQL / C# / Python) and flags
  (dynamic SQL, `SELECT *`, schemabound, `INSERT…EXEC` and others). Selecting an object shows its details, call
  tree, related objects and definition. For application code, the details include its language, frameworks,
  parent class or module, and file.
- **Cascade.** Pick a migration event to see its blockers and the Hop 1 / 2 / 3+ cards. Click a card to open
  the inspector:
  - the migration statement next to the object's definition, syntax-highlighted for T-SQL, C# or Python
  - lines that reference the changed column, highlighted, with the alias each one resolves through
  - the audit streaming in, with a confidence meter and a copyable fix (a T-SQL fix, an application-code fix,
    or both)

  Application cards carry a `C#` or `Py` badge and the ‹› path icon.

  The Cascade view has three tabs:
  - **Cards** are the Hop 1 / 2 / 3+ columns.
  - **Graph** draws the blast radius as a dependency graph:
    - Layouts: *Swimlane* (the change, then one lane per hop, with blockers under the change) or *Radial* (the
      change in the centre, one ring per hop).
    - Shapes show the object kind and colours show the severity. Solid lines are schema paths, dashed lines
      data, dotted lines calls, and bold lines application code.
    - Filter by layer, path kind, severity and hop count, or show the intermediate columns.
    - Click a node to open it in the inspector and highlight its path from the change; press Esc twice to clear
      the highlight.
    - Export a PNG, or copy the graph as a Mermaid flowchart.
  - **Vector map** places the radius and its nearest neighbours by embedding similarity:
    - clusters are labelled by table and object type, and you can click one to focus it;
    - a halo marks objects in the radius;
    - a dashed ring marks semantic coupling without a dependency.
  **Audit all** queues every card, nearest and most central first.

The header shows the Ollama and Qdrant status. If Ollama goes away, audits are parked as **Pending Ollama** and
the static verdict stays visible. When Ollama is back, they resume on their own (the server re-checks every
15 s) or when you click **Resume audits**.

The API is documented at <http://localhost:8000/docs>. Every view in the UI is backed by a JSON or
server-sent-events endpoint under `/api/`. Two endpoints prepare each blast radius for drawing:

- `GET /api/events/{id}/graph-view` returns graph-ready nodes and edges. Every edge is labelled with how the
  impact travels: the alias binding and line, the `EXEC` site, the writer of a data path, or the API and file
  line in application code. The same view comes as Mermaid `flowchart` text, ready to paste into a PR. You can
  filter by layer (T-SQL / C# / Python), path kind and severity, and optionally show the intermediate result-set
  columns and staging columns.
- `GET /api/events/{id}/vector-map` returns a 2D projection (PCA) of the radius's embeddings and their nearest
  neighbours in the index, clustered with k-means. Objects outside the radius that sit very close to it are
  flagged `semantic_only`: possible coupling with no visible dependency, such as duplicated logic or SQL built at
  run time.

## Configuration

Settings are read from these sources, highest priority first:

1. environment variables
2. `.env` (copy `.env.example`)
3. [config/ollama.yaml](config/ollama.yaml)
4. built-in defaults

| Setting | Variable | Default |
| --- | --- | --- |
| Ollama URL | `OLLAMA_BASE_URL` | `http://localhost:11434` |
| Audit model / fallbacks | `OLLAMA_AUDIT_MODEL` / `OLLAMA_AUDIT_FALLBACK_MODELS` | `qwen3:8b` / none |
| Embedding model / dimension | `OLLAMA_EMBED_MODEL` / `OLLAMA_EMBED_DIM` | `nomic-embed-text` / 768 |
| Context window / output tokens | `OLLAMA_NUM_CTX` / `OLLAMA_NUM_PREDICT` | 8192 / 1024 |
| Read timeout (includes time to first token) | `OLLAMA_GENERATE_TIMEOUT` | 180 s |
| Audit concurrency | `OLLAMA_AUDIT_CONCURRENCY` | 1 |
| Qdrant URL / collection | `QDRANT_URL` / `QDRANT_COLLECTION` | `http://localhost:6333` / `spire_objects` |
| Workspace name | `SPIRE_WORKSPACE` | `default` |
| Fake services (demo, tests) | `SPIRE_FAKE_SERVICES` | off |
| Application languages | `SPIRE_CODE_LANGUAGES` | `csharp,python` |
| Extra exclude globs (appended to the defaults) | `SPIRE_CODE_EXCLUDE` | none |
| Largest application file scanned | `SPIRE_CODE_MAX_FILE_BYTES` | 2 MiB |
| Vector-map coupling threshold (cosine) | `SPIRE_VECTOR_COUPLING` | 0.75 |

Any other field can be set in nested form, for example `OLLAMA__QUEUE__HEALTH_POLL_S=30`.

Some settings are guarded:

- Only allow-listed audit models are accepted (`qwen3:8b`, `qwen3:14b`, `qwen3:30b-a3b`).
- Thinking mode stays off unless `governance.allow_thinking` is set.
- `governance.pin_digest` refuses to audit with any other build of the model.

If the Qdrant collection's vector size does not match the embedding model, indexing is disabled rather than
the collection being silently re-created. `python -m scripts.setup_env --recreate-collection --yes` fixes it,
but drops the collection.

## Tests

| Command | Runs | Needs |
| --- | --- | --- |
| `pytest` | parser, lineage, application-code scanners, graph, cascade, prompts, LLM client failure handling, API and static UI | nothing |
| `pytest -m integration` | Qdrant semantic search | Qdrant on :6333 |
| `pytest -m live` | real `qwen3:8b` audits of the golden cases | Ollama with both models |
| `pytest -m mermaid` | renders the graph-view Mermaid text | the Mermaid CLI (`mmdc`) on PATH |
| `pytest -m e2e` | the UI in headless Chromium | `pip install -e ".[e2e]"` and `python -m playwright install --only-shell chromium` |

Tests whose service is unreachable are skipped. The expected results in
`tests/fixtures/expected/*.json` were written by hand from the scenarios in [PLAN.md](PLAN.md) §8.

## Repository layout

```text
src/spire/
  code/     C# (tree-sitter) and Python (ast) scanners, embedded-SQL normalization, catalog linker, app loader
  sql/      batching (GO splitting), identifiers, catalog, symbol table and rewrites, lineage,
            functions, procedures, temp tables / variables, dynamic SQL, Batch 1 loader, Batch 2 extractor
  graph/    graph model and builder, HITS / Co-HITS ranking, projection, blockers, cascade
  vector/   Ollama embedder, Qdrant store (hybrid search), in-memory fakes, vector-map projection (PCA, k-means)
  llm/      Ollama client, payloads, preflight, prompt and slicer, streaming JSON, audit queue, auditor
  api/      FastAPI app, SSE jobs, routes, graph view and Mermaid export
  static/   the web UI (HTML / CSS / JS, no build step); vendor/ holds Cytoscape.js (MIT, pinned, hashed)
  config.py settings      __main__.py  CLI
scripts/setup_env.py      preflight, model pulls, warm-up
config/ollama.yaml        default settings
tests/                    test suites, T-SQL fixtures and C# / Python app fixtures (tests/fixtures/app/)
archive/prototype/        the original Co-HITS document search prototype
PLAN.md                   design spec and milestone tracker
```

## Limitations

- Spire reads T-SQL (SQL Server dialect), C# and Python. It analyses the files you give it; it does not connect
  to a database.
- Application code is read syntactically, with no Roslyn semantic model and no type checker:
  - method-to-method calls inside the application are not followed;
  - values the application writes are not traced into SQL readers;
  - SQL built at run time, beyond local string constants, is marked *needs review* or missed.
- Dynamic SQL is resolved only as far as its string can be assembled statically. Objects that build SQL at run
  time are marked *needs review* and audited first.
- CLR objects, linked servers and cross-database references are recorded as unresolved, not followed.
- The heuristic and the LLM can disagree. The static verdict is always shown next to the model's, and the
  model's verdict is advice, not proof.

## License

MIT. See [LICENSE](LICENSE).
