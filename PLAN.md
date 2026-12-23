# Spire → T-SQL Change-Impact Cascade Analyzer — Plan

## Context

Spire today is a proof-of-concept Co-HITS document search engine (`src/prototype/`). It turns a text corpus into a weighted document↔keyword bipartite graph, ranks it with Co-HITS, and projects the top results into a document↔document graph. One README goal is to parse `*.sql` DDL into database entities. This plan reuses the same idea (bipartite graph + HITS-family ranking) on a concrete problem: **given a baseline T-SQL schema (Batch 1) and a migration script (Batch 2), find every downstream object the migration blocks, breaks or changes, rank them, and have a local LLM decide which breaks are real.** The graph is built from sqlglot ASTs with a scope-aware symbol table, Qdrant provides semantic search, Ollama `qwen3:8b` audits the results, and a FastAPI backend serves a vanilla HTML/CSS/JS UI.

Two kinds of breakage are reported separately throughout:
- **BLOCKER**: the Batch 2 statement itself fails at deploy time. Causes: a `SCHEMABINDING` dependent, or a DEFAULT/CHECK constraint, computed column, index or key on the column.
- **Runtime impact** (`HARD_BREAK` / `SOFT_IMPACT` / `FALSE_POSITIVE`): the statement succeeds, but dependents fail or change behaviour.

Impact travels four ways, and every path is labelled `path_kind`:
- **schema**: object reads/writes, functions, views
- **data**: values flowing through temp/staging tables into persisted columns that other objects read
- **call**: a callee proc breaking propagates to the procs that call it
- **app**: C# or Python application code that maps, queries or calls the changed object (§10)

Batch 1 also accepts **C# (`.cs`) and Python (`.py`)** application sources, as files or directories, alongside `.sql`. Scanners link ORM mappings, stored-procedure calls and embedded SQL to the T-SQL catalog (§10). The UI draws each blast radius as an interactive **dependency graph**, and also as a 2D **vector-proximity map** of the Qdrant embeddings (§11).

Everything LLM-related goes through one typed configuration layer and one hardened client: model roles, timeouts, inference options, structured JSON output, token budgeting, queueing, preflight/auto-pull, degraded mode and model governance. That spec is **§9**.

**Step 0 of implementation:** `PLAN.md` at the repo root mirrors this plan; tick milestones there (§7) as they land.

---

## 1. Codebase & environment audit

### How the existing code works
| Concern | Implementation today |
|---|---|
| **File search / ingestion** | `parsedocs.py`: `file_parse_engine` reads `.txt/.md/.docx`, tokenizes with NLTK, removes stop words, lemmatizes and returns `Counter{lemma: count}`. `file_detail` is the per-document record (`file_id` = SHA-512 of the text, `token_info`, `encode_for_json()`). `file_search.py` is an older copy that runs on import against a hard-coded path. "Search" means the query keywords seed Co-HITS; there is no index. |
| **Co-HITS** | `co_hits.py`: `convert_json_to_adjacency_matrix` builds a dense docs×keywords `W`. `calculate_cohits(doc_keyword_map, q_keywords, λ, cnt_iteration=10)` row-normalizes W into `W_u`, column-normalizes it into `W_v`, seeds `y₀[kw∈query]=1`, then iterates `x=(1-λ)x₀+λ·W_vᵀy` and `y=(1-λ)y₀+λ·W_uᵀx`. It **writes `new_keywords_*.json` to the CWD as a side effect** and returns `(doc_id→score, kw→score, metrics)`. |
| **Bipartite graph** | It exists only implicitly as W plus `visualize_graph.To_bipartite_graph` (flat `{file_name, keyword, weight}` records). `one_mode.py` projects documents sharing top keywords into an undirected `graph.Graph`. `graph.py` is a hand-rolled adjacency-dict graph with one edge per neighbor. `graph_generator.py` and `visualize_graph.py` render PNG/plotly output. |

### Preserve / refactor / replace
`src/prototype/` stays **frozen** as the research reference; nothing new imports it.

| Existing | Fate | New home |
|---|---|---|
| `co_hits.calculate_cohits` | **Refactor** (numpy/scipy-sparse, no file I/O) | `spire/graph/ranking.py::cohits_propagate()`, which seed-expands hybrid search results |
| `co_hits.convert_json_to_adjacency_matrix` | **Refactor** | `spire/graph/ranking.py::adjacency()` |
| HITS (new; Co-HITS with λ=1 and no seed) | **New** | `spire/graph/ranking.py::hits()` |
| `one_mode.one_mode_projection` | **Refactor** into the "objects sharing columns" projection | `spire/graph/projection.py` |
| `parsedocs.file_detail` pattern | **Refactor** | `spire/sql/batching.py` (`SqlSourceFile`, `SqlBatch`) |
| NLTK pipeline, `.docx` reader | **Drop** | — |
| `graph.py` | **Replace** with `networkx.MultiDiGraph` | `spire/graph/model.py` |
| `visualize_graph.py`, `graph_generator.py` | **Replace** with the web UI | `spire/static/` |
| `main.py`, `file_search.py` | **Replace** | `python -m spire analyze …`, `uvicorn spire.api.app:app` |

### Local service / package readiness (re-checked 2026-12-03)
| Item | Status | Action |
|---|---|---|
| Python | 3.14.0 | M0 confirms wheels for `qdrant-client`/`grpcio`/`pydantic-core`/`playwright`. Fallback: a `py -3.13` venv |
| networkx 3.6.1, numpy 2.4.3, httpx 0.28.1 | installed | reuse |
| sqlglot (pinned), scipy, fastapi, uvicorn, python-multipart, qdrant-client, **pydantic-settings[yaml]**; dev: pytest, pytest-asyncio, respx, playwright | **missing** | `pyproject.toml` |
| Qdrant | **running** as container `qdrant-local` (`setup.notes.md`: `docker run … -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant`), 0 collections | reuse; `docker-compose.yml` is only an optional equivalent |
| Ollama | **v0.40.20, native**, running on :11434. `qwen3:8b` (Q4_K_M, 5.23 GB, digest `500a1f067a9f`) and `nomic-embed-text:latest` (F16, 0.27 GB, digest `0a109f422b47`) are pulled. Baseline metrics are in the notes log (`claud_processing_notes.md`) | re-check with `python -m scripts.setup_env --warmup` once M0 lands |
| Hardware | Ryzen 7 5700X (8C/16T, **non-hybrid**), 32 GB RAM, Radeon RX 5500 XT | **GPU inference confirmed**: `/api/ps` shows `size_vram` = full model size for both models (6.19 GB + 0.34 GB at `num_ctx` 8192). The earlier CPU assumption was wrong. Tuning is in §9.3 |

The app **degrades gracefully** (details in §9.7):
- With Ollama down, ingestion, HITS and the deterministic blast radius still run.
- Audit cards show **Pending Ollama**.
- Embedding is deferred and backfilled later.
- Search falls back to exact/lexical matching.
- `SPIRE_FAKE_SERVICES=1` swaps in in-memory Qdrant, a hash embedder and a canned LLM, for demos and E2E tests.

---

## 2. Directory & module layout

```
pyproject.toml   .env.example   docker-compose.yml (optional: qdrant + "mssql" profile)
config/ollama.yaml                  # non-secret Ollama defaults (§9.1); env / .env override it
scripts/__init__.py
scripts/setup_env.py                # python -m scripts.setup_env [--pull-models] [--warmup] [--recreate-collection --yes] [--json]
src/spire/
  config.py                         # Pydantic Settings: AppSettings{ollama, qdrant, cascade, api, code, vector_map} (§9.1, §10.1, §11.2)
  __main__.py                       # CLI: analyze <batch1...> --migration <batch2...> [--json]
  code/                             # application-code scanners (§10)
    models.py                       # AppNode, AppRef, CodeStatement (line spans + refs, reused by the slicer)
    sources.py                      # discovery, extension routing, exclude globs, module ids
    embedded_sql.py                 # SQL template normalization (placeholders), Analyzer.analyze_sql, .cs/.py line mapping
    csharp_scanner.py               # tree-sitter-c-sharp: EF Core / Dapper / ADO.NET mappings, proc calls, inline SQL
    python_scanner.py               # stdlib ast: SQLAlchemy / Django / SQLModel mappings, DB-API / SQLAlchemy calls
    app_loader.py                   # scan results → Batch1Model.app (nodes, refs, warnings)
  sql/
    batching.py                     # split_go_batches(), SqlSourceFile, SqlBatch(file, start_line, text, sha)
    identifiers.py                  # canonicalize_*; 2/3/4-part names; current-database tracking (USE)
    segments.py                     # program body start + statement segmenter (drops BEGIN/END, TRY/CATCH, IF/ELSE)
    lexer.py                        # token helpers (#/##/@ merging, multi-part names, batch header, USE) for flags + fallbacks
    catalog.py                      # pass 1: tables, columns, constraints, indexes, synonyms, object signatures
    symbols.py                      # Scoped Symbol Table: ProgramContext, QueryScope, Source kinds, resolver
    rewrite.py                      # pre-qualify AST rewrites: synonyms, TVF calls, locals, inserted/deleted
    local_relations.py              # #temp / ##global / @tv / @Result + scalar variable lineage
    lineage.py                      # per-statement reads/writes/derivations (SELECT/INSERT/UPDATE/DELETE/MERGE/OUTPUT)
    functions.py                    # scalar / iTVF / mTVF
    procedures.py                   # signatures, EXEC call sites, arg/output bindings, result sets, INSERT…EXEC
    dynamic_sql.py                  # string-var assembly, placeholder parse, literal mention scan
    flags.py
    batch1_loader.py  batch2_extractor.py  models.py
  graph/   model.py  builder.py  ranking.py  cascade.py  blockers.py  projection.py  snapshot.py
  vector/  embedder.py  qdrant_store.py  fake.py  projection.py   # projection: PCA + k-means for the vector map (§11.2)
  llm/
    ollama_client.py                # async httpx client: chat (stream+format), embed, tags, show, ps, pull, version
    payloads.py                     # build_chat_payload / build_embed_payload from Settings (single source of truth)
    schema.py                       # AuditVerdict (LLM contract) + AuditRecord (server envelope)
    budget.py                       # token estimator (+calibration), context budget
    slicer.py                       # AST-guided snippet slicer (§9.4)
    prompts.py                      # PROMPT_VERSION, system/user templates, Known facts
    stream_extract.py               # incremental JSON scan: early severity + reason deltas
    queue.py                        # priority audit queue, concurrency, retry/backoff, pending/resume
    preflight.py                    # health/model/dimension checks, pull, warmup (shared by API + scripts)
    auditor.py  fake.py
  api/     app.py  state.py  jobs.py  graph_view.py  routes_{ingest,search,impact,audit,health}.py
  static/  index.html  styles.css  app.js
    vendor/                         # vendored, pinned, offline (§11.3): cytoscape.min.js,
                                    # MANIFEST.json {file, version, sha256, license}, LICENSE-* files
tests/
  conftest.py
  fixtures/batch1/*.sql  fixtures/batch2/*.sql  fixtures/audit_cases/*.json  fixtures/expected/*.json
  fixtures/app/csharp/OrderRepository.cs  fixtures/app/python/order_service.py   # §10.6
  test_tsql_parser.py  test_cascade_engine.py  test_hybrid_auditor.py  test_api_ui.py
  test_app_code_scanner.py          # §10.7
  test_ollama_config.py             # settings, payloads, slicer, AuditVerdict, failure handling, preflight (§9.9)
  test_sqlserver_oracle.py          # optional, marker "sqlserver"
```

---

## 3. Parsing rules (Batch 1)

### 3.1 Two-pass load
1. **Pass 1 (catalog/signatures)**, per `GO` batch:
   - tables and columns (types, nullability, computed expressions)
   - constraints and indexes; Batch 1 `ALTER TABLE … ADD` folds into the **effective table DDL**
   - **synonyms** (`CREATE SYNONYM s FOR target`)
   - every object header: name, kind, params (type, direction, default), `RETURNS` shape, `SCHEMABINDING`

   The current database comes from `CREATE DATABASE`/`USE`. **Pass 1 is the only place nodes are created.**
2. **Pass 2 (lineage).** Resolve view, TVF and proc result-set output columns in dependency order (memoized DFS; a cycle produces a warning). Then run the scoped resolver (§3.2) over every program body.

### 3.2 Scoped Symbol Table & alias resolution (`symbols.py`, `rewrite.py`)
**Pre-qualify rewrite pipeline.** Each statement's AST is normalized so that sqlglot `qualify()` / `build_scope()` / `lineage()` see only ordinary tables:
1. **Synonyms** → their target (`dbo.syn_orders` → `dbo.orders`); the original is kept as a `via_synonym` annotation. A target outside the current database (`RemoteDB.dbo.Orders`) becomes an **external** source: no node, recorded in `unresolved_refs`.
2. **TVF calls** (`FROM dbo.fn(…) f`, `CROSS/OUTER APPLY dbo.fn(…) f`) → pseudo-table `dbo.fn`, with its output-column schema and `arg_bindings`.
3. **Local relations** (`#t`, `##t`, `@tv`, `@Result`) → pseudo-tables `__local__.<proc>.<name>`, registered in the `MappingSchema` with their current columns.
4. **`inserted`/`deleted`** → the trigger's parent table (or, inside an `OUTPUT` clause, the DML target).

**Structures**
```
ProgramContext (one per view/proc/func/trigger)
  params      {@name: VarSymbol(type, direction=in|out, default, derives:set[ColRef])}
  variables   {@name: VarSymbol(type, derives, string_fragments)}     # scalar variable lineage
  locals      {name: LocalRelation(columns{name: ColSymbol(type, derives)}, created_at_line)}
  inherited   {#name}                                                  # used but not created here
QueryScope (one per SELECT / CTE / derived table / subquery / APPLY body / DML statement)
  parent      QueryScope | None          # correlated subqueries + APPLY see outer sources
  sources     {alias: Source}            # alias = explicit alias or bare object name
  ctes        {name: CteDef(columns)}    # visible to later sibling CTEs and to the body
  projection  [ProjectedColumn(name, ordinal, derives:set[ColRef], transform, type)]
Source = CatalogTable(node) | View(node, ocols) | Cte(def) | Derived(projection)
       | TvfCall(func, ocols, arg_bindings) | Local(rel) | Pseudo(inserted|deleted → table) | External(name)
ColRef = column:<id> | ocol:<id>        # always canonical; never an alias
```

**Resolution rules**
1. **Qualified `x.col`**: find alias `x` in the current scope, then outward (correlation; the right side of APPLY sees the left side). If `x` is no alias, try it as a bare or schema-qualified object name in scope (`Orders.Status`, `dbo.Orders.Status`).
2. **Unqualified `col`**:
   - Search the current scope's sources. One match binds. Several matches are **ambiguous**: add a weight-0.3 edge to each candidate plus a warning.
   - With no match, try the outer scope, then select-list aliases (only valid in `ORDER BY`), then `unresolved_refs`.
3. **CTEs**: processed in order. `WITH X (a, b) AS (…)` renames columns positionally. Recursive CTE: the anchor member defines the columns, then the recursive member resolves against them. **Column aliases chain through levels**: `RankedOrders.CurrentStatus` ← `o.Status` → `LatestStatus.CurrentStatus` ← `r.CurrentStatus` → base `dbo.orders.status`.
4. **Derived tables** `(SELECT …) AS sub [(c1, c2)]` and **APPLY bodies** expose their projection as a source.
5. **Shadowing**: an inner scope reusing an alias (e.g. `o`) binds to the inner source.
6. **DML targets (T-SQL forms)**:
   - `UPDATE o SET o.Status = … FROM dbo.Orders o JOIN …`: target `o` resolves through the FROM sources to `dbo.orders`. This gives **`writes` edges on `dbo.orders.status`**, never a node named `o`.
   - `DELETE o FROM dbo.Orders o …` and `DELETE FROM o FROM …` resolve the same way.
   - `MERGE tgt USING src ON … WHEN MATCHED THEN UPDATE SET tgt.c = src.c …`
   - An updatable CTE or view (`WITH x AS (SELECT … FROM dbo.Orders) UPDATE x SET …`) writes through to its base column.
   - `OUTPUT inserted.c, deleted.c INTO t`: `inserted`/`deleted` are the DML target.
7. **Write lineage**:
   - `INSERT INTO t (cols) SELECT …` maps by position against the column list.
   - `INSERT INTO t SELECT …` **without a column list** maps against the table's insertable columns in ordinal order and sets `positional_insert`; a count mismatch raises a warning.
   - `SELECT … INTO #t` creates a local relation.
   - `INSERT INTO x EXEC proc` maps positionally from the callee's result set (§3.4).
   - Each written catalog column gets `derives` edges from the base columns flowing into it (through any number of locals and CTEs), annotated `by: <program>`.
8. **Invariant**: resolution never creates nodes. Anything not bound to the pass-1 catalog goes to `unresolved_refs`. A test asserts no node id comes from an alias, CTE name or local name.

### 3.3 User-defined functions (all three shapes)
| Shape | Detected by | Output | Lineage |
|---|---|---|---|
| **Scalar** `RETURNS <type>` | `RETURNS` not followed by `TABLE`/`@v TABLE` | — | Body reads → func. **Call sites**: a 2-part `schema.fn(…)` resolving to a catalog scalar UDF, in SELECT lists, WHERE/JOIN/ON, CHECK, DEFAULT, computed columns and SET right-hand sides. Each gives an `invokes` edge func → consumer with `clauses` and `arg_bindings` |
| **Inline TVF** `RETURNS TABLE AS RETURN (SELECT…)` | `RETURNS TABLE` | projection → `ocol:` | Processed as a view; output columns `derive` from base columns (`direct/expression/aggregate`) |
| **Multi-statement TVF** `RETURNS @Result TABLE(…)` | `RETURNS @v TABLE` | `@Result` columns → `ocol:` | `@Result` is a local relation; INSERT (positional) and UPDATE SET build its derivations |

- **Consuming a TVF**: alias columns (`f.OrderTotal`) bind to the TVF's output columns through the rewrite in §3.2. Argument expressions become `reads` edges with clause `apply_arg` plus `arg_bindings` (declared vs. actual type).
- **SCHEMABINDING** (views and functions): `schemabound: true`, plus `schema_bound` edges from referenced base columns and tables. These feed the blocker pass (§5.2). `SELECT *` inside a schemabound object raises a warning.

### 3.4 Stored procedures (`procedures.py`)
1. **Signatures**:
   - `params[{name, type, length/precision, direction: in|out, default}]` from `CREATE PROCEDURE dbo.p @a INT, @b VARCHAR(20) = 'x' OUTPUT`
   - `READONLY` table-valued parameters are recorded as `tvp` (no lineage)
2. **Call sites**, parametrized forms:
   - `EXEC dbo.usp_Child`
   - `EXECUTE dbo.usp_Child`
   - `EXEC usp_Child` (defaults to `dbo`)
   - `EXEC [dbo].[usp_Child]`
   - `EXEC SpireSales.dbo.usp_Child` (local if db = current, else external)
   - `EXEC @rc = dbo.usp_Child …`
   - positional or named args; `@x = @v OUTPUT`; `DEFAULT`
   - through a synonym

   Each call gives an `exec_by` edge **callee → caller** with:
   - `lines`
   - `arg_bindings {param: {kind: literal|variable|default, value|var, derives, arg_type, param_type}}`
   - `output_bindings {param: caller_var}`
   - `return_var`
   - `in_try_catch`
   - `insert_exec_target`

   `EXEC @procName` (variable callee) is a **dynamic call**: no edge, `has_dynamic_sql`, `needs_review`. T-SQL forbids column expressions as EXEC arguments, so column values reach callees through **variables** (`SELECT @v = t.Col`) whose lineage is tracked, or through **inherited temp tables** (§3.5).
3. **Parameter type contracts**: `arg_bindings` and variables carry declared types. When a Batch 2 type change touches a column, the conflicts listed below are flagged.
   - **Flagged as `param_type_conflict`:**
     - the column is compared with or assigned to a parameter or variable of another type family or a shorter length (`o.Status = @Status` with `@Status VARCHAR(20)` after `Status → INT`)
     - a variable derived from the column is passed into a callee parameter of a conflicting type
   - **Flagged as `literal_type_conflict` (hard heuristic):** the column is compared with or assigned to a non-convertible literal (`o.Status = 'Shipped'` after `→ INT`).
4. **Output parameters** are contract surfaces: an `ocol:dbo.usp_x.@laststatus` node (kind `output_param`) that `derives` from its source columns. The caller's receiving variable inherits that derivation, and later uses of it are `reads` on the ocol in the caller.
5. **Result sets**: each top-level `SELECT` that has no `INTO` and assigns no variables becomes a result set `rs{n}`, with columns `ocol:dbo.usp_x.rs1.<col>` (ordinal, type, derives). `rs_wildcard: true` when the projection uses `*` from a table or view.
   - Consumers: `INSERT INTO #t|table [ (cols) ] EXEC dbo.usp_x` maps positionally (`insert_exec`).
   - **Result-set shape change** (column add/drop under a wildcard projection) makes positional `INSERT…EXEC` consumers **hard** (column count mismatch).
   - A type change makes them soft, or `precision_overflow_risk` when the target column is narrower.
6. **TRY/CATCH**: a call inside `BEGIN TRY` sets `in_try_catch`. A hard callee then yields a **soft** heuristic in the caller (`caught_by_try`).

### 3.5 Local relations, variables, dynamic SQL, other traps
- **`#temp` and `@tbl`** are scoped to their program (`__local__.<proc>.<name>`), so the same name in two procs never collides.
  - Each local column holds `derives` (a set of base columns), giving transitive lineage `dbo.orders.status → #TempOrders.Status → dbo.ordersummary.currentstatus`.
  - Flags `uses_temp_tables` / `uses_table_vars`.
  - **Inherited temps**: a `#t` referenced but not created in proc B resolves through callers that create `#t` and `EXEC` B. With no such caller, it goes to `unresolved_refs`.
- **`##global`** temps can link procs across sessions, so they are a shared entity node `temp:##name`, whose columns come from the first creating statement.
- **Scalar variables**: `DECLARE @v T = expr`, `SET @v = expr`/`(subquery)` and `SELECT @v = col` keep `derives` and the declared type.
- **Dynamic SQL** (`dynamic_sql.py`):
  - **Detection:** `sp_executesql`, `EXEC(@sql)`, `EXEC('…' + …)`, `EXEC @procName`.
  - **Assembly:** string variables are built across statements (`SET @sql = N'…'`, `SET @sql += …`, `DECLARE @sql … = …`), with non-literal parts replaced by `__dyn_n__` placeholders before parsing.
  - **Edge weights:**
    - resolved columns: `via_dynamic`, weight 0.3
    - a placeholder in a name position: a table-level `dynamic_unresolved` edge
    - text that won't parse: a literal scan for catalog table/column mentions, kept as `literal_mentions`
  - **Routing:** `has_dynamic_sql` objects in a blast radius are always `needs_review` and are **queued first for `qwen3:8b`** in audit-all.
- **Computed columns**: `computes` edges from referenced columns, `invokes` from UDFs. **Constraints/indexes** are constraint nodes; unnamed ones get `$auto` ids.
- **Triggers** (header parsed in pass 1, `catalog.py`; trigger cascades in §5.3):
  - `timing`:
    - `AFTER` / `FOR` → `"AFTER"`
    - `INSTEAD OF` → `"INSTEAD_OF"`
    - `BEFORE` → `"BEFORE"`: not T-SQL; accepted leniently with catalog warning `non_tsql_trigger_timing` and treated like `INSTEAD_OF`
    - no timing word → `"AFTER"`, the T-SQL default
  - `events` ⊆ `[INSERT, UPDATE, DELETE]`, in canonical order. It replaces the old `trigger_events` key in the catalog dict, the node and the golden.
  - `parent_table`: the canonical `table:` id.
  - Body: `inserted`/`deleted` → the parent table; `UPDATE(col)` / `COLUMNS_UPDATED()` → clause `update_check`.
  - **Update guard**: when *every* write statement and EXEC of the trigger lies inside `IF UPDATE(a) [OR UPDATE(b) …]`, the trigger gets `update_columns = {a, b}`. Otherwise it is `null`, meaning it acts on any UPDATE.
  - An EXEC inside a trigger gives the usual `exec_by` (callee → caller), **plus a forward `trigger_exec` (trigger → callee proc)** with the same `lines` / `arg_bindings`.

---

## 4. Contracts

### 4.1 Canonical identifiers
- Strip `[]` and `""` quoting and lowercase everything. A missing schema becomes `dbo`. A 3-part name is local when its db equals the current database, otherwise external. 4-part names are external.
- Ids:
  - `table:` `column:` `view:` `proc:` `func:` `trigger:` `constraint:` `synonym:` `temp:##x`
  - `ocol:` (view/TVF column `ocol:dbo.v.col`, result set `ocol:dbo.p.rs1.col`, output param `ocol:dbo.p.@x`)
  - application ids (§10) **keep source case**, because C# is case-sensitive:
    - `cs_class:SpireSales.Data.Order`
    - `cs_method:SpireSales.Data.OrderRepository.CountShipped` (overloads get `#2`, `#3`, …)
    - `py_module:order_service`, `py_class:order_service.Order`, `py_function:order_service.open_orders`
    - Python module paths are relative to the scan root and dotted.
- SQL names found in application code are canonicalized with the rules above. Application scanners **never create SQL nodes**: unresolved names go to the app node's `unresolved_refs`.

### 4.2 Graph schema (`nx.MultiDiGraph`; edge key = kind; direction = **provider → consumer**)
**Node attributes**
- **All nodes:** `id`, `kind`, `partition` (`entity` = table/column/ocol/temp; `program` = view/proc/func/trigger/constraint **and the app kinds `cs_class`/`cs_method`/`py_module`/`py_class`/`py_function`**; `alias` = synonym), `name`, `schema`, `database`, `external`, `source_file`, `start_line`, `end_line`, `definition`, `hits_authority`, `hits_hub`, `unresolved_refs`.
- **app nodes:**
  - `language` (`csharp` | `python`)
  - `file_path`, `start_line`, `end_line`, `signature`
  - `framework_tags` (e.g. `ef_core`, `dapper`, `ado_net`, `sqlalchemy`, `django`, `sqlmodel`, `pyodbc`, `pymssql`)
  - `parent` (the containing class or module id)
  - `class_role` (`entity` | `context` | `repository` | `other`; classes only)
- **column:** `data_type`, `nullable`, `is_pk`, `is_computed`, `computed_expr`, `persisted`.
- **ocol:** `ocol_kind` (view|tvf|result_set|output_param), `ordinal`, `rs_index`, `data_type`.
- **func:** `func_type`, `params`, `return_type`.
- **proc:** `params`, `result_sets` (count), `rs_wildcard`.
- **view / func:** `schemabound`.
- **programs:** `has_select_star`, `has_dynamic_sql`, `uses_temp_tables`, `uses_table_vars`, `has_insert_exec`, `has_positional_insert`, `uses_synonyms`, `has_try_catch`.
- **synonym:** `target`, `resolved`.
- **trigger:** `timing` (`AFTER` | `INSTEAD_OF` | `BEFORE`), `events` (list), `parent_table` (`table:` id), `update_columns` (list | null).

**Edges**
| kind | provider → consumer | attrs |
|---|---|---|
| `reads` | column / table / ocol / temp → program | `clauses`, `lines`, `via_wildcard`, `via_dynamic`, `via_local`, `via_synonym`, `dynamic_unresolved`, `literal_conflicts`, `weight` |
| `writes` | program → column / table / temp | `op`, `lines`, `positional`, `weight` |
| `derives` | column / ocol → ocol **or persisted column** | `transform`, `by` (writer program), `via_locals` |
| `invokes` | func → program / computed col / constraint | `clauses`, `lines`, `arg_bindings` |
| `exec_by` | callee proc → caller proc | `lines`, `arg_bindings`, `output_bindings`, `return_var`, `in_try_catch`, `insert_exec_target` |
| `produces` | view / TVF / proc → its ocols | structural |
| `computes` | column → computed column | `lines` |
| `schema_bound` | column / table → schemabound object | `columns` |
| `resolves_to` | synonym → target | structural |
| `references` | view / TVF → program using it as a source (object level) | `clauses`, `lines` |
| `app_maps_entity` | table / column → `cs_class` / `py_class` | `property`, `clr_type` / `orm_type`, `nullable`, `mapping` (`attribute` \| `fluent` \| `convention`), `lines`, `weight` |
| `app_reads` | table / column / view / ocol → app method / function / module | `api`, `lines`, `via_entity`, `whole_entity`, `literal_conflicts`, `confidence_source`, `weight` |
| `app_writes` | table / column → app method / function | `op`, `api`, `lines`, `via_entity`, `confidence_source`, `weight` |
| `app_calls_proc` | proc → app method / function | `api`, `lines`, `param_bindings` (names passed), `positional_args` (count or null), `output_params`, `confidence_source`, `weight` |
| `app_contains` | `cs_class` → `cs_method`; `py_module` → `py_class` / `py_function` | structural: HITS closure and UI grouping; **never traversed by the cascade** |
| `fires` | table → trigger | `timing`, `events`, `update_columns` |
| `trigger_exec` | trigger → proc it EXECs (**forward**; triggers only) | `lines`, `arg_bindings`, `in_try_catch` |
| `has_constraint`, `has_column`, `fk`/`fk_rev` | as before | |

The core read/write relation is bipartite (entity ↔ program). `invokes` and `exec_by` are typed program→program shortcuts, and ocols keep view/TVF/proc result chains bipartite.

`trigger_exec` is the only program → program edge pointing caller → callee. It exists for the trigger-chain rules (§5.3), not for call impact. HITS ignores it, because `exec_by` already gives the call closure.

**App edges always point SQL → app** (provider → consumer), including `app_writes`, which records a dependency, not the direction values flow. Application code never provides anything to a SQL node, so **adding application files cannot change any SQL node's hop or severity** (asserted in §10.7-G).

Weights by `confidence_source`:
- `orm` = 1.0: attribute, fluent or convention mappings, and explicit stored-procedure APIs
- `embedded_sql` = 0.85: SQL text parsed by sqlglot, including `EXEC` text and ODBC `{CALL …}`
- `heuristic` = 0.5: name-based accessors, and catalog mentions in strings that do not parse

### 4.3 HITS
- Run on the **dependency view** (edges reversed to consumer → provider, except `writes`). `exec_by` is reversed to caller → callee, so orchestrating procs gain hub score.
  - Column-level `has_constraint` is included reversed (a constraint depends on its columns).
  - **Call closure:** a caller also depends on what its callees depend on, at weight 0.5 per call level (up to 4 levels).
- Table authority adds its columns' authority.
- **Application nodes** take part in HITS through their `app_*` edges, reversed like `reads`. A container (`cs_class` with `class_role` repository/context/other, or `py_module`) also depends on everything its `app_contains` members depend on, at weight 1.0. A data-access repository or service therefore earns hub score for every table its methods touch.
- Without application files the graph is unchanged, and `expected/hits_scores.json` must stay byte-identical.
- Sparse power iteration to Δ<1e-8 (≤100 iterations), normalized to max=1.

### 4.4 Mutation events (Batch 2)
`MutationEvent{id, type, target, before, after, statement, source_file, start_line, resolved, flags}`. Types:
- `DROP_COLUMN`, `TYPE_CHANGE`, `NULLABILITY_TIGHTENED`, `RENAME_COLUMN`, `RENAME_TABLE`, `DROP_CONSTRAINT`, `DROP_TABLE`, `ADD_COLUMN` (affects positional INSERT and wildcard result sets), `OBJECT_REDEFINED` (an `ALTER PROCEDURE/VIEW/FUNCTION` lineage diff that includes **signature/result-set contract diffs**).
- `DROP_OBJECT` (`DROP VIEW/PROCEDURE/FUNCTION/TRIGGER`; added in M5): every consumer of the object is affected object-level.
- `NULLABILITY_TIGHTENED` carries the flag `data_validation_required`. The same type with nullability relaxed (explicitly, or implicitly as below) is a `TYPE_CHANGE` with `nullability_relaxed`.
- Rolling catalog flags: `target_renamed_earlier` (the statement names a column an earlier `sp_rename` renamed away) and `target_dropped_earlier`.

`TYPE_CHANGE` flags:
- `widening` / `narrowing`
- `family_change`
- `data_conversion_risk`
- `implicit_nullability_change` (`ALTER COLUMN` without `NULL`/`NOT NULL` resets the column to NULL)

Events are analysed against the Batch 1 baseline. A rolling catalog resolves names in later Batch 2 statements.

### 4.5 Qdrant collection `spire_objects`
- Vectors: 768-dim, Cosine (nomic-embed-text with `search_document:`/`search_query:` prefixes).
- Point id: `uuid5(node_id)`.
- Vector size comes from `settings.ollama.embed_dim` (768) and is checked at startup against both the model (`/api/show` → `embedding_length`) and the existing collection (§9.6).
- Long definitions are split into chunks on statement boundaries, at most `embed_chunk_tokens` (1,500) each, so they fit `embed_num_ctx` (2048).
- Payload extra: `embed_status: indexed | pending_embeddings` (degraded mode, §9.7).
- Application nodes are indexed alongside SQL objects (§10.5):
  - `object_type` values `CS_CLASS`, `CS_METHOD`, `PY_MODULE`, `PY_CLASS`, `PY_FUNC`
  - new payload fields `language` (`sql` | `csharp` | `python`; SQL points get `sql`), `orm_framework`, `parent`
  - `reads_tables` / `writes_tables` / `reads_columns` / `calls_procs` filled from the `app_*` edges

Payload:
```json
{ "node_id": "proc:dbo.usp_processorderbatch", "object_name": "dbo.usp_processorderbatch",
  "object_type": "PROC", "func_type": null, "schema": "dbo", "source_file": "06_procedure_chains.sql",
  "start_line": 20, "end_line": 60,
  "reads_tables": ["dbo.orders","dbo.shipments"], "writes_tables": ["dbo.orders","dbo.ordersummary"],
  "reads_columns": ["dbo.orders.status","dbo.shipments.shippedat"], "writes_columns": ["dbo.orders.status","dbo.ordersummary.currentstatus"],
  "reads_functions": [], "reads_views": [], "calls_procs": ["dbo.usp_getordersbystatus","dbo.usp_writeauditentry"],
  "called_by": ["dbo.usp_runnightlybatch"], "params": ["@status varchar(20)","@laststatus varchar(20) output"],
  "has_select_star": false, "has_dynamic_sql": false, "uses_temp_tables": true, "has_insert_exec": true,
  "has_positional_insert": false, "uses_synonyms": false, "is_schemabound": false,
  "literal_mentions": [], "hits_authority": 0.03, "hits_hub": 0.92, "chunk": 0, "workspace": "default" }
```
Payload indexes:
- keyword: `object_type`, `func_type`, `reads_tables`, `writes_tables`, `reads_columns`, `reads_functions`, `reads_views`, `calls_procs`, `called_by`, `workspace`, `language`, `orm_framework`
- bool: every `has_*`/`uses_*`/`is_*` flag
- float: `hits_hub`

### 4.6 Ollama auditor (summary; full spec in §9)
- `POST /api/chat`, streamed. The payload is built only by `llm/payloads.py` from Settings: top-level `think:false`, `keep_alive:"10m"`, `format: <AuditVerdict JSON Schema>`; `options` `{num_ctx 8192, num_predict 1024, temperature 0.1, top_p 0.9, seed 42, num_thread?}`.
- **SQL context** is only:
  - the Batch 2 statement
  - the Batch 1 effective table DDL
  - the candidate's definition, line-numbered and AST-sliced to ≤4,500 estimated tokens (§9.4)
- A short **Known facts** list carries deterministic findings without extra SQL:
  - blockers
  - alias-resolved reference lines (`line 31: o.Status → dbo.orders.status`)
  - CTE alias chain
  - `arg_bindings`/param types
  - literal conflicts
  - call path, plus whether the call is in TRY/CATCH and the predicted callee severity
  - data path
- **Output**: JSON constrained by Ollama's `format` to `AuditVerdict` (`severity`, `confidence`, `affected_lines`, `reason`, `suggested_tsql_fix`, `suggested_app_fix`) and validated again with Pydantic. Invalid output → one retry, then status `unparsed`, keeping the heuristic badge (§9.5).
- **Application candidates** (§10.5) use an app prompt template. The candidate context is the C#/Python slice, not SQL. Known facts add:
  - mapping facts (`Order.OrderStatus (string) ↔ dbo.orders.status, now int`)
  - parameter bindings against the new signature
  - the embedded SQL with resolved refs
  - the callee's predicted severity
- `PROMPT_VERSION` becomes `audit-v2`. It is part of the cache key.
- **Queue**: concurrency 1 by default, ordered by priority = hop decay × HITS authority (§9.5). Progress is streamed over SSE.
- **Cache key**: `(event_id, node_id, model, model_digest, PROMPT_VERSION, options_hash, sha(inputs))`.

### 4.7 REST / SSE API
| Method & path | Purpose |
|---|---|
| `GET /` | UI |
| `GET /api/health` | aggregate status: `{api, qdrant, ollama: "ready"\|"degraded"\|"offline", workspace}` |
| `GET /api/health/ollama` | preflight report (§9.6): reachability, version, models present/resolved, digests, `embedding_length`, `context_length`, loaded models and VRAM, warnings |
| `GET /api/audit/queue` / `POST /api/audit/queue/resume` | queue state (`queued/running/done/pending_ollama/failed`) / resume pending items once Ollama is back |
| `POST /api/batches/1` / `POST /api/batches/2` (multipart `files[]`) | ingestion jobs. Batch 1 accepts `.sql`, `.cs` and `.py`; Batch 2 accepts `.sql`. 409 if Batch 2 comes before Batch 1; 415 for other extensions; 400 if Batch 1 has no `.sql` |
| `GET /api/jobs/{id}/events` SSE | stages split→catalog→resolve→lineage→**scan_code**→graph→hits→embed→index→events; `counts` (adds `cs_classes`, `cs_methods`, `py_modules`, `py_classes`, `py_functions`, `app_edges`), `warning`, `complete`, `error` |
| `GET /api/summary` | counts, flags, events, top authority/hub |
| `GET /api/search?q=&mode=&types=TABLE,VIEW,PROC,TRIGGER,FUNC,SYNONYM,CS_CLASS,CS_METHOD,PY_MODULE,PY_CLASS,PY_FUNC&languages=sql,csharp,python&func_types=&flags=select_star,dynamic_sql,schemabound,insert_exec,positional_insert&limit=` | hybrid search; exact mode also matches synonyms (returned with their target) |
| `GET /api/nodes/{id}`, `/source`, `/call-graph?depth=3` | node card; source with highlights; caller/callee tree with arg bindings |
| `GET /api/events` | event list |
| `GET /api/events/{id}/blast-radius?max_hops=4&decay=0.6&data_paths=false` | `{event, target_authority, blockers, info, hops:{"1":[…],"2":[…],"3+":[…]}, edges}`; each node has `path_kind`, `paths`, `resolved_refs [{line, text, alias, binds_to}]` |
| `GET /api/events/{id}/audit/{node_id}` SSE | one audit. Events: `audit_started`, `severity` (sent early, as soon as the streamed JSON contains it), `reason_delta`, `verdict{AuditRecord}`, `audit_error{kind}` |
| `POST /api/events/{id}/audit-all` → `{job_id}`, progress on `/api/jobs/{id}/events` | queued audits. Events: `queued{order}`, per item the events above, `progress{done,total}`, `pending_ollama{remaining}` |
| `GET /api/events/{id}/graph-view?max_hops=&decay=&data_paths=&layers=&path_kinds=&severities=&via=` | graph-ready `nodes[]`, `edges[]` and a server-built `mermaid` string (§11.1) |
| `GET /api/events/{id}/vector-map?related=3&limit=150` | 2D projection of the radius and its semantic neighbours: `points[]`, `clusters[]`, `notice` (§11.2) |

### 4.8 UI (`static/`, vanilla JS, no build)
- **Ingestion panel**: two drop zones, per-stage progress, count chips (also synonyms, result sets, call edges).
- **Search & explorer**: filters as in §4.7. Node cards show a **call tree** and *Related objects*.
  - **Language chips** (SQL / C# / Python) and the app object types; app node cards show the language, framework tags, parent and file.
  - Folder upload (`webkitdirectory`) for Batch 1.
- **Cascade view**:
  - sub-tabs **Cards | Graph | Vector map** (§11.3)
  - a blocker strip and an info strip
  - Hop 1 / Hop 2 / Hop 3+ columns; cards have a path-kind icon (schema ◆ / data ⇢ / call ↑ / app ‹›), a `C#` / `Py` language badge on app cards, impact, A/H, a severity badge and the path breadcrumb
  - hovering a breadcrumb shows alias bindings (`o → dbo.orders`, `CurrentStatus ← o.Status`)
- **Inspector**: the Batch 2 statement next to the candidate definition, with **alias-resolved reference lines highlighted** and a tooltip per line showing the binding. Below them:
  - the streamed `reason` and a **confidence meter**
  - `affected_lines` highlighted in a second colour
  - copyable `suggested_tsql_fix`
  - **syntax-aware highlighting** for SQL, C# and Python (a small built-in tokenizer: keywords, strings, comments; no library)
  - both `suggested_tsql_fix` and `suggested_app_fix` when present, each labelled with its language
  - a "context sliced" notice listing the kept line ranges when §9.4 applied
- **LLM status in the UI**:
  - header shows the Ollama status pill (ready / degraded / offline), with the resolved audit model + digest on hover
  - cards in the queue fill in live, highest priority first
  - while Ollama is offline, cards show a grey **Pending Ollama** badge over the heuristic badge
  - a **Resume audits** button appears when Ollama comes back (or audits resume automatically if `auto_resume`)

---

## 5. Cascade & blocker rules

### 5.1 Propagation (`cascade.py`)
BFS from the event target over provider→consumer edges.
- **Edges and their path kinds**:

  | Edge | path_kind |
  |---|---|
  | `reads`, `invokes`, `computes`, `produces`, `derives` into ocols | schema |
  | `derives` into **persisted** columns, then that column's `reads` | data |
  | `exec_by` (callee → caller) | call |
  | `app_maps_entity`, `app_reads`, `app_writes`, `app_calls_proc` → application node | app (§10.4) |
  | `fk` (constraint events) | schema |
  | `writes → fires`, `trigger_exec`, INSTEAD OF interception (trigger chains, §5.3), once the chain is in a trigger | data; **on by default** |
  | stale-data paths of a hard non-trigger program: readers of what it writes, and the triggers its writes no longer fire (the head of a `trigger_not_fired` chain) | data; only with `data_paths=true` |

  The data path runs through the writer: `[column, writer program, persisted column, reader]`. It is followed by default only for value-changing events (TYPE_CHANGE, NULLABILITY_TIGHTENED). For DROP/RENAME the values don't change, the writer just fails; that is the stale-data path. M5 interprets stale data as the readers of the **columns a hard program writes**, not of the whole table (otherwise every reader of `dbo.orders` would join b2_03).

- **Hop counting**: each program, computed column or constraint reached adds one hop. Ocols, persisted columns reached through `derives`, synonyms and structural steps add none. A node keeps its minimum hop plus all its paths.
- **Propagation mode per node**:
  - **object-level** when the node's severity is hard: every consumer of it is affected, including all callers through `exec_by`.
  - **column-precise** when soft: continue only along ocols, persisted columns and **contract surfaces** (result-set columns, output params, variables passed as args) that `derive` from an affected column.

  Hard events (DROP_*, RENAME_*) make every directly referencing node hard. A soft event (TYPE_CHANGE, NULLABILITY) can still make a node hard through `literal_type_conflict`, a positional count mismatch, and similar.
- **Output parameters and result sets of a hard proc** reach its callers with call semantics: they are only consumed when the call succeeds. A caller that reads `@LastStatus` from a hard callee inside TRY/CATCH is therefore soft (`caught_by_try`), not object-level hard.
- **Type contacts** (M5): lineage records every comparison and assignment of a column value (`Comparison{left, right, op}`): predicates, `UPDATE/MERGE SET`, `INSERT … VALUES`, `SELECT/SET @v = col`, and TVF arguments. The cascade checks them against the new type:
  - `literal_type_conflict`: a *direct* column whose type follows the source, compared with or assigned a literal that won't convert. Declared `#temp`/`@table` columns and variables keep their own types, so `IF @last = 'Shipped'` is not a conflict.
  - `param_type_conflict`: the column against a variable or parameter of another type family, or a shorter string. This includes EXEC, UDF and TVF arguments.
  - `implicit_conversion` / `precision_overflow_risk`: values written into catalog columns or declared locals of another family, or of a narrower type.
- **Call-chain direction**: impact flows **callee → caller only**. A caller's breakage never affects the procs it calls; `usp_writeauditentry` is asserted *not* to be in the radius. The one exception is a trigger's `trigger_exec` (§5.3). It reaches the callee as a *data* path and never makes the callee hard.
- **Application nodes** (§10.4):
  - Each application node reached adds one hop.
  - Application nodes are leaves: propagation never continues from them.
  - Their path keeps `upstream_kind` (`schema` | `data` | `call`) for the UI and the LLM facts.
  - App severity follows the table in §10.4.
  - SQL-node results are identical with and without application files.
- `impact(n) = max over paths Π(edge.weight) · decay^(hop-1) · (0.5 + 0.5·hits_hub(n))`. Defaults: decay 0.6, max_hops 4. A data path adds ×0.8.
- **Heuristic severity**:
  - **hard**:
    - an explicit ref on a hard event
    - a `literal_type_conflict`
    - a positional INSERT/INSERT…EXEC count mismatch
    - a `SELECT *` view or result set on DROP/RENAME
  - **soft**:
    - a type change through an alias, CTE or local relation
    - `param_type_conflict`, `implicit_conversion`, `precision_overflow_risk`
    - data paths
    - a hard callee inside TRY/CATCH
  - **soft + needs_review**: dynamic edges

### 5.2 Blocker pass (`blockers.py`, runs before BFS)
| Event | Blocked by |
|---|---|
| DROP_COLUMN | `schema_bound` dependents; DEFAULT/CHECK on the column; computed columns that use it; PK/UNIQUE/FK/INDEX (key or INCLUDE) containing it |
| TYPE_CHANGE / NULLABILITY_TIGHTENED | same as DROP_COLUMN |
| RENAME_COLUMN / RENAME_TABLE | `schema_bound` dependents only; constraints, indexes and computed columns auto-adjust and are listed as **info** |
| DROP_TABLE | `schema_bound` dependents, incoming FKs |
| DROP_CONSTRAINT (PK/UNIQUE) | FKs referencing the key columns (added in M5) |
| DROP_OBJECT | `schema_bound` dependents (added in M5) |

Synonyms never block; they bind late. Each blocker is `{node_id, reason, remediation_hint}`. These behaviours are validated by the optional SQL Server oracle suite (§8.3-E).

### 5.3 Trigger cascades (`cascade.py`)
**Firing rule (op matching).** At every hop Spire looks at the actual write `op` of the program on the target table, not the event that fired the upstream trigger.
- An `INSERT` / `UPDATE` / `DELETE` write on table T fires each trigger on T whose `events` contain that op.
- `MERGE`, or an unresolved op, conservatively fires every trigger on T.
- An `UPDATE` reaches a trigger with an `update_columns` guard only if the written columns intersect it. A table-level write counts as intersecting.
- Direct recursion does not fire: a trigger writing its own parent table does not re-fire itself (`RECURSIVE_TRIGGERS` is OFF by default). An INSTEAD OF trigger writing its own table fires that table's AFTER triggers, not itself.

**When a chain step is taken.** Each step adds one hop.

| From node X | Step | Cause / severity |
|---|---|---|
| X derives affected values into a column of T (value events) | matching triggers on T | `trigger_data`: soft, data path `[…, X, column, trigger]` |
| X is hard, or X was reached by `trigger_not_fired` | matching triggers on T for each write of X | `trigger_not_fired`: soft, data, path `[…, X, table, trigger]` (the trigger no longer fires, so its own effects stop). **Chain head:** when X is a hard *non-trigger* program (not itself reached through a chain), this step is a stale-data path and needs `data_paths=true` (M18 decision, below) |
| X is a trigger that is hard, reached by `trigger_not_fired`, or passes an argument deriving from an affected value | `trigger_exec` → proc P | `invoked_by_trigger`: at most soft, data. P's own writes then follow the two rows above |
| X is an `INSTEAD_OF`/`BEFORE` trigger on T that is hard or not fired | `AFTER` triggers on T with overlapping events | `intercepted`: soft, flag `intercepted_by_instead_of`, path `[…, X, table:T, after_trigger]` |

Procs reached by `trigger_exec` never propagate callee → caller from that path. Their other callers are not reached.

**Timing semantics (flags; no new hops in v1).**
- **AFTER**, hard: flag `rolls_back_writer`. The base DML runs first; a failure in the trigger, unless it is inside TRY/CATCH in the writer, rolls back the writer's whole transaction. Evidence lists the writers of `parent_table` whose op matches. They are shown in the card and given as an LLM fact, but not added as hops.
- **INSTEAD_OF / BEFORE**, hard: flag `dml_intercepted`. The trigger replaces the DML, so no row reaches the table or its AFTER triggers. Downstream AFTER triggers are reached by the `intercepted` rule above.
- Triggers never become **blockers**: they don't stop DDL. Timing is reported through flags and the node's `trigger` block.

**Cycle / recursion guard.**
- Chain steps keep a visited set of `(trigger_id, firing_op)`, so each pair is expanded once and the minimum hop wins.
- A step whose target is already on the current path records a cycle. `BlastRadius` gets `cycle_detected: bool` and `cycles: [[node ids]]`, and both appear in `/blast-radius` and `graph-view`. Triggers in a cycle get the flag `recursive_trigger_chain`. SQL Server stops nesting at 32 levels; the reason text notes this.

**Invariants.**
- The 9 existing `b2_*` events (Batch 1 has a single trigger) keep their hand-authored hops, severities and paths.
- If enabling chains by default changes any of them, implementation stops and reports it. The expected files are not edited.
- **M18 outcome.** Fully default chains moved 2 of the 9: `b2_01[0]` and `b2_04[1]` each gained `trg_orders_statusaudit` (soft, hop 4 / hop 3), because `usp_runnightlyorderetl` turns hard and runs `UPDATE Orders SET Status`. User decision: **chains start at triggers.** A hard non-trigger writer → its triggers stays a stale-data path behind `data_paths` (as the old `writes → fires` step was). Every step from a trigger, or from a proc a stopped trigger invokes, is on by default. An INSTEAD OF / BEFORE trigger's writes to its own table reach the AFTER triggers only through `intercepted`.
- App-code results are unchanged.

---

## 6. Edge-case strategy
| Case | Handling |
|---|---|
| `GO` | Line state machine aware of strings and comments; `GO n`; file-absolute lines |
| sqlglot gaps | `error_level=IGNORE`, then per-statement re-parse, then regex fallback (`unresolved`, weight 0.3, `warning`). The `TestSqlglotContract` spike pins the version |
| Bracketed / 2- / 3- / 4-part names | AST parts → canonical; current-db check for 3-part; 4-part external |
| Table/subquery/CTE/APPLY aliases, shadowing, correlation | Scoped Symbol Table (§3.2) |
| `UPDATE/DELETE alias … FROM`, MERGE, OUTPUT, updatable CTE | §3.2 rule 6; a write to the base column, never an alias node |
| Synonyms (local / remote) | Rewrite to the target / external + `unresolved_refs` |
| `SELECT *` / `t.*` | Per-column wildcard edges (0.6); ocol / result-set expansion; `rs_wildcard` |
| Positional `INSERT … SELECT` / `INSERT … EXEC` | Ordinal mapping; count check; `ADD_COLUMN`/`DROP_COLUMN` shape-change hard rule |
| Nested EXEC forms, `@rc =`, OUTPUT, 3-part, via synonym, `EXEC @procName` | §3.4 |
| `#temp` / `@tbl` / `@Result` / inherited `#temp` / `##global` | §3.5 |
| Dynamic SQL | Assembly + placeholder parse + literal scan + LLM routing (§3.5) |
| `sp_rename` | Positional/named args, `N'…'`, brackets, objtype |
| UDF shapes, SCHEMABINDING, computed, constraints, triggers | §3.3, §3.5, §5.2 |
| CREATE OR ALTER in Batch 1; CLR; linked servers | Last definition wins (warning); `unresolved_refs` |
| Batch 2 target missing | `resolved=false`, greyed |

---

## 7. Milestones & progress tracker

| # | Build | Tests (pytest; unit unless marked) |
|---|---|---|
| **M0** Env, config & preflight | `pyproject.toml`, skeleton, `.gitignore`. **Config layer**: `spire/config.py`, `config/ollama.yaml`, `.env.example`. **Preflight**: `llm/ollama_client.py` (tags/show/ps/pull/version/embed/chat basics), `llm/payloads.py`, `llm/preflight.py`, `scripts/setup_env.py`. Native Ollama install + `--pull-models --warmup`. **sqlglot spike** | `test_tsql_parser.py::TestSqlglotContract`; `test_ollama_config.py` groups A (settings/payloads) and D (preflight/setup_env); manual: `python -m scripts.setup_env --pull-models --warmup` exits 0 |
| **M1** Batching & identifiers | `batching.py`, `identifiers.py`, `flags.py` | parser groups A–B |
| **M2** Catalog + Scoped Symbol Table | `catalog.py`, `rewrite.py`, `symbols.py`, `lineage.py` (SELECT/DML/MERGE/OUTPUT, CTE/derived/APPLY, synonyms) | parser groups C–E; golden `expected/batch1_catalog.json` |
| **M3** Program lineage | `functions.py`, `procedures.py`, `local_relations.py`, `dynamic_sql.py`, `batch1_loader.py` | parser groups F–L |
| **M4** Graph + ranking | `graph/model.py`, `builder.py`, `ranking.py`, `projection.py`, `snapshot.py` | cascade groups A–B |
| **M5** Batch 2 + blockers + cascade + CLI | `batch2_extractor.py`, `blockers.py`, `cascade.py`, `__main__.py` | parser group M; cascade groups C–H (data-driven `expected/b2_*.json`) |
| **M6** Qdrant | `embedder.py`, `qdrant_store.py`, `vector/fake.py` | hybrid groups A–B |
| **M7** Ollama auditor | `schema.py`, `budget.py`, `slicer.py`, `prompts.py`, `stream_extract.py`, `queue.py`, `auditor.py`, `llm/fake.py` | `test_ollama_config.py` groups B (slicer) and C (AuditVerdict, failures, queue); hybrid groups C–D |
| **M8** FastAPI | `api/*`, lifespan preflight + health poller + resume (§9.6–9.7) | api_ui group A; `test_ollama_config.py` group E (degraded mode) |
| **M9** Web UI | `static/*` | api_ui groups B–C + manual checklist |
| **M10** Docs | README/CLAUDE.md; prototype archived | fresh-clone walkthrough |
| **M11** App-code scanners | `code/*`; pinned `tree-sitter==0.27.0`, `tree-sitter-c-sharp==0.24.0`; `code` settings section | app groups A–E (§10.7) |
| **M12** App graph + cascade + HITS | `model.py` app kinds/edges, `builder.py`, `cascade.py` app rules (§10.4), `ranking.py` container closure, CLI lists app nodes | app groups F–H; all existing suites unchanged |
| **M13** Qdrant + cross-language LLM | payload/indexes (§4.5); `prompts.py` app template + facts; `slicer.py` app statements; `AuditVerdict.suggested_app_fix`; `PROMPT_VERSION` `audit-v2` | app group I; 3 app `audit_cases` (mock + `live`) |
| **M14** App API, UI & docs | ingest/search/counts, language chips, `C#`/`Py` badges, syntax highlighting, folder picker; README / CLAUDE.md | api_ui additions; E2E step 9 |
| **M15** Graph-view & vector-map API | `api/graph_view.py` (payload + Mermaid), `vector/projection.py` (PCA, k-means, coupling), routes, `vector_map` settings | api_ui groups D–E (§11.4) |
| **M16** Graph & vector UI | `static/vendor/` (Cytoscape.js + MANIFEST), Cards / Graph / Vector map tabs, layouts, encodings, filters, inspector sync, PNG/Mermaid export | api_ui group B additions; E2E steps 10–11; manual checklist |
| **M17** Trigger timing + graph | `catalog.py` timing/`events`/`FOR`/`BEFORE` warning, update guard (`segments.py`/`lineage.py`), `builder.py` `fires` attrs + `trigger_exec`, `model.py` edge kind, `ranking.py` ignores `trigger_exec`; hand edit of `batch1_catalog.json` (`trigger_events` → `events`, `+timing: AFTER`) | trigger groups A–B (§8.3-I); parser suite unchanged otherwise |
| **M18** Trigger cascade | `cascade.py` §5.3 rules, cycle guard, `BlastRadius.cycle_detected`/`cycles`, flags; `tests/fixtures/triggers/**`, `expected/trg_b2_*.json` (§8.5) | trigger groups C–F; all 9 `b2_*` + app suites unchanged |
| **M19** Trigger surfacing | `graph_view.py` (`fires`/`trigger_exec`/interception labels, Mermaid), node `trigger` block in the API, timing badge + cycle banner in the UI, Qdrant payload `trigger_timing`/`trigger_events`/`parent_table`, LLM trigger facts (`PROMPT_VERSION` → `audit-v3`) | trigger group G; api_ui additions; E2E step 12 |

- [x] M0 · [x] M1 · [x] M2 · [x] M3 · [x] M4 · [x] M5 · [x] M6 · [x] M7 · [x] M8 · [x] M9 · [x] M10 · [x] M11 · [x] M12 · [x] M13 · [x] M14 · [x] M15 · [x] M16 · [x] M17 · [x] M18 · [ ] M19

**Notes / decisions log**: moved to [`claud_processing_notes.md`](claud_processing_notes.md).

---

## 8. Test Strategy & T-SQL Fixture Suite

### 8.0 Layers, markers & commands
| Layer | Marker | Needs | Run |
|---|---|---|---|
| Parser / lineage / graph / cascade / **app-code scanners** / prompts / Ollama config, slicer and failure handling (respx) / API (fakes) / static UI | *(default)* | nothing | `pytest` |
| Qdrant container | `integration` | `qdrant-local` running (or `docker compose up -d qdrant`) | `pytest -m integration` |
| Ollama model | `live` | native Ollama + `qwen3:8b` + `nomic-embed-text` (`python -m scripts.setup_env --pull-models`) | `pytest -m live` |
| Browser E2E | `e2e` | `playwright install chromium` | `pytest -m e2e` |
| SQL Server ground truth (optional) | `sqlserver` | `docker compose --profile mssql up -d` | `pytest -m sqlserver` |
| Mermaid CLI cross-check (optional) | `mermaid` | `mmdc` on PATH | `pytest -m mermaid` |

- `addopts = -m "not integration and not live and not e2e and not sqlserver and not mermaid"`. Marked tests skip when their service is unreachable.
- Single test: `pytest "tests/test_cascade_engine.py::test_scenario_hops[b2_06]" -q`.
- **Expected JSON is hand-authored from the tables below *before* implementation (test-first)**. Only `hits_scores.json` is generated (`pytest --update-golden`, then the diff is reviewed).

### 8.1 Batch 1 fixtures — `tests/fixtures/batch1/`

**`01_tables.sql`**
```sql
CREATE DATABASE SpireSales;
GO
USE SpireSales;
GO
CREATE TABLE dbo.Customers (
    CustomerId   INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_Customers PRIMARY KEY,
    CustomerCode VARCHAR(20)   NOT NULL,
    FullName     NVARCHAR(100) NOT NULL,
    Email        VARCHAR(200)  NULL,
    LoyaltyTier  TINYINT       NOT NULL CONSTRAINT DF_Customers_LoyaltyTier DEFAULT (0),
    CreatedAt    DATETIME2(0)  NOT NULL CONSTRAINT DF_Customers_CreatedAt DEFAULT (SYSUTCDATETIME())
);
GO
CREATE TABLE [dbo].[Orders] (
    [OrderId]    INT IDENTITY(1,1) NOT NULL CONSTRAINT [PK_Orders] PRIMARY KEY,
    [CustomerId] INT           NOT NULL,
    [OrderDate]  DATETIME2(0)  NOT NULL CONSTRAINT [DF_Orders_OrderDate] DEFAULT (SYSUTCDATETIME()),
    [Status]     VARCHAR(20)   NOT NULL CONSTRAINT [DF_Orders_Status] DEFAULT ('Open'),
    [SubTotal]   DECIMAL(12,2) NOT NULL CONSTRAINT [DF_Orders_SubTotal] DEFAULT (0),
    CONSTRAINT [FK_Orders_Customers] FOREIGN KEY ([CustomerId]) REFERENCES [dbo].[Customers]([CustomerId])
);
GO
CREATE TABLE OrderItems (                       -- schema omitted -> dbo
    OrderItemId INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    OrderId     INT NOT NULL REFERENCES dbo.Orders(OrderId),   -- unnamed inline FK
    Sku         VARCHAR(40)   NOT NULL,
    Quantity    INT           NOT NULL CONSTRAINT CK_OrderItems_Qty CHECK (Quantity > 0),
    UnitPrice   DECIMAL(12,2) NOT NULL
);
GO
CREATE TABLE SpireSales.dbo.AuditLog (          -- 3-part name, local db
    AuditId    BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    EntityName SYSNAME       NOT NULL,
    EntityId   INT           NOT NULL,
    ChangeNote NVARCHAR(400) NULL,
    LoggedAt   DATETIME2(0)  NOT NULL DEFAULT (SYSUTCDATETIME())  -- unnamed default
);
GO
CREATE TABLE dbo.Shipments (
    ShipmentId INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_Shipments PRIMARY KEY,
    OrderId    INT NOT NULL CONSTRAINT FK_Shipments_Orders REFERENCES dbo.Orders(OrderId),
    Carrier    VARCHAR(40)  NOT NULL,
    ShippedAt  DATETIME2(0) NULL
);
GO
CREATE TABLE dbo.OrderSummary (                 -- staging table between procs (data-flow)
    OrderId       INT NOT NULL CONSTRAINT PK_OrderSummary PRIMARY KEY,
    CustomerId    INT NOT NULL,
    CurrentStatus VARCHAR(20) NOT NULL,
    StatusRank    INT NOT NULL,
    SummarizedAt  DATETIME2(0) NOT NULL CONSTRAINT DF_OrderSummary_SummarizedAt DEFAULT (SYSUTCDATETIME())
);
GO
CREATE TABLE dbo.OrderArchive (                 -- target of positional INSERT ... SELECT *
    OrderId    INT NOT NULL CONSTRAINT PK_OrderArchive PRIMARY KEY,
    CustomerId INT NOT NULL,
    OrderDate  DATETIME2(0) NOT NULL,
    Status     VARCHAR(20) NOT NULL,
    SubTotal   DECIMAL(12,2) NOT NULL,
    NetAmount  DECIMAL(18,6) NULL
);
GO
/* this block comment contains
GO
and must not split the batch */
```

**`02_functions.sql`**: unchanged from the previous revision: `fn_GetCustomerTierDiscount` (scalar, SCHEMABINDING, reads `LoyaltyTier`), `ALTER TABLE dbo.Orders ADD NetAmount AS (SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(CustomerId)))`, `CK_Orders_DiscountCap` (CHECK calling the UDF), `fn_GetActiveOrdersByCustomer(@CustomerCode VARCHAR(20))` iTVF (`o.SubTotal AS OrderTotal`, `o.Status <> 'Closed'`), `fn_BuildOrderSummary(@FromDate)` mTVF (`@Result` INSERT + UPDATE…CROSS APPLY on `o2.Status`).
```sql
CREATE FUNCTION dbo.fn_GetCustomerTierDiscount (@CustomerId INT)
RETURNS DECIMAL(5,4)
WITH SCHEMABINDING
AS
BEGIN
    DECLARE @Tier TINYINT;
    SELECT @Tier = c.LoyaltyTier FROM dbo.Customers AS c WHERE c.CustomerId = @CustomerId;
    RETURN CASE @Tier WHEN 3 THEN 0.15 WHEN 2 THEN 0.10 WHEN 1 THEN 0.05 ELSE 0 END;
END;
GO
ALTER TABLE dbo.Orders ADD NetAmount AS (SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(CustomerId)));
GO
ALTER TABLE dbo.Orders ADD CONSTRAINT CK_Orders_DiscountCap
    CHECK (dbo.fn_GetCustomerTierDiscount(CustomerId) <= 0.25);
GO
CREATE FUNCTION [dbo].[fn_GetActiveOrdersByCustomer] (@CustomerCode VARCHAR(20))
RETURNS TABLE
AS
RETURN (
    SELECT o.OrderId, o.OrderDate, o.Status, o.SubTotal AS OrderTotal
    FROM dbo.Orders AS o
    JOIN dbo.Customers AS c ON c.CustomerId = o.CustomerId
    WHERE c.CustomerCode = @CustomerCode AND o.Status <> 'Closed'
);
GO
CREATE FUNCTION dbo.fn_BuildOrderSummary (@FromDate DATE)
RETURNS @Result TABLE (CustomerId INT PRIMARY KEY, OrderCount INT,
                       GrossTotal DECIMAL(18,2), LastStatus VARCHAR(20))
AS
BEGIN
    INSERT INTO @Result (CustomerId, OrderCount, GrossTotal)
    SELECT o.CustomerId, COUNT(DISTINCT o.OrderId), SUM(oi.Quantity * oi.UnitPrice)
    FROM dbo.Orders AS o
    JOIN dbo.OrderItems AS oi ON oi.OrderId = o.OrderId
    WHERE o.OrderDate >= @FromDate
    GROUP BY o.CustomerId;

    UPDATE r SET r.LastStatus = x.Status
    FROM @Result AS r
    CROSS APPLY (SELECT TOP (1) o2.Status FROM dbo.Orders AS o2
                 WHERE o2.CustomerId = r.CustomerId ORDER BY o2.OrderDate DESC) AS x;
    RETURN;
END;
GO
```

**`03_views.sql`**
```sql
CREATE VIEW dbo.vw_OrderFinancials
WITH SCHEMABINDING
AS
SELECT o.OrderId, o.CustomerId, o.OrderDate, o.SubTotal,
       dbo.fn_GetCustomerTierDiscount(o.CustomerId)                    AS DiscountRate,
       o.SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(o.CustomerId)) AS NetTotal
FROM dbo.Orders AS o;
GO
CREATE VIEW [dbo].[vw_CustomerDirectory]
AS
SELECT * FROM [dbo].[Customers];
GO
```

**`04_procedures.sql`**: `usp_RunNightlyOrderEtl` (CROSS APPLY iTVF, schemabound view, `#Staging`, `@Processed`, `UPDATE o … FROM`, mTVF → AuditLog) and `usp_SearchCustomers` (whitelisted `@SortColumn`, `sp_executesql`).
```sql
CREATE PROCEDURE dbo.usp_RunNightlyOrderEtl
    @Since DATE
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @Processed TABLE (OrderId INT, NetTotal DECIMAL(18,2));
    CREATE TABLE #Staging (CustomerId INT, CustomerCode VARCHAR(20), OrderId INT,
                           OrderTotal DECIMAL(12,2), DiscountRate DECIMAL(5,4));

    INSERT INTO #Staging (CustomerId, CustomerCode, OrderId, OrderTotal, DiscountRate)
    SELECT c.CustomerId, c.CustomerCode, f.OrderId, f.OrderTotal, v.DiscountRate
    FROM dbo.Customers AS c
    CROSS APPLY dbo.fn_GetActiveOrdersByCustomer(c.CustomerCode) AS f
    JOIN dbo.vw_OrderFinancials AS v ON v.OrderId = f.OrderId
    WHERE f.OrderDate >= @Since;

    INSERT INTO @Processed (OrderId, NetTotal)
    SELECT s.OrderId, s.OrderTotal * (1 - s.DiscountRate) FROM #Staging AS s;

    UPDATE o SET o.Status = 'Archived'
    FROM dbo.Orders AS o JOIN @Processed AS p ON p.OrderId = o.OrderId
    WHERE o.Status = 'Shipped';

    INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote)
    SELECT 'CustomerSummary', sm.CustomerId, CONCAT(sm.OrderCount, ' orders, last=', sm.LastStatus)
    FROM dbo.fn_BuildOrderSummary(@Since) AS sm;

    DROP TABLE #Staging;
END;
GO
CREATE PROCEDURE dbo.usp_SearchCustomers
    @NamePattern NVARCHAR(100),
    @SortColumn  SYSNAME = N'FullName'
AS
BEGIN
    IF @SortColumn NOT IN (N'FullName', N'Email', N'CreatedAt')
        THROW 50001, 'Invalid sort column', 1;
    DECLARE @sql NVARCHAR(MAX) =
        N'SELECT CustomerId, FullName, Email FROM dbo.Customers WHERE FullName LIKE @p ORDER BY '
        + QUOTENAME(@SortColumn) + N';';
    EXEC sp_executesql @sql, N'@p NVARCHAR(100)', @p = @NamePattern;
END;
GO
```

**`05_triggers_indexes.sql`**
```sql
CREATE TRIGGER dbo.trg_Orders_StatusAudit
ON dbo.Orders
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    IF UPDATE(Status)
    BEGIN
        INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote)
        SELECT N'Orders', i.OrderId, CONCAT(d.Status, N' -> ', i.Status)
        FROM inserted AS i
        JOIN deleted  AS d ON d.OrderId = i.OrderId
        WHERE ISNULL(d.Status, '') <> ISNULL(i.Status, '');
    END
END;
GO
CREATE NONCLUSTERED INDEX IX_Orders_CustomerId_OrderDate ON dbo.Orders (CustomerId, OrderDate) INCLUDE (Status);
GO
```

**`06_procedure_chains.sql`** (new: call chain, `#TempOrders` staging, UPDATE-alias, synonym + multi-level CTE, result-set contracts)
```sql
CREATE SYNONYM dbo.syn_Orders FOR SpireSales.dbo.Orders;          -- local -> resolves to dbo.orders
GO
CREATE SYNONYM dbo.syn_RemoteOrders FOR RemoteDB.dbo.Orders;      -- external -> unresolved
GO
CREATE PROCEDURE dbo.usp_WriteAuditEntry                           -- leaf callee
    @EntityName SYSNAME, @EntityId INT, @Note NVARCHAR(400)
AS
BEGIN
    INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote) VALUES (@EntityName, @EntityId, @Note);
END;
GO
CREATE PROCEDURE dbo.usp_GetOrdersByStatus                         -- result-set provider
    @Status VARCHAR(20)
AS
BEGIN
    SELECT o.OrderId, o.CustomerId, o.Status, o.SubTotal
    FROM dbo.Orders AS o
    WHERE o.Status = @Status;
END;
GO
CREATE PROCEDURE dbo.usp_ProcessOrderBatch                         -- middle of the chain
    @Status         VARCHAR(20),
    @LastStatus     VARCHAR(20) OUTPUT,
    @ProcessedCount INT         OUTPUT
AS
BEGIN
    SET NOCOUNT ON;
    CREATE TABLE #Batch (OrderId INT, CustomerId INT, Status VARCHAR(20), SubTotal DECIMAL(12,2));
    INSERT INTO #Batch EXEC dbo.usp_GetOrdersByStatus @Status = @Status;      -- positional result-set contract

    SELECT o.OrderId, o.CustomerId, o.Status, s.ShippedAt                     -- table aliases, AS optional
    INTO #TempOrders
    FROM #Batch AS b
    INNER JOIN dbo.Orders AS o ON o.OrderId = b.OrderId
    LEFT JOIN dbo.Shipments s ON s.OrderId = o.OrderId;

    INSERT INTO dbo.OrderSummary (OrderId, CustomerId, CurrentStatus, StatusRank)   -- temp -> persisted
    SELECT t.OrderId, t.CustomerId, t.Status, 1
    FROM #TempOrders AS t;

    UPDATE o SET o.Status = 'Shipped'                                          -- T-SQL UPDATE alias form
    FROM dbo.Orders o
    JOIN dbo.Shipments s ON s.OrderId = o.OrderId
    WHERE s.ShippedAt IS NOT NULL AND o.Status = @Status;

    SET @ProcessedCount = (SELECT COUNT(*) FROM #TempOrders);
    SELECT TOP (1) @LastStatus = t.Status FROM #TempOrders AS t ORDER BY t.OrderId DESC;   -- OUTPUT param lineage

    DECLARE @note NVARCHAR(400) = CONCAT(N'Processed status ', @Status);
    EXEC dbo.usp_WriteAuditEntry @EntityName = N'OrderBatch', @EntityId = @ProcessedCount, @Note = @note;
END;
GO
CREATE PROCEDURE dbo.usp_RefreshStatusRanking                      -- synonym + 2-level CTE column aliases
AS
BEGIN
    SET NOCOUNT ON;
    WITH RankedOrders AS (
        SELECT o.OrderId, o.CustomerId, o.Status AS CurrentStatus,
               ROW_NUMBER() OVER (PARTITION BY o.CustomerId ORDER BY o.OrderDate DESC) AS rn
        FROM dbo.syn_Orders AS o
    ),
    LatestStatus AS (
        SELECT r.OrderId, r.CustomerId, r.CurrentStatus, r.rn AS StatusRank
        FROM RankedOrders AS r
        WHERE r.rn <= 3
    )
    UPDATE os
    SET os.CurrentStatus = ls.CurrentStatus,
        os.StatusRank    = ls.StatusRank
    FROM dbo.OrderSummary AS os
    INNER JOIN LatestStatus ls ON ls.OrderId = os.OrderId
    WHERE ls.CurrentStatus <> 'Closed';
END;
GO
CREATE PROCEDURE dbo.usp_GetCustomerStatusReport                   -- reads the staging table (data-flow "Proc B")
    @CustomerId INT
AS
BEGIN
    SELECT c.FullName, sub.CurrentStatus, sub.StatusRank, ship.LastShippedAt
    FROM dbo.Customers AS c
    INNER JOIN (
        SELECT os.CustomerId, os.CurrentStatus, os.StatusRank
        FROM dbo.OrderSummary AS os
        WHERE os.StatusRank = 1
    ) AS sub ON sub.CustomerId = c.CustomerId
    OUTER APPLY (
        SELECT MAX(s.ShippedAt) AS LastShippedAt
        FROM dbo.Shipments AS s
        JOIN dbo.Orders AS o2 ON o2.OrderId = s.OrderId
        WHERE o2.CustomerId = c.CustomerId                         -- correlated outer alias
    ) AS ship
    WHERE c.CustomerId = @CustomerId;
END;
GO
CREATE PROCEDURE dbo.usp_RunNightlyBatch                           -- top of the chain
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @last VARCHAR(20), @cnt INT, @rc INT;
    BEGIN TRY
        EXEC @rc = dbo.usp_ProcessOrderBatch @Status = 'Open', @LastStatus = @last OUTPUT, @ProcessedCount = @cnt OUTPUT;
        EXECUTE SpireSales.dbo.usp_RefreshStatusRanking;
        IF @last = 'Shipped'
            EXEC dbo.usp_WriteAuditEntry N'NightlyBatch', @cnt, N'last order shipped';   -- positional args
    END TRY
    BEGIN CATCH
        DECLARE @err NVARCHAR(400) = ERROR_MESSAGE();
        EXEC dbo.usp_WriteAuditEntry N'NightlyBatch', -1, @err;
    END CATCH
END;
GO
CREATE PROCEDURE dbo.usp_ListCustomerDirectory                     -- wildcard result set over SELECT * view
AS
    SELECT * FROM dbo.vw_CustomerDirectory;
GO
CREATE PROCEDURE dbo.usp_ArchiveClosedOrders                       -- positional contracts
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.OrderArchive                                   -- no column list
    SELECT * FROM dbo.Orders WHERE Status = 'Closed';
    DECLARE @n INT = @@ROWCOUNT;

    CREATE TABLE #Dir (CustomerId INT, CustomerCode VARCHAR(20), FullName NVARCHAR(100),
                       Email VARCHAR(200), LoyaltyTier TINYINT, CreatedAt DATETIME2(0));
    INSERT INTO #Dir EXEC dbo.usp_ListCustomerDirectory;           -- positional result-set contract
    EXEC dbo.usp_WriteAuditEntry N'Archive', @n, N'archived closed orders';
END;
GO
```

**Golden Batch 1 expectations (`expected/batch1_catalog.json`)**
- **Tables (7):** customers, orders, orderitems, auditlog, shipments, ordersummary, orderarchive.
- **Columns (37):** 6 + 6 (incl. computed `netamount`) + 5 + 5 + 4 + 5 + 6.
- **Constraints (20):** PK 7 (2 `$auto`), FK 3 (1 `$auto`), DEFAULT 7 (1 `$auto`), CHECK 2, INDEX 1.
- **Synonyms (2):** `syn_orders` → `table:dbo.orders` (resolved); `syn_remoteorders` → external `remotedb.dbo.orders` (unresolved).
- **Programs:** functions 3 (scalar / inline_tvf / multi_tvf), views 2, triggers 1, **procs 10**.
- **Ocols (36):**
  - view/TVF 20
  - result sets 14:
    - `usp_getordersbystatus.rs1` 4
    - `usp_listcustomerdirectory.rs1` 6, wildcard
    - `usp_getcustomerstatusreport.rs1` 4
  - output params 2: `usp_processorderbatch.@laststatus`, `@processedcount`; the dynamic search proc has no static rs
- **`exec_by` edges (7 distinct pairs, 8 call sites):**
  - writeaudit→processorderbatch
  - writeaudit→runnightlybatch (2 call sites, `in_try_catch` true for both)
  - writeaudit→archiveclosedorders
  - getordersbystatus→processorderbatch (`insert_exec_target` `#batch`)
  - processorderbatch→runnightlybatch
  - refreshstatusranking→runnightlybatch (3-part)
  - listcustomerdirectory→archiveclosedorders (insert_exec)

  That makes 8 call sites in total, including the repeated pair. (Corrected in M3: the earlier text said 6 pairs / 7 bindings.)
- **Data-flow `derives` into persisted columns:**
  - `orders.status → ordersummary.currentstatus` (by processorderbatch via `#temporders`, and by refreshstatusranking via CTEs)
  - `orders.orderid → ordersummary.orderid`
  - `orders.customerid → ordersummary.customerid`
  - positional `orders.* → orderarchive.*` (6)
- **Flags:**
  - select_star {vw_customerdirectory, usp_listcustomerdirectory, usp_archiveclosedorders}
  - dynamic {usp_searchcustomers}
  - temp {usp_runnightlyorderetl, usp_processorderbatch, usp_archiveclosedorders}
  - table-var {usp_runnightlyorderetl}
  - schemabound {fn_getcustomertierdiscount, vw_orderfinancials}
  - insert_exec {usp_processorderbatch, usp_archiveclosedorders}
  - positional_insert {usp_archiveclosedorders}
  - synonyms {usp_refreshstatusranking}
  - try_catch {usp_runnightlybatch}
- **No phantom nodes**: no node named `o`, `o2`, `s`, `b`, `t`, `os`, `ls`, `r`, `sub`, `ship`, `rankedorders`, `lateststatus`, `#temporders`, `#batch`, `#dir`, `#staging`, `@processed`, `@result`.

### 8.2 Batch 2 fixtures — `tests/fixtures/batch2/` with expected outcomes (`expected/b2_*.json`)
`00_full_migration.sql` concatenates 01–06 (**9 events**) for the API and UI tests. Hop tables list the minimum hop. *(h)* = hard and *(s)* = soft heuristic; the path kind is schema unless marked.

**`01_drop_loyaltytier.sql`**: `ALTER TABLE dbo.Customers DROP COLUMN LoyaltyTier;`
- **Blockers:** `fn_getcustomertierdiscount` (SCHEMABINDING), `df_customers_loyaltytier` (DEFAULT)
- **Hop 1:** `fn_getcustomertierdiscount` (h), `vw_customerdirectory` (h, wildcard → `sp_refreshview`), `usp_searchcustomers` (s, needs_review)
- **Hop 2:** `vw_orderfinancials`, `orders.netamount` (computed), `ck_orders_discountcap`, `usp_listcustomerdirectory` (h, `result_set_shape_change`)
- **Hop 3:** `usp_runnightlyorderetl` (path **Column → Scalar UDF → View → Proc**), `usp_archiveclosedorders` (h: INSERT…EXEC column count 6→5, and `SELECT * FROM dbo.Orders` now includes a broken computed column)
- **Precision:** ETL is not Hop 1; `usp_getcustomerstatusreport` is not in the radius
- **LLM golden:** `usp_searchcustomers` → FALSE_POSITIVE

**`02_customercode_to_int.sql`**: `ALTER TABLE dbo.Customers ALTER COLUMN CustomerCode INT NOT NULL;`
- **Blockers:** none
- **Flags:** `family_change`, `data_conversion_risk`
- **Hop 1:** `fn_getactiveordersbycustomer` (s, `param_type_conflict` @CustomerCode), `usp_runnightlyorderetl` (s, `apply_arg` + `#Staging.CustomerCode`), `vw_customerdirectory` (s), `usp_searchcustomers` (s, needs_review)
- **Hop 2:** `usp_listcustomerdirectory` (s, `result_set_type_change`)
- **Hop 3:** `usp_archiveclosedorders` (s, INSERT…EXEC into `#Dir.CustomerCode VARCHAR(20)`, `implicit_conversion`)
- **Forbidden:** anything reached only through iTVF output columns (CustomerCode is predicate-only there)
- **LLM golden:** `fn_getactiveordersbycustomer` → SOFT_IMPACT

**`03_rename_status.sql`**: `EXEC sp_rename N'[dbo].[Orders].[Status]', N'OrderStatus', N'COLUMN';`
- **Blockers:** none
- **Info:** `df_orders_status`, `ix_orders_customerid_orderdate`
- **Hop 1 (all h):** `trg_orders_statusaudit`, `usp_runnightlyorderetl`, `fn_getactiveordersbycustomer`, `fn_buildordersummary`, `usp_getordersbystatus`, `usp_processorderbatch` (alias `o.Status`, `UPDATE o`), `usp_refreshstatusranking` (via synonym), `usp_archiveclosedorders` (`WHERE Status`)
- **Hop 2:** `usp_runnightlybatch` (**call**, from processorderbatch + refreshstatusranking; s because of `caught_by_try`)
- **Forbidden:** `usp_writeauditentry`
- **With `data_paths=true`:** adds `usp_getcustomerstatusreport` (data, hop 2)
- **LLM golden:** `trg_orders_statusaudit` → HARD_BREAK

**`04_schemabound_lock.sql`**: 2 events
```sql
ALTER TABLE dbo.Orders ALTER COLUMN SubTotal DECIMAL(18,2) NOT NULL;
GO
ALTER TABLE dbo.Orders DROP COLUMN OrderDate;
GO
```

*TYPE_CHANGE SubTotal (widening):*
- **Blockers:** `vw_orderfinancials` (SCHEMABINDING), `orders.netamount` (COMPUTED_COLUMN), `df_orders_subtotal` (DEFAULT)
- **Hop 1:** `vw_orderfinancials`, `fn_getactiveordersbycustomer`, `orders.netamount`, `usp_getordersbystatus` (rs type change), `usp_archiveclosedorders` (s, positional into `OrderArchive.SubTotal DECIMAL(12,2)`, `precision_overflow_risk`)
- **Hop 2:** `usp_runnightlyorderetl` via `fn → ocol ordertotal` (`precision_overflow_risk`), `usp_processorderbatch` via `rs1.subtotal → #Batch.SubTotal` (`precision_overflow_risk`)
- **Forbidden:** ETL via `vw_orderfinancials`; `usp_runnightlybatch` (no contract surface of processorderbatch derives from SubTotal)

*DROP_COLUMN OrderDate:*
- **Blockers:** `vw_orderfinancials` (SCHEMABINDING), `df_orders_orderdate` (DEFAULT), `ix_orders_customerid_orderdate` (INDEX)
- **Hop 1:** `vw_orderfinancials`, `fn_getactiveordersbycustomer`, `fn_buildordersummary`, `usp_refreshstatusranking` (h, synonym, ROW_NUMBER ORDER BY), `usp_archiveclosedorders` (h, positional count mismatch)
- **Hop 2:** `usp_runnightlyorderetl`, `usp_runnightlybatch` (call)

**`05_misc.sql`**: NULLABILITY_TIGHTENED `Email`; DROP_CONSTRAINT `FK_Orders_Customers`; OBJECT_REDEFINED `usp_SearchCustomers`
```sql
ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(200) NOT NULL;
GO
ALTER TABLE dbo.Orders DROP CONSTRAINT FK_Orders_Customers;
GO
ALTER PROCEDURE dbo.usp_SearchCustomers @NamePattern NVARCHAR(100) AS
    SELECT CustomerId, FullName, Email, CreatedAt FROM dbo.Customers WHERE FullName LIKE @NamePattern;
GO
```
- **Email:**
  - Hop 1: `usp_searchcustomers`, `vw_customerdirectory`
  - Hop 2: `usp_listcustomerdirectory`
  - Hop 3: `usp_archiveclosedorders`
  - event flag: `data_validation_required`
- **FK drop:** Hop 1 is `fn_getactiveordersbycustomer` and `usp_getcustomerstatusreport` (both join on the FK columns).
- **Redefinition diff:**
  - reads: +`customers.createdat`
  - flags: −`has_dynamic_sql`
  - signature: −`@SortColumn`
  - result set: new static rs1 (4 columns)

**`06_status_to_int.sql`** (new scenario requested)
```sql
ALTER TABLE dbo.Orders ALTER COLUMN Status INT;
GO
```
- **Event:** `TYPE_CHANGE column:dbo.orders.status` varchar(20)→int, flags `family_change`, `data_conversion_risk`, `implicit_nullability_change` (NOT NULL → NULL because nullability is omitted).
- **Blockers:** `df_orders_status` (DEFAULT_CONSTRAINT), `ix_orders_customerid_orderdate` (INDEX, INCLUDE column).

| Hop | Object | Resolved through | Expected heuristic / flags |
|---|---|---|---|
| 1 | `usp_processorderbatch` | table alias `o.Status` (SELECT INTO, JOIN predicate), **`UPDATE o SET o.Status = 'Shipped'`** write edge | h · `literal_type_conflict` ('Shipped'), `param_type_conflict` (@Status VARCHAR(20)) |
| 1 | `usp_refreshstatusranking` | synonym `dbo.syn_Orders` → `o.Status AS CurrentStatus` → CTE `RankedOrders` → CTE `LatestStatus` → `WHERE ls.CurrentStatus <> 'Closed'` | h · `literal_type_conflict` through a 2-level CTE alias chain; write into `ordersummary.currentstatus` VARCHAR(20) (`implicit_conversion`) |
| 1 | `usp_getordersbystatus` | `o.Status = @Status`, projection → `rs1.status` | s · `param_type_conflict`, `result_set_type_change` |
| 1 | `usp_runnightlyorderetl` | `UPDATE o SET o.Status = 'Archived' … WHERE o.Status = 'Shipped'` | h · `literal_type_conflict` |
| 1 | `fn_getactiveordersbycustomer` | `o.Status <> 'Closed'` | h · `literal_type_conflict` |
| 1 | `fn_buildordersummary` | `o2.Status` → `@Result.LastStatus` VARCHAR(20) | s · `implicit_conversion` |
| 1 | `trg_orders_statusaudit` | `inserted`/`deleted` `.Status`, `UPDATE(Status)` | s · `implicit_conversion` (`ISNULL(d.Status,'')`) |
| 1 | `usp_archiveclosedorders` | `WHERE Status = 'Closed'`; positional → `OrderArchive.Status` | h · `literal_type_conflict` |
| 2 | `usp_getcustomerstatusreport` | **data**: `orders.status → #TempOrders.Status → ordersummary.currentstatus → sub.CurrentStatus` (derived table) | s · data path |
| 2 | `usp_runnightlybatch` | **call**: `exec_by` from hard callees `usp_processorderbatch` and `usp_refreshstatusranking`, plus `@LastStatus OUTPUT → @last` | s · `caught_by_try` |

- **Required paths:**
  - `[column:dbo.orders.status, proc:dbo.usp_processorderbatch, column:dbo.ordersummary.currentstatus, proc:dbo.usp_getcustomerstatusreport]` (path_kind data)
  - `[column:dbo.orders.status, proc:dbo.usp_processorderbatch, proc:dbo.usp_runnightlybatch]` (path_kind call)
  - `[column:dbo.orders.status, proc:dbo.usp_getordersbystatus, ocol:…rs1.status, proc:dbo.usp_processorderbatch]` (an extra path for a node already at hop 1)
- **Forbidden:** `usp_writeauditentry` (callee only), `vw_orderfinancials`, `vw_customerdirectory`, `usp_listcustomerdirectory`, and every phantom alias node.
- **LLM golden:**
  - `usp_refreshstatusranking` → HARD_BREAK, `LINES` ∋ the `WHERE ls.CurrentStatus <> 'Closed'` line
  - `usp_runnightlybatch` → SOFT_IMPACT
  - `usp_getcustomerstatusreport` → SOFT_IMPACT

**`audit_cases/*.json`** (`{event_file, event_index, candidate_node, expected_severity, expected_line_contains, canned_response}`; `canned_response` is a valid `AuditVerdict` JSON used by mock tests):
- `hard_trigger_rename`
- `soft_itvf_type_change`
- `fp_dynamic_search`
- `hard_cte_alias_type_change`
- `soft_caller_try_catch`
- `soft_data_path_report`

### 8.3 Test suites

**A. `test_tsql_parser.py`**
- **A TestSqlglotContract:** the pinned AST shapes for the UDF shapes, APPLY, SCHEMABINDING, computed columns, ALTER COLUMN, sp_rename, `EXEC @rc =`, `INSERT … EXEC`, `CREATE SYNONYM`, `UPDATE alias FROM`, MERGE, multi-CTE.
- **B TestGoSplitting / TestIdentifiers:** as before, plus the current-db 3-part rule (`SpireSales.dbo.X` local, `RemoteDB.dbo.X` external).
- **C TestCatalog:** the golden Batch 1 counts; the effective DDL; `$auto` ids; a shuffled file order gives the same catalog.
- **D TestScopedAliasResolution** (parametrized: object, line text, ref, expected binding):
  - `o.Status` (processorderbatch) → `column:dbo.orders.status`
  - `s.ShippedAt` (alias without `AS`) → `dbo.shipments.shippedat`
  - `UPDATE o SET o.Status` → `writes` with op `update` on `dbo.orders.status`
  - `ls.CurrentStatus` → derives `{dbo.orders.status}` through 2 CTE levels
  - `sub.CurrentStatus` → `dbo.ordersummary.currentstatus`
  - `ship.LastShippedAt` → aggregate of `dbo.shipments.shippedat`
  - correlated `c.CustomerId` inside OUTER APPLY → outer `dbo.customers.customerid`
  - `f.OrderTotal` → iTVF ocol → `dbo.orders.subtotal`
  - `r.LastStatus` (mTVF UPDATE) → `dbo.orders.status`
  - inline strings:
    - ambiguous unqualified column → 2 weak edges + warning
    - `ORDER BY` select alias
    - `WITH X (a,b) AS` column list
    - recursive CTE
    - updatable CTE write-through
    - `MERGE tgt USING src`
    - `OUTPUT inserted.Status INTO dbo.AuditLog`
    - `DELETE o FROM dbo.Orders o`
    - alias shadowing in a nested subquery
    - bare table name as qualifier (`Orders.Status`)
  - **`test_no_phantom_nodes`**: graph node ids ⊆ pass-1 catalog ids; none equals an alias, CTE or local name from §8.1.
- **E TestSynonyms:**
  - `syn_orders` refs bind to `dbo.orders.*` with `via_synonym`
  - `syn_remoteorders` → `unresolved_refs` (external)
  - EXEC through a synonym to a proc (inline)
  - a synonym in Batch 2 `ALTER TABLE` target resolution (inline)
- **F TestScalarUdf / G TestInlineTvf / H TestMultiStatementTvf:** as in the previous revision (call-site clauses, ocols and derivations, APPLY binding, `@Result` lineage, built-ins not mistaken for UDFs).
- **I TestProcedureSignatures:**
  - params with type, length, direction and default for all 10 procs
  - `READONLY` TVP (inline)
  - output-param ocols: `@laststatus` derives `{dbo.orders.status}` via `#TempOrders`
- **J TestProcedureCalls** (parametrized EXEC forms, §3.4.2):
  - exactly the expected `exec_by` pairs/bindings
  - `arg_bindings` kinds (literal `'Open'`, variable `@note`, DEFAULT)
  - `output_bindings` `@LastStatus → @last`
  - `return_var @rc`, `in_try_catch`
  - `EXEC @procName` → dynamic, no edge
  - `EXEC sp_executesql` → no proc edge
  - `EXEC('…')` → dynamic
- **K TestResultSetsAndPositional:**
  - rs ocols and types for the 3 rs procs; `rs_wildcard` on listcustomerdirectory
  - INSERT…EXEC mapping `#Batch ← getordersbystatus.rs1` and `#Dir ← listcustomerdirectory.rs1`
  - positional `INSERT INTO dbo.OrderArchive SELECT *` maps the 6 ordinals
  - a mismatched count gives a warning (inline)
- **L TestLocalRelationsAndVariables:**
  - `SELECT … INTO #TempOrders` creates 4 columns
  - transitive `orders.status → #TempOrders.Status → ordersummary.currentstatus` (`by` processorderbatch)
  - the same `#temp` name in two procs is isolated
  - an **inherited `#temp`** resolves via the caller (inline: the parent creates `#Work`, the child reads it)
  - a `##global` shared node links writer and reader procs (inline)
  - `@Processed` table var
  - scalar lineage `SELECT @v = col`
  - dynamic string assembly `SET @sql += …` (inline)
- **M TestBatch2Extractor:** each file → expected events/flags (incl. `implicit_nullability_change` for b2_06); sp_rename variants; `OBJECT_REDEFINED` signature/result-set diff; rolling catalog.

**B. `test_cascade_engine.py`**
- **A TestGraphBuild:** counts by node/edge kind; bipartite core (`networkx.is_bipartite` on entity↔program read/write edges); every edge from alias-resolved refs carries `lines`.
- **B TestRanking:**
  - `hits()` matches `networkx.hits`
  - the Co-HITS regression lock against the prototype
  - authority `dbo.orders` is the top table and `fn_getcustomertierdiscount` the top function
  - hub(`usp_processorderbatch`) and hub(`usp_runnightlyorderetl`) > hub(`usp_writeauditentry`) and hub(`vw_customerdirectory`)
  - `exec_by` raises hub(`usp_runnightlybatch`) above hub(`usp_writeauditentry`)
  - snapshot `hits_scores.json`
- **C TestScenarioCascade** (parametrized over all `expected/b2_*.json`, 9 events): exact blockers, info, hop sets, required/forbidden paths, `path_kind`, heuristic severity and flags.
- **D TestAliasCascade** (b2_06 focused):
  - processorderbatch is reached through the **alias** edge at hop 1 (not only via INSERT…EXEC at hop 2)
  - refreshstatusranking is reached through **synonym + CTE**, with `literal_type_conflict` pinned to the `<> 'Closed'` line number
  - removing the synonym-rewrite step in a test double makes refreshstatusranking disappear (proves the dependency)
- **E TestCallChain:**
  - callee→caller only (writeauditentry forbidden)
  - a hard callee propagates object-level to callers with `caught_by_try` → soft
  - a soft callee propagates only through contract surfaces (b2_04a forbids runnightlybatch; b2_06 includes it via `@LastStatus`)
  - hop counts: runnightlybatch = 2 in b2_03 / b2_04b / b2_06
- **F TestDataFlow:** the `derives` path through `#TempOrders` into `ordersummary.currentstatus` reaches `usp_getcustomerstatusreport` at hop 2; persisted columns don't add hops; data decay ×0.8 applies; `data_paths=true` adds whole-table stale-data paths only.
- **G TestPositionalContracts:** b2_04b archive hard (count mismatch); b2_01 archive hop 3 via result-set shape change; b2_02 archive soft via type change.
- **H TestDecayScoring / TestBlockers:** the exact impact formula on a synthetic chain; monotone decay; `max_hops`; the blocker rule table (§5.2), including INDEX INCLUDE blocking ALTER COLUMN and rename only blocked by SCHEMABINDING.

**C. `test_hybrid_auditor.py`**
- **A Qdrant unit** (`:memory:` + hash embedder):
  - 16 program points (3 funcs, 2 views, 10 procs, 1 trigger, plus chunks where needed) and 9 table/synonym points; idempotent re-ingest
  - filters:
    - `reads_functions ∋ dbo.fn_getcustomertierdiscount` → {vw_orderfinancials}
    - `reads_tables ∋ dbo.ordersummary` → {usp_getcustomerstatusreport}
    - `writes_tables ∋ dbo.ordersummary` → {usp_processorderbatch, usp_refreshstatusranking}
    - `calls_procs ∋ dbo.usp_writeauditentry` → {usp_processorderbatch, usp_runnightlybatch, usp_archiveclosedorders}
    - `has_insert_exec` → 2 procs
    - `uses_synonyms` → {usp_refreshstatusranking}
    - `has_dynamic_sql` → {usp_searchcustomers}
    - `is_schemabound` → 2 objects
  - exact search: `dbo.syn_Orders` returns the synonym plus its target `table:dbo.orders`
- **B Qdrant integration** (`integration`): semantic top-3 checks ("customer loyalty discount" → scalar UDF; "nightly batch that ranks order status" → refreshstatusranking or runnightlybatch).
- **C Ollama mock** (respx):
  - request body options
  - the prompt holds **only** the 3 SQL parts plus Known facts. For b2_06 × runnightlybatch the facts list the call path, the callee's predicted severity and `caught_by_try`, while **the callee's SQL is absent**
  - the alias-binding facts appear for refreshstatusranking
  - all 6 `audit_cases` canned `AuditVerdict` streams parse to the expected severity, and `affected_lines` map back to the expected source lines
  - cache key changes when model digest, `PROMPT_VERSION` or options change
  - (payloads, slicing, failure handling and queue ordering are in `test_ollama_config.py`, §9.9)
- **D Ollama live** (`live`): all 6 `audit_cases`; the majority of 3 runs must match `expected_severity`, and `affected_lines`/`reason` must contain `expected_line_contains`. Every response validates against `AuditVerdict`, and `prompt_eval_count` ≤ `num_ctx − num_predict`.

**D. `test_api_ui.py`**
- **A API** (fake services):
  - upload 6 Batch 1 files → SSE stages in order, counts match the golden data
  - `00_full_migration.sql` → 9 events
  - `/events/{b2_06}/blast-radius` equals `expected/b2_06.json`, incl. `path_kind` and `resolved_refs` (`o → dbo.orders`)
  - `/nodes/proc:dbo.usp_runnightlybatch/call-graph` returns the callee tree with arg/output bindings
  - search filters `insert_exec`, `SYNONYM`
  - audit SSE (`audit_started` → `severity` → `reason_delta`… → `verdict`; cache; refresh); audit-all event order follows the §9.5 priority
  - 409/415/warnings; `/api/health` and `/api/health/ollama` with services down
- **B Static UI:** landmark ids (+ `#call-tree`); CSS light/dark; no external CDN URLs.
- **C Browser E2E** (Playwright, fake services):
  1. upload Batch 1 → chips show 7 tables / 10 procs / 2 synonyms
  2. upload the full migration → 9 events
  3. b2_01 → 2 blockers; Hop 3 has the ETL and archive procs
  4. **b2_06** → 2 blockers; Hop 2 shows `usp_runnightlybatch` with the call icon and `usp_getcustomerstatusreport` with the data icon; the breadcrumb tooltip shows `CurrentStatus ← o.Status`
  5. open `usp_refreshstatusranking` → the highlighted lines include the CTE line and the `<> 'Closed'` line; streamed text; badge fills; Copy works
  6. explorer call tree for `usp_runnightlybatch`
  7. the *Dynamic SQL* filter → 1 result
  8. with the fake LLM switched **offline**: ingest + blast radius still render, cards show **Pending Ollama**, the status pill reads "offline". Switch it back online, click **Resume audits**, and the cards fill in, highest priority first
- **E Optional SQL Server oracle** (`sqlserver`):
  - Apply Batch 1. Each Batch 2 statement runs in `BEGIN TRAN … ROLLBACK`; an error is raised **iff** blockers were predicted.
  - b2_06 with sample rows (`Status='Open'`) also confirms the `literal_type_conflict` runtime error by executing `usp_GetOrdersByStatus 'Open'` after the type change, with the blockers dropped inside the transaction.
  - Hop-1 sets are compared with `sys.dm_sql_referencing_entities`.

- **I `test_trigger_cascade.py`** (§5.3; fixtures §8.5):
  - **A TestTriggerTiming**: timing, events and parent table for every fixture trigger, including `FOR` → AFTER; `BEFORE` → `non_tsql_trigger_timing`; `update_columns` guard detected, and null when a write sits outside the IF.
  - **B TestTriggerGraph**: `fires` attrs; `trigger_exec` only from triggers; `exec_by` still present; HITS unaffected by `trigger_exec`; `hits_scores.json` unchanged.
  - **C TestCrossEventChains**: t01, t04, parametrized over `expected/trg_b2_*.json`.
  - **D TestTriggerProcChain**: t02 (callee → caller invariant kept for `usp_ManualSync`).
  - **E TestTimingSemantics**: t03, plus `rolls_back_writer` evidence lists the matching writers.
  - **F TestTriggerCycles**: t05 terminates within one BFS; `cycles` contents; `(trigger, op)` visited once; a self-writing trigger does not re-fire.
  - **G TestTriggerSurfacing** (M19): graph-view edge kinds and labels (`fires on INSERT · AFTER`, `EXEC line N (trigger)`); Mermaid is valid; the API `trigger` block and `cycle_detected`; the prompt contains the timing facts.
  - **Regression**: all 9 `b2_*` and 4 `app_b2_*` expectations pass unchanged.

### 8.4 Manual UI verification
Run `uvicorn spire.api.app:app --reload` with real services:
- repeat the E2E steps by hand
- check the 6 golden LLM verdicts
- stop Ollama and check the heuristic fallback, Pending Ollama badges and Resume
- check keyboard navigation
- record the `setup_env --warmup` timings (load time, prompt tokens/s, generation tokens/s) in `claud_processing_notes.md` so timeouts can be re-tuned

### 8.5 Trigger fixture suite — `tests/fixtures/triggers/` (§5.3)
`tests/fixtures/triggers/batch1/` is a separate schema, so the existing fixtures stay untouched.

| Object | Definition (abridged) |
|---|---|
| tables | `TableA(Id, Status varchar(20), Amount decimal(12,2))`, `TrackingTable(Id, AId, Status varchar(20))`, `SummaryTable(Id, Status varchar(20), Cnt int)`, `SummaryLog`, `AuditTable(Id, AId, Note nvarchar(100))`, `AuditCounter`, `Ledger(Id, Amount)`, `TableRoot/TableStage/TableLeaf(Id, Code varchar(20))`, `LeafLog`, `Inbox(Id, Payload varchar(50), ReceivedAt)`, `Outbox`, `Ping(Id, Val int)`, `Pong(Id, Val int)` |
| `trg_A_AfterUpdate` | `ON TableA AFTER UPDATE`; `IF UPDATE(Status)` → `INSERT TrackingTable … FROM inserted` |
| `trg_A_AfterDelete` | `ON TableA AFTER DELETE` → `INSERT AuditTable(AId, Note) SELECT d.Id, d.Status FROM deleted d` |
| `trg_Tracking_AfterInsert` | `ON TrackingTable AFTER INSERT` → `UPDATE s SET s.Status = i.Status … SummaryTable s JOIN inserted i` |
| `trg_Tracking_AfterDelete` | `ON TrackingTable AFTER DELETE` (must **not** be reached by INSERT chains) |
| `trg_Summary_AfterUpdate` | `ON SummaryTable FOR UPDATE` → `INSERT SummaryLog` (checks that `FOR` = AFTER) |
| `trg_Audit_AfterInsert` | `ON AuditTable AFTER INSERT` → `UPDATE AuditCounter` |
| `usp_PostAmount` / `usp_PostStatus` | read `Ledger.Amount`; `UPDATE TableA SET Amount = …` / `SET Status = …` |
| `trg_Root` | `ON TableRoot AFTER UPDATE`; `SELECT @code = i.Code FROM inserted i; EXEC dbo.usp_SyncStage @Code = @code` |
| `usp_SyncStage` | `INSERT TableStage(Code) VALUES (@Code)`; also called by the plain proc `usp_ManualSync` |
| `trg_Stage_AfterInsert` | `ON TableStage AFTER INSERT` → `UPDATE l SET l.Code = i.Code FROM TableLeaf l JOIN inserted i` |
| `trg_Leaf_AfterUpdate` | `ON TableLeaf AFTER UPDATE` → `INSERT LeafLog` |
| `trg_Inbox_InsteadOfInsert` | `ON Inbox INSTEAD OF INSERT` → `INSERT Inbox(Payload) SELECT i.Payload …; INSERT Outbox …` |
| `trg_Inbox_AfterInsert` | `ON Inbox AFTER INSERT` → `UPDATE Inbox SET ReceivedAt = …` (does not read `Payload`) |
| `trg_Outbox_BeforeInsert` | `ON Outbox BEFORE INSERT` (lenient; catalog warning) |
| `trg_Ping_AfterUpdate` / `trg_Pong_AfterUpdate` | update each other's `Val` from `inserted.Val` |

`tests/fixtures/triggers/batch2/` and `expected/trg_b2_*.json` are hand-authored from these tables. In Hop 3+, `ᵇ` means hop 3 and `ᶜ` means hop 4.

M18 corrections (✱), from rules that predate §5.3: a program that writes the event's column is reached at hop 1 (§5.1), and a hard non-trigger writer starts no trigger chain by default (§5.3 M18 outcome).

| Event | Hop 1 | Hop 2 | Hop 3+ | Also asserted |
|---|---|---|---|---|
| **t01** `ALTER COLUMN TableA.Status INT NULL` (cross-event, value) | `trg_A_AfterUpdate`, `trg_A_AfterDelete` (soft); ✱ `usp_PostStatus` (soft; writes `Status`) | `trg_Tracking_AfterInsert` (data, `trigger_data`), `trg_Audit_AfterInsert` (data) | `trg_Summary_AfterUpdate`ᵇ (data) | forbidden: `trg_Tracking_AfterDelete` |
| **t02** `sp_rename 'dbo.TableRoot.Code'` (trigger → proc → trigger) | `trg_Root` (hard, `rolls_back_writer`) | `usp_SyncStage` (soft, `invoked_by_trigger`, data) | `trg_Stage_AfterInsert`ᵇ, `trg_Leaf_AfterUpdate`ᶜ (`trigger_not_fired`) | forbidden: `usp_ManualSync` |
| **t03** `ALTER TABLE Inbox DROP COLUMN Payload` (INSTEAD OF) | `trg_Inbox_InsteadOfInsert` (hard, `dml_intercepted`) | `trg_Inbox_AfterInsert` (soft, `intercepted_by_instead_of`), `trg_Outbox_BeforeInsert` (`trigger_not_fired`) | — | timing values on the nodes |
| **t04** `sp_rename 'dbo.Ledger.Amount'` (AFTER + update guard + mixed ops) | `usp_PostAmount`, `usp_PostStatus` (hard) | ✱ with `data_paths=true` only: `trg_A_AfterUpdate` (`trigger_not_fired`), reached only from `usp_PostStatus`; `trg_A_AfterDelete` (stale-data reader of `Status`, not fired) | ✱ (`data_paths`) `trg_Tracking_AfterInsert`ᵇ, `trg_Summary_AfterUpdate`ᶜ | default radius: hop 1 only; forbidden paths: `usp_PostAmount → trg_A_After*` (guard `{status}`) |
| **t05** `ALTER COLUMN Ping.Val BIGINT` (mutual cycle) | `trg_Ping_AfterUpdate`; ✱ `trg_Pong_AfterUpdate` (writes `Ping.Val`) | ✱ — (Pong is also reached at hop 2 by `trigger_data`) | — | `cycle_detected: true`; both flagged `recursive_trigger_chain`; terminates |

---

## 9. Ollama Configuration, Runtime Tuning & Model Governance

### 9.1 Configuration layer (`src/spire/config.py`, `config/ollama.yaml`, `.env`)
- **Library:** `pydantic-settings` with its built-in `YamlConfigSettingsSource`.
- **Location:** the settings module lives at `src/spire/config.py` (imported as `spire.config`), not a bare `src/config.py`. With the src layout, a bare top-level `config` module would collide with other packages.
- **Precedence** (highest first): constructor kwargs (tests) → process env → `.env` → `config/ollama.yaml` → code defaults.
- **Effective config:** `AppSettings.describe()` prints the effective value and the **source** of each field (used by `setup_env` and `/api/health/ollama`).

```python
class OllamaSettings(BaseModel):            # nested under AppSettings.ollama
    base_url: AnyHttpUrl = "http://localhost:11434"
    timeouts: OllamaTimeouts                # connect_s=5, embed_read_s=30, generate_read_s=180, generate_total_s=900
    models: OllamaModels                    # embed, embed_dim, audit, audit_fallbacks, allowed_audit_models
    chat: ChatOptions                       # think, keep_alive, num_ctx, num_predict, num_thread, temperature, top_p, seed
    embed: EmbedOptions                     # num_ctx=2048, chunk_tokens=1500, keep_alive="10m"
    budget: BudgetSettings                  # candidate_tokens=4500, context_lines=15, chars_per_token=3.0
    queue: QueueSettings                    # concurrency=1, max_retries=3, backoff_s=[1,2,4], auto_resume=True, health_poll_s=15
    governance: GovernanceSettings          # allow_any_model=False, allow_thinking=False, pin_digest=None
    auto_pull: bool = False
```

| Field | Flat env var (alias) | YAML key | Default | Validation |
|---|---|---|---|---|
| base URL | `OLLAMA_BASE_URL` | `ollama.base_url` | `http://localhost:11434` | URL; a warning if not loopback |
| connect timeout | `OLLAMA_CONNECT_TIMEOUT` | `ollama.timeouts.connect_s` | 5 | 1–60 |
| embed read timeout | `OLLAMA_EMBED_TIMEOUT` | `ollama.timeouts.embed_read_s` | 30 | 5–300 |
| generation read timeout (max silence between stream chunks, **incl. time-to-first-token**) | `OLLAMA_GENERATE_TIMEOUT` | `ollama.timeouts.generate_read_s` | 180 | 30–1800 |
| generation total cap per audit | `OLLAMA_GENERATE_TOTAL_TIMEOUT` | `ollama.timeouts.generate_total_s` | 900 | ≥ read timeout |
| embed model | `OLLAMA_EMBED_MODEL` | `ollama.models.embed` | `nomic-embed-text` | |
| embed dim | `OLLAMA_EMBED_DIM` | `ollama.models.embed_dim` | 768 | must equal model `embedding_length` and Qdrant vector size (§9.6) |
| audit model | `OLLAMA_AUDIT_MODEL` | `ollama.models.audit` | `qwen3:8b` | must be in `allowed_audit_models` unless `allow_any_model` |
| fallbacks | `OLLAMA_AUDIT_FALLBACK_MODELS` (comma list) | `ollama.models.audit_fallbacks` | `[]` (suggested: `qwen3:14b`, `qwen3:30b-a3b`) | each must be allow-listed |
| allow-list | — | `ollama.models.allowed_audit_models` | `[qwen3:8b, qwen3:14b, qwen3:30b-a3b]` | |
| think | `OLLAMA_THINK` | `ollama.chat.think` | `false` | `true` is rejected unless `governance.allow_thinking` |
| keep_alive | `OLLAMA_KEEP_ALIVE` | `ollama.chat.keep_alive` | `"10m"` | duration (`\d+(s\|m\|h)`), `0`, or `-1` |
| num_ctx | `OLLAMA_NUM_CTX` | `ollama.chat.num_ctx` | 8192 | 2048–32768, and ≤ model `context_length` |
| num_predict | `OLLAMA_NUM_PREDICT` | `ollama.chat.num_predict` | 1024 | 128–4096, and < num_ctx/4 |
| num_thread | `OLLAMA_NUM_THREAD` | `ollama.chat.num_thread` | unset (auto) | `0`/empty → unset (omitted from payload). Must be ≤ `os.cpu_count()`; a warning if > physical cores |
| temperature | `OLLAMA_TEMPERATURE` | `ollama.chat.temperature` | 0.1 | 0–1 |
| top_p | `OLLAMA_TOP_P` | `ollama.chat.top_p` | 0.9 | 0–1 |
| seed | `OLLAMA_SEED` | `ollama.chat.seed` | 42 | int; makes reruns reproducible |
| candidate budget | `OLLAMA_CANDIDATE_TOKENS` | `ollama.budget.candidate_tokens` | 4500 | < num_ctx − num_predict − fixed parts |
| concurrency | `OLLAMA_AUDIT_CONCURRENCY` | `ollama.queue.concurrency` | 1 | 1–4; >1 needs the server's `OLLAMA_NUM_PARALLEL` ≥ it |
| auto-pull on startup | `OLLAMA_AUTO_PULL` | `ollama.auto_pull` | false | |

Fields without a flat alias use `OLLAMA__<SECTION>__<FIELD>` (nested delimiter `__`). Qdrant (`QDRANT_URL` = `http://localhost:6333`, `QDRANT_COLLECTION` = `spire_objects`) and cascade defaults live alongside in `AppSettings`.

**`config/ollama.yaml` (committed; no secrets)**
```yaml
ollama:
  base_url: http://localhost:11434
  timeouts: { connect_s: 5, embed_read_s: 30, generate_read_s: 180, generate_total_s: 900 }
  models:
    embed: nomic-embed-text
    embed_dim: 768
    audit: qwen3:8b
    audit_fallbacks: []                    # e.g. [qwen3:14b] or [qwen3:30b-a3b]
    allowed_audit_models: [qwen3:8b, qwen3:14b, qwen3:30b-a3b]
  chat:
    think: false
    keep_alive: 10m
    num_ctx: 8192
    num_predict: 1024
    num_thread: null                       # auto; full GPU offload measured. Use 8 (5700X physical cores) for CPU runs (§9.3)
    temperature: 0.1
    top_p: 0.9
    seed: 42
  embed: { num_ctx: 2048, chunk_tokens: 1500, keep_alive: 10m }
  budget: { candidate_tokens: 4500, context_lines: 15, chars_per_token: 3.0 }
  queue: { concurrency: 1, max_retries: 3, backoff_s: [1, 2, 4], auto_resume: true, health_poll_s: 15 }
  governance: { allow_any_model: false, allow_thinking: false, pin_digest: null }
```

### 9.2 Request payloads (`llm/payloads.py`, the only place payloads are built)
```jsonc
// POST /api/chat
{ "model": "<resolved audit model>", "stream": true,
  "think": false,                          // top-level in Ollama's API (not an option)
  "keep_alive": "10m",                     // top-level
  "format": { /* AuditVerdict.model_json_schema() */ },
  "messages": [ {"role":"system","content":"…"}, {"role":"user","content":"…"} ],
  "options": { "num_ctx": 8192, "num_predict": 1024, "temperature": 0.1, "top_p": 0.9, "seed": 42,
               "num_thread": 8 } }         // num_thread omitted when unset
// POST /api/embed
{ "model": "nomic-embed-text", "input": ["search_document: …", …], "truncate": true,
  "keep_alive": "10m", "options": { "num_ctx": 2048 } }
```
- **httpx timeouts:** chat uses `httpx.Timeout(connect=5, read=180, write=30, pool=5)`; embed uses `read=30`. `generate_total_s` is enforced with `asyncio.timeout()` around the whole stream.
- **Model names** are normalized (`nomic-embed-text` ≡ `nomic-embed-text:latest`).

### 9.3 Runtime tuning (this workstation)
- **Inference target:** the GPU (RX 5500 XT), measured 2026-12-03: `size_vram` equals the model size, so the model is fully offloaded. Preflight reads `/api/ps` `size_vram` and reports `gpu_offload` on every run, because a larger fallback model (`qwen3:14b`, `30b-a3b`) or a bigger `num_ctx` will not fit in VRAM and spills to CPU.
- **Threads:** `num_thread` only matters for CPU-resident layers. With full GPU offload it is left **unset** (auto) in `config/ollama.yaml`; `8` (one per physical core of the non-hybrid Ryzen 7 5700X) is the documented value for CPU spill or CPU-only runs. SMT siblings add little to llama.cpp matmul throughput and starve the OS/UI. Use 7 if the UI stutters during audits. The "8–10 P-cores" guidance applies to hybrid Intel parts and is documented as an alternative profile in `.env.example`.
- **Memory (32 GB):**
  - `qwen3:8b` Q4 is ≈5 GB of weights, plus ≈1.2 GB KV cache at `num_ctx` 8192.
  - `nomic-embed-text` is ≈0.3 GB.
  - Both stay resident. Recommended server env (documented, not enforced): `OLLAMA_MAX_LOADED_MODELS=2`, `OLLAMA_NUM_PARALLEL=1`. `OLLAMA_KV_CACHE_TYPE=q8_0` with `OLLAMA_FLASH_ATTENTION=1` is optional and halves the KV cache.
  - Fallbacks: `qwen3:14b` (≈9 GB) is ~2× slower on CPU. `qwen3:30b-a3b` (MoE, ≈19 GB Q4, ~3B active) is often *faster per token on CPU* than 14b but uses most of the RAM headroom, so preflight warns if free RAM is under 22 GB.
- **Budget arithmetic** for one audit (estimates): system + schema instructions ≈ 700, Known facts ≤ 400, Batch 2 statement ≤ 300, effective table DDL ≤ 600, candidate ≤ 4,500, reserved output (`num_predict`) 1,024. Total ≈ 7.5k < 8,192.
- **Why the 180 s read timeout:** the measured prompt evaluation of ~71 tok/s means a full ~7.5k-token audit prompt takes ~105 s before the first chunk arrives (and much longer on CPU). The 180 s read timeout therefore covers time-to-first-token, and the 4,500-token candidate cap keeps it there. `setup_env --warmup` measures prompt and generation tokens/s, and preflight warns when the projected worst-case time-to-first-token exceeds the read timeout.
- **`keep_alive: "10m"`** on both chat and embed keeps weights warm across an audit-all run. Each audit re-sends it, which extends the lease.

### 9.4 Context budgeting — AST-guided snippet slicer (`llm/budget.py`, `llm/slicer.py`)
- **Token estimate:** `ceil(len(text) / chars_per_token)`, with `chars_per_token` 3.0. The baseline measured 3.06 chars/token on T-SQL, chat-template tokens included.
  - After each response, the ratio is **calibrated** from Ollama's `prompt_eval_count` (EMA, clamped to 2.5–4.5) and persisted in the workspace.
  - If a response shows `prompt_eval_count > num_ctx − num_predict` (Ollama silently truncates), the audit is retried once with a 20 % smaller candidate budget, and the record is flagged `context_overflow_retry`.
- **Slicing trigger:** the candidate definition is estimated at more than `candidate_tokens` (4,500).
- **Inputs:** the statement spans that lineage already produced (each top-level and nested statement has file-absolute `start_line`/`end_line`), the resolved refs for this event, and the program's symbol table.
- **Keep set** (line ranges, merged):
  1. **Header**: from `CREATE …` through `AS`/`BEGIN`, including the parameter list.
  2. **Every `DECLARE`** (scalar variables, table variables) and every `CREATE TABLE #…`. These are short and they define the types the model must reason about.
  3. **Target statements**: every statement with a resolved ref to the mutated table/column. Matching uses canonical ids, so aliases, synonyms and CTE names all count.
  4. **Transitive statements**: statements that read or write a local relation or variable whose `derives` include the target (e.g. the `INSERT INTO dbo.OrderSummary … FROM #TempOrders` step).
  5. **Whole CTE chains** for any target statement that starts with `WITH` (every CTE on the alias chain, not just the final SELECT).
  6. **Context:** `context_lines` (15) around each kept statement range.
  7. **Callee/TRY markers:** the `BEGIN TRY`/`BEGIN CATCH` lines enclosing kept EXEC statements.
- **Rendering:** kept ranges show their **original line numbers**. Gaps become `-- … lines N–M omitted (k statements, none reference dbo.orders.status) …`.
- **Degradation ladder** (until under budget):
  1. context ±15 → ±5 → 0
  2. drop DECLAREs unrelated to the target lineage
  3. collapse long `IN (…)`/`VALUES` lists inside kept statements
  4. hard-truncate the remaining target statements, keeping the earliest and the highest-severity ones (literal/positional conflicts first), and set `context_truncated: true`

  The UI shows the kept ranges. When `context_truncated` is set, confidence is capped at 0.6 in the record.
- **Deterministic:** the same inputs give the same slice, and the slice hash is part of the cache key.

### 9.5 Structured output, streaming & the audit queue
**LLM contract (`llm/schema.py`)**
```python
class AuditVerdict(BaseModel):                       # sent as Ollama `format`; property order = emit order
    model_config = ConfigDict(extra="forbid")
    severity: Literal["HARD_BREAK", "SOFT_IMPACT", "FALSE_POSITIVE"]
    confidence: float = Field(ge=0.0, le=1.0)
    affected_lines: list[int] = Field(default_factory=list, max_length=50)
    reason: str = Field(min_length=1, max_length=2000)
    suggested_tsql_fix: str | None = None

class AuditRecord(BaseModel):                        # server envelope, what the API/UI/cache store
    event_id: str; node_id: str
    status: Literal["done", "pending_ollama", "failed", "unparsed", "skipped"]
    source: Literal["llm", "heuristic"]
    verdict: AuditVerdict | None; heuristic_severity: str
    model: str; model_digest: str; prompt_version: str; options_hash: str
    sliced_ranges: list[tuple[int, int]] | None; context_truncated: bool
    prompt_eval_count: int | None; eval_count: int | None
    load_ms: int | None; prompt_ms: int | None; eval_ms: int | None
    error: dict | None; cached: bool; created_at: datetime
```
- **Post-validation** beyond the schema (Ollama's grammar may not enforce numeric bounds):
  - `affected_lines` are filtered to the candidate's actual line range; out-of-range ones are dropped and a `warning` is recorded.
  - `confidence` is clamped.
  - `suggested_tsql_fix` is parsed with sqlglot (`read="tsql"`); if it fails to parse it is kept, marked `fix_unparsed`, and shown with a caution.
- **Streaming:** chunks are JSON fragments. `stream_extract.py` is an incremental scanner (string- and escape-aware) that:
  - emits `severity` as soon as its value closes (it is the first property, so the badge appears within the first few tokens)
  - then emits `reason_delta` text as the `reason` string grows
  - assembles the full document and validates it at `done`
- **Failure handling:**
  | Failure | Handling |
  |---|---|
  | `done_reason: "length"` (hit `num_predict`) or invalid JSON | 1 retry with `num_predict ×1.5` (capped), then `unparsed` with the heuristic shown |
  | `ConnectError`, `ConnectTimeout`, HTTP 503 | backoff 1 s / 2 s / 4 s, then `pending_ollama`; the item stays queued for resume |
  | `ReadTimeout` (silence > 180 s) or total cap exceeded | `failed{kind:"timeout"}` with a Retry action, and a perf warning is logged |
  | HTTP 404 / "model not found" | `pending_ollama{kind:"model_missing"}`; health shows the `setup_env --pull-models` hint |
  | Other 4xx/5xx | `failed{kind:"http", status}` |
- **Queue (`llm/queue.py`):**
  - An `asyncio.PriorityQueue` with one worker by default (`concurrency` 1). Items are de-duplicated by cache key, and cache hits complete immediately (`cached: true`).
  - Priority (higher first) = `decay^(hop−1) × (0.5 + 0.5·hits_authority) × sev_w × review_w`:
    - `decay` = cascade decay (0.6)
    - `sev_w`: 1.2 if heuristic hard, 1.0 if soft
    - `review_w`: 1.15 for `needs_review` (dynamic SQL)
    - ties: higher `hits_hub`, then node id
  - This reads "Hop Distance × HITS Authority" as *nearer and more central first*: a raw `hop × authority` product would put far-away objects first.
  - SSE events: `queued{order}` → per item `audit_started` → `severity` → `reason_delta`* → `verdict`, or `audit_error`; then `progress{done,total}`. When Ollama goes down mid-run, the remaining items move to `pending_ollama` and one `pending_ollama{remaining}` event is sent.

### 9.6 Preflight, auto-pull & startup lifecycle (`llm/preflight.py`, `scripts/setup_env.py`)
**Preflight checks** (shared by the API and the CLI; each result is `ok | warn | fail` with a message):
1. **Reachability:** `GET /api/version`. If it fails, report `offline` with the native install hint from `setup.notes.md`.
2. **Runtime:**
   - **Native vs. container:** CLI only, best effort. A `docker ps` container from `ollama/ollama` publishing 11434 gives a `warn`: native is preferred on Windows/macOS to avoid WSL2/VM memory and CPU overhead.
   - **Loopback:** a `warn` if `base_url` is not loopback.
3. **Models:** `GET /api/tags`. Is the embed model present? Is the audit model present? If not, use the first present allow-listed fallback (`resolved_audit_model`), else `fail(model_missing)`. Record each `digest`. If `governance.pin_digest` is set and differs, that's a `fail`.
4. **Model metadata:** `POST /api/show`.
   - Embed `embedding_length` must equal `embed_dim` (768).
   - Audit `context_length` must be ≥ `num_ctx`.
   - Capabilities include `completion`; the embed model includes `embedding`.
5. **Resources:** `GET /api/ps` gives loaded models, `size_vram` (GPU offload) and `expires_at`. Free RAM is checked against the model size plus KV estimate (`warn` under it, with the 30b-a3b rule from §9.3).
6. **Qdrant dimension guard:** if collection `spire_objects` exists, its vector size must equal `embed_dim`. On a mismatch, **indexing is disabled** (never auto-recreated) and the report points at `setup_env --recreate-collection --yes`.
7. **Warmup** (CLI `--warmup`, or API when `auto_pull`):
   - `/api/chat` with `think:false`, `num_predict:1`, the configured `keep_alive`, and a trivial prompt. This records `load_duration` and checks the response is well formed.
   - `/api/embed` of `"search_query: ping"`. The length must be 768.
   - A timed 1k-token prompt measures prompt tokens/s and generation tokens/s, which feed the §9.3 time-to-first-token projection.

**`python -m scripts.setup_env`** (run from the repo root):
- **Flags:** `--pull-models` (`POST /api/pull` streaming; logs status, digest and `completed/total` % per layer; idempotent), `--warmup`, `--recreate-collection --yes` (destructive; needs both flags), `--json` (machine-readable report), `--config PATH`.
- **Steps, in order:** print effective config with sources, run checks 1–6, pull if asked, warm up if asked, print a summary table.
- **Exit codes:** 0 = ready, 1 = warnings only, 2 = blocking failure.

**FastAPI lifespan**:
1. Load settings and fail fast on validation errors.
2. Create two `httpx.AsyncClient`s (chat and embed timeouts).
3. Start preflight as a **background task**, so startup never blocks or fails on Ollama, and publish `app.state.ollama_status`.
4. Start the health poller (`health_poll_s` 15). On an `offline → ready` transition it re-runs checks 3–6 and, if `auto_resume`, resumes the audit queue and the **embedding backfill** of `pending_embeddings` points.
5. If `auto_pull` is true and models are missing, pull them in the background with progress on `/api/health/ollama`. It is off by default because the pulls are multi-GB.

### 9.7 Degraded mode
| Capability | Ollama offline / model missing |
|---|---|
| Batch 1/2 ingestion, catalog, lineage, graph, HITS, blockers, blast radius | **Unaffected** (no LLM dependency); results are identical to an online run |
| Embedding / Qdrant indexing | stage reported as `skipped (ollama offline)`; objects queued as `pending_embeddings`, backfilled on recovery |
| Search | exact identifier search plus a lexical fallback (token match over names/definitions, ranked by HITS); semantic mode is disabled with a notice |
| Audits | records `pending_ollama`; the UI shows **Pending Ollama** with the heuristic badge underneath; resumed manually (`POST /api/audit/queue/resume`) or automatically |
| Health | `/api/health` → `ollama: "offline"`; `/api/health/ollama` gives the full report and remediation hints |

### 9.8 Model governance
- **Allow-list:** only allow-listed audit models are used. An unknown `OLLAMA_AUDIT_MODEL` fails validation unless `allow_any_model` is set, which guards against typos silently pulling a different model.
- **Thinking:** `think:false` is enforced. Enabling thinking needs `allow_thinking` and is logged as a governance warning, because `<think>` output can break the `format` stream budget.
- **Digest tracking:**
  - `model_digest` (from `/api/tags`) is stored on every `AuditRecord` and is part of the cache key, so a re-pulled or updated model invalidates cached verdicts.
  - An optional `pin_digest` refuses to audit with any other digest.
- **Prompt versioning:** a `PROMPT_VERSION` constant (e.g. `audit-v1`) is stored per record and is part of the cache key. Changing prompts or the schema bumps it.
- **Reproducibility:** `seed` + `temperature` 0.1 + `top_p` 0.9, plus an `options_hash` per record. A **"re-audit with fallback model"** action is available in the inspector for second opinions; both records are kept.
- **Performance ledger:** per-audit `prompt_eval_count`, `eval_count`, load/prompt/eval ms. `/api/summary` shows averages and p95 per model, which is used to retune `num_thread`, the budget and the timeouts.
- **Data locality:** all calls go only to `base_url` (loopback by default). No SQL leaves the machine; a non-loopback `base_url` gives a `warn` in preflight and in the UI.

### 9.9 `tests/test_ollama_config.py`
**A. Settings & payloads** (unit):
- Defaults: `num_ctx`=8192, `think` is False, `keep_alive`="10m", `temperature`=0.1, `top_p`=0.9, `num_thread` unset, timeouts 5/30/180.
- Loading `config/ollama.yaml` from a temp dir. Precedence: env > `.env` > YAML > defaults, with each flat alias (`OLLAMA_BASE_URL`, `OLLAMA_NUM_THREAD`, `OLLAMA_NUM_CTX`, `OLLAMA_AUDIT_MODEL`, …) and one nested `OLLAMA__QUEUE__CONCURRENCY` override. `describe()` reports the right source per field.
- Validation errors:
  - `num_ctx` 1024
  - `temperature` 1.5
  - bad `keep_alive` "ten minutes"
  - `num_predict` ≥ num_ctx/4
  - non-allow-listed audit model
  - `think=true` without `allow_thinking`
  - `num_thread` > `cpu_count`
- `num_thread` "0"/"" → unset → **absent from the payload**; > physical cores → warning.
- `build_chat_payload`:
  - `think`, `keep_alive`, `format`, `stream` are **top-level**
  - `options` has exactly `{num_ctx, num_predict, temperature, top_p, seed[, num_thread]}`
  - `format` equals `AuditVerdict.model_json_schema()` with properties in emit order
- `build_embed_payload`: prefixes, `truncate`, `num_ctx` 2048.
- httpx `Timeout` objects for chat vs embed. Model-name normalization (`:latest`).
- Fallback resolution against a fake `/api/tags`: primary present; primary missing → first allow-listed fallback; none → `model_missing`.

**B. Slicer** (unit):
- A deterministic generator builds a **1,000-line procedure** containing:
  - a header with 6 params, 40 `DECLARE`s and 2 `CREATE TABLE #…`
  - a 2-level CTE whose alias chain ends in `dbo.Orders.Status`
  - target refs at ~L120 (alias `o.Status`), ~L640 (`UPDATE o SET o.Status …`) and ~L910 (through `#TempOrders`)
  - ~900 lines of unrelated filler statements
- Assertions:
  - estimated candidate tokens ≤ 4,500, and the full prompt ≤ `num_ctx − num_predict`
  - **every `DECLARE` line and `CREATE TABLE #` line kept**
  - **every line referencing the target table/column kept**, via aliases, CTE chain and `#TempOrders` transitive statements alike
  - ±15 context present
  - elision markers carry correct `N–M` ranges and statement counts
  - original line numbers preserved
  - output is byte-identical across runs
- Fixture procs under budget come back unchanged (no slicing).
- **Ladder:** a proc with 400 target statements → context shrinks to 0 → unrelated DECLAREs dropped → `context_truncated=true`, while the highest-severity statements are kept.
- Calibration: feeding `prompt_eval_count` values updates `chars_per_token` via EMA within the 2.5–4.5 clamp. An overflow response (`prompt_eval_count` > budget) triggers one retry with a 20 % smaller budget.

**C. AuditVerdict, streaming & failure handling** (unit, respx):
- A valid NDJSON stream of JSON fragments yields `severity` before any `reason_delta`; the concatenated reason is correct; the final `AuditVerdict` validates.
- `stream_extract` handles escaped quotes, `\n` and unicode in `reason`.
- Schema violations → retry, then `unparsed` with the heuristic kept:
  - extra key
  - severity `"MAYBE"`
  - confidence 1.4 (clamp vs. reject policy asserted)
  - missing `reason`
- `affected_lines` outside the candidate range are dropped with a warning. `suggested_tsql_fix` that sqlglot can't parse gives `fix_unparsed`.
- `done_reason:"length"` with truncated JSON → one retry with a larger `num_predict`.
- **Connection timeout** (`httpx.ConnectTimeout`) and **HTTP 503**: 3 retries with the expected backoff schedule (patched sleep), then `pending_ollama`, and the item is still in the queue.
- **ReadTimeout** (`generate_read_s` shrunk to 0.05 s against a stalled mock) → `failed{timeout}`. HTTP 404 "model not found" → `pending_ollama{model_missing}`.
- Queue:
  - the priority order for the b2_06 blast radius matches the hand-computed list
  - concurrency 1 never overlaps requests (asserted by a mock that records in-flight count)
  - dedupe by cache key; cache hit → `cached:true` with no HTTP call
  - SSE event sequence per item
  - Ollama going down mid-run → remaining items `pending_ollama` plus a single `pending_ollama{remaining}` event

**D. Preflight & `setup_env`** (unit, respx + tmp settings):
- All-good tags/show/ps → exit 0.
- Missing `qwen3:8b` with `qwen3:14b` present → resolved fallback + warn (exit 1).
- Nothing present + `--pull-models` → `/api/pull` streamed progress lines parsed and logged; afterwards the re-check passes.
- `embedding_length` 1024 → fail (exit 2).
- `context_length` 4096 < 8192 → fail.
- Qdrant `:memory:` collection with size 1024 → indexing disabled + fail with the recreate hint; `--recreate-collection` without `--yes` refuses.
- Warmup payload has `think:false`, `num_predict:1`, the `keep_alive`; the embed check asserts 768.
- Digest pin mismatch → fail.
- `--json` output matches the report schema.

**E. Degraded mode** (API `TestClient`, Ollama mock unreachable):
- Batch 1 + full Batch 2 ingest complete; HITS and every `blast-radius` response **equal** the online golden data (`expected/b2_*.json`).
- The embed stage is reported `skipped`; exact and lexical search work; semantic returns 503 with a notice.
- `audit-all` → all records `pending_ollama`.
- Flip the mock online, then the poller tick (time patched) → `ready`, auto-resume, verdicts arrive in priority order, and the embedding backfill indexes the pending points.

**F. Live** (`live` marker; skipped unless preflight passes):
- `setup_env --warmup` exits 0.
- One golden case produces a schema-valid `AuditVerdict`.
- `prompt_eval_count ≤ num_ctx − num_predict`.
- The measured time-to-first-token is under `generate_read_s`.
- tokens/s is appended to the performance ledger (no threshold asserted).

---

## 10. Application code (C# / Python)

### 10.1 Ingestion & discovery (`code/sources.py`, `code/app_loader.py`)
- **Inputs.** Batch 1 takes `.sql`, `.cs` and `.py` files or directories, from the CLI (`analyze <paths…>`) or an
  upload. A Batch 1 without any `.sql` is rejected, because app code needs a catalog to link to.
- **Excluded by default** (`code.exclude_globs`):
  - `**/bin/**`, `**/obj/**`, `**/.venv*/**`, `**/node_modules/**`, `**/__pycache__/**`
  - `**/Migrations/**` (EF) and `**/migrations/**` (Django): these describe schema history, not runtime access
- **Limits and settings:**
  - `code.max_file_bytes` (2 MiB). Bigger files are skipped with a warning.
  - `code.languages` (`[csharp, python]`).
  - Env: `SPIRE_CODE_EXCLUDE` (comma list, appended) and `SPIRE_CODE_LANGUAGES`.
- **Order.** The scan runs after SQL lineage (stage `scan_code`), so the full catalog and the procedure
  signatures and result sets are available. It feeds `Batch1Model.app`, which `builder.py` turns into app nodes
  and `app_*` edges.
- **Embedded SQL** (`code/embedded_sql.py`):
  - **Normalization.** Template holes in **value positions** become parameters `@__p0`, `@__p1`, …:
    - Python: `{expr}`, `?`, `%s`, `%(name)s`, `:name`
    - C#: `{0}`, `{expr}`

    sqlglot parses these as variables of unknown type, so they never create false `literal_type_conflict`s.
  - Holes in **name positions** (`FROM {table}`) become `__dyn_n__`, giving `dynamic_unresolved`,
    `needs_review` and weight 0.5.
  - **Constant propagation.** Local string constants are propagated within one method or function: `const`
    fields, and locals assigned a literal or a concatenation of literals and constants before use.
  - **Lineage.** The normalized text goes through `Analyzer.analyze_sql()` (the same resolver as Batch 1), so
    aliases, CTEs and synonyms bind exactly as in T-SQL.
  - **Line mapping.** Each SQL line maps to the source line: literal start line + newline offset. Verbatim,
    raw and implicitly concatenated literals are handled.
  - **Fallback.** Text that does not parse falls back to the literal-mention scan of `dynamic_sql.py`
    (weight 0.5).

### 10.2 C# scanner (`code/csharp_scanner.py`)
tree-sitter + tree-sitter-c-sharp, pinned. `TestTreeSitterContract` locks the node types used. Granularity:
- `cs_class` for entity classes (`class_role=entity`), `DbContext` subclasses (`context`) and classes with
  data-access methods (`repository`)
- `cs_method` for methods with data access

| Pattern | Detection | Edge (weight) |
| --- | --- | --- |
| `[Table("Orders", Schema = "dbo")]`, `[Column("Status")]` | attributes on class / property | `app_maps_entity` (1.0), `mapping=attribute` |
| `modelBuilder.Entity<T>().ToTable("T", "dbo")`, `.Property(x => x.P).HasColumnName("C")` | fluent calls in `OnModelCreating` | `app_maps_entity` (1.0), `mapping=fluent`, lines point at the fluent call |
| Convention | entity → table via the `DbSet<T>` property name, then the class name; property → column of the same name (case-insensitive) when the catalog has it | `app_maps_entity` (1.0), `mapping=convention` |
| LINQ on `DbSet<T>` chains (`_db.Orders.Where(o => o.OrderStatus == "Open")`) | lambda parameters bind to the entity; member access → mapped column; comparisons with literals are checked like T-SQL comparisons | `app_reads` (1.0, `via_entity`); materializing the whole entity → `whole_entity=true` on every mapped column |
| `SqlCommand("dbo.usp_X", conn) { CommandType = CommandType.StoredProcedure }` + `new SqlParameter("@P", …)` / `Parameters.Add*("@P", …)` | object initializer or `cmd.CommandType =` assignment | `app_calls_proc` (1.0), `param_bindings`, `output_params` (`Direction = Output`) |
| Dapper `Query*/Execute*("dbo.usp_X", param, commandType: CommandType.StoredProcedure)` | `DynamicParameters.Add("@P", …)` or an anonymous object `new { P = … }` (property names → `@P`) | `app_calls_proc` (1.0) |
| `FromSqlRaw`, `FromSqlInterpolated`, `ExecuteSqlRaw(Async)`, `SqlQuery`, `SqlCommand(text)`, Dapper with SQL text | string kinds: regular, verbatim `@""`, interpolated `$""` / `$@""`, raw `"""…"""`; `+` concatenation | embedded SQL → `app_reads` / `app_writes` / `app_calls_proc` (0.85) |
| `FromSql*` with `SELECT *` materialized into an entity | entity type from `DbSet<T>` | `app_reads` on every catalog column of the table, flag `select_star_entity` |
| `reader["Col"]`, `reader.GetOrdinal("Col")`, `reader.Get*(…)` with a name | binds to the result-set ocols (or the read table) of the command run in the same method | `app_reads` (0.5, heuristic) |

### 10.3 Python scanner (`code/python_scanner.py`)
stdlib `ast`. Granularity:
- `py_module` for each file with data access or models
- `py_class` for mapped models
- `py_function` for functions and methods with data access, with module-level code attributed to the
  `py_module`

| Pattern | Detection | Edge (weight) |
| --- | --- | --- |
| SQLAlchemy declarative: `__tablename__`, `__table_args__ = {"schema": "dbo"}`, `Column("Status", String(20))`, `mapped_column("Status", …)`, the attribute name when no column name is given | class body | `app_maps_entity` (1.0), `orm_type` from the type call |
| Django: `class Meta: db_table = "Orders"`, `models.CharField(db_column="Status", max_length=20)` | class body | `app_maps_entity` (1.0) |
| SQLModel: `class Order(SQLModel, table=True)`, `Field(sa_column=Column(…))` | class keywords | `app_maps_entity` (1.0) |
| Plain Pydantic models / dataclasses | **not mapped** unless they declare a table (`table=True` or `__tablename__`) | — |
| ORM reads `session.get(Model, …)`, `session.query(Model)`, `select(Model)` | model class resolved by name within the module or its imports | `app_reads` (1.0), `whole_entity=true` |
| ORM writes `session.add(Model(…))`, `Model.__table__.insert()` | — | `app_writes` (1.0) |
| `cursor.execute(sql, …)`, `executemany`, `session.execute(text(sql))`, `conn.exec_driver_sql(sql)` | SQL from a literal, an f-string, adjacent literals, `+`, `%` formatting, or a local constant | embedded SQL (0.85) |
| `cursor.callproc("dbo.usp_X", (a, b))` | positional argument count recorded | `app_calls_proc` (1.0), `positional_args=2` |
| ODBC call escape `"{CALL dbo.usp_X(?, ?)}"` | rewritten to `EXEC` before parsing | `app_calls_proc` (0.85) |
| `row.Col`, `row["Col"]` on rows of the query or proc executed in the same function | result-set ocols or the read table | `app_reads` (0.5, heuristic) |

### 10.4 Application cascade & severity rules (`cascade.py`)

**Traversal.**
- An affected SQL node reaches its application consumers through `app_*` edges, with `path_kind = "app"` and
  `upstream_kind` = the kind of the path so far.
- Each application node adds one hop.
- Application nodes are leaves.
- A **hard** SQL program reaches every app consumer object-level.
- A **soft** program reaches only app nodes that read its affected result-set columns or output parameters.
- A data path (affected persisted column) reaches every app reader or mapper of that column.

**Severity rules.**

| Event | Application evidence | Severity / flag |
| --- | --- | --- |
| DROP_COLUMN, RENAME_COLUMN | mapped property (any `mapping`), whole-entity query of an entity mapping the column, or embedded SQL naming the column | **hard** `mapped_column_missing` (EF / SQLAlchemy select every mapped column) |
| DROP_COLUMN | `SELECT *` materialized into an entity that does **not** map the column | soft `select_star_entity`, `needs_review` |
| DROP_TABLE, RENAME_TABLE | any mapping or reference | **hard** |
| ADD_COLUMN (NOT NULL, no default) | entity insert, or embedded `INSERT` without that column | **hard** `missing_required_column` |
| TYPE_CHANGE | C# property CLR type incompatible with the new SQL type family | **hard** `clr_type_mismatch` (EF materialization throws `InvalidCastException`) |
| TYPE_CHANGE | Python ORM column type incompatible | soft `orm_type_mismatch` (values pass through untyped on read) |
| TYPE_CHANGE | embedded SQL literal or parameter conflicts (the T-SQL rules of §5.1) | **hard** `literal_type_conflict` / soft `param_type_conflict` |
| TYPE_CHANGE with `implicit_nullability_change` or `nullability_relaxed` | non-nullable C# property (value type, or `string` without `?`) | soft `nullable_mismatch` |
| NULLABILITY_TIGHTENED | app write that may store NULL (nullable property written, or a NULL literal/parameter in embedded SQL) | soft `null_write_risk` |
| OBJECT_REDEFINED (proc) | passes a removed parameter, or omits a new parameter without a default | **hard** `signature_change` |
| OBJECT_REDEFINED (proc) | positional argument count ≠ new parameter count (`callproc`, positional `EXEC`) | **hard** `param_count_mismatch` |
| OBJECT_REDEFINED (proc) | a parameter's type changed | soft `param_type_conflict` |
| OBJECT_REDEFINED (proc / view) | reads a result-set or view column by name that was removed | **hard** `output_column_removed` |
| hard callee proc / view / function | `app_calls_proc` / `app_reads` | **hard** (no TRY/CATCH softening for app code in v1) |
| soft callee | affected result-set column or output parameter read | soft `result_set_type_change` / data |
| any | only 0.5 (heuristic) edges reach the node | at most soft, `needs_review` |

**Invariant.** SQL-node hops, severities, blockers and paths are identical with and without application files.
SQL impact scores may shift slightly, because HITS hub values are renormalized.

### 10.5 HITS, Qdrant & LLM triage
- **HITS:** see §4.3.
- **Qdrant:**
  - see §4.5
  - an app node's document text is its source (method, function or class), chunked on statement boundaries
    like SQL, with `search_document:` prefixes
- **Prompt** (`prompts.py`, `PROMPT_VERSION = "audit-v2"`):
  - The app template system prompt names the language and asks whether this C#/Python code fails or changes
    behaviour after the migration.
  - User message:
    - the Batch 2 statement
    - the effective table DDL
    - the **sliced app code** (line-numbered)
    - Known facts:
      - mappings: property ↔ column, CLR/ORM type vs. new type
      - embedded SQL with its resolved refs and lines
      - parameter bindings vs. the new signature
      - the callee's predicted severity
      - the upstream path
      - the heuristic flags
- **Slicer** (`slicer.py`; statements come from `code/models.CodeStatement` spans):
  - always keep the class/method/function signatures, ORM attributes and mapped property declarations, and
    `using`/`import` lines for the data-access libraries
  - keep every statement with a resolved ref to the target, every `SqlParameter` / `DynamicParameters.Add` /
    `cursor.execute` / `callproc` block, and ±15 context lines
  - same 4,500-token budget and degradation ladder as §9.4
- **AuditVerdict** adds `suggested_app_fix: str | None`.
  - C# fixes are checked with tree-sitter (no `ERROR` nodes), Python fixes with `ast.parse`. Failures are
    flagged `app_fix_unparsed`, shown with a caution.
  - SQL candidates leave it null.
- **Audit queue priority:** unchanged (§9.5). App nodes with `needs_review` go first.

### 10.6 Fixtures (`tests/fixtures/app/`) & expected outcomes (`expected/app_b2_*.json`)

**`csharp/OrderRepository.cs`**
```csharp
using System.ComponentModel.DataAnnotations.Schema;
using System.Data;
using Dapper;
using Microsoft.Data.SqlClient;
using Microsoft.EntityFrameworkCore;

namespace SpireSales.Data;

[Table("Orders", Schema = "dbo")]
public class Order
{
    public int OrderId { get; set; }
    public int CustomerId { get; set; }
    [Column("Status")]
    public string OrderStatus { get; set; } = "Open";          // property name differs from the column
    public decimal SubTotal { get; set; }
    public DateTime OrderDate { get; set; }
}

public class Customer                                           // mapped by the fluent API below
{
    public int CustomerId { get; set; }
    public string CustomerCode { get; set; } = "";
    public string Name { get; set; } = "";
    public string? Email { get; set; }
}

public class SalesContext : DbContext
{
    public DbSet<Order> Orders => Set<Order>();
    public DbSet<Customer> Customers => Set<Customer>();

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Customer>().ToTable("Customers", "dbo");
        modelBuilder.Entity<Customer>().Property(c => c.Name).HasColumnName("FullName");
    }
}

public class OrderRepository
{
    private readonly SalesContext _db;
    private readonly string _connectionString;

    public OrderRepository(SalesContext db, string connectionString)
    {
        _db = db;
        _connectionString = connectionString;
    }

    // EF Core LINQ: whole-entity read + literal predicate
    public Task<List<Order>> GetOpenOrdersAsync() =>
        _db.Orders.Where(o => o.OrderStatus == "Open").ToListAsync();

    // EF Core raw SQL, interpolated: SELECT * materialized into Customer
    public Task<List<Customer>> FindByCodeAsync(string code) =>
        _db.Customers.FromSqlInterpolated($"SELECT * FROM dbo.Customers WHERE CustomerCode = {code}").ToListAsync();

    // EF Core raw SQL write with a positional placeholder
    public Task<int> CloseOrderAsync(int orderId) =>
        _db.Database.ExecuteSqlRawAsync("UPDATE dbo.Orders SET Status = 'Closed' WHERE OrderId = {0}", orderId);

    // ADO.NET inline SQL, verbatim multi-line string
    public int CountShipped()
    {
        using var conn = new SqlConnection(_connectionString);
        using var cmd = new SqlCommand(@"
            SELECT COUNT(*)
            FROM dbo.Orders AS o
            WHERE o.Status = 'Shipped'", conn);
        conn.Open();
        return (int)cmd.ExecuteScalar();
    }

    // Dapper stored procedure with DynamicParameters (incl. OUTPUT)
    public async Task<int> ProcessBatchAsync(string status)
    {
        await using var conn = new SqlConnection(_connectionString);
        var p = new DynamicParameters();
        p.Add("@Status", status);
        p.Add("@LastStatus", dbType: DbType.String, size: 20, direction: ParameterDirection.Output);
        p.Add("@ProcessedCount", dbType: DbType.Int32, direction: ParameterDirection.Output);
        await conn.ExecuteAsync("dbo.usp_ProcessOrderBatch", p, commandType: CommandType.StoredProcedure);
        return p.Get<int>("@ProcessedCount");
    }

    // Dapper stored procedure with an anonymous parameter object
    public async Task<IEnumerable<dynamic>> SearchCustomersAsync(string pattern)
    {
        await using var conn = new SqlConnection(_connectionString);
        return await conn.QueryAsync("dbo.usp_SearchCustomers",
            new { NamePattern = pattern, SortColumn = "Email" },
            commandType: CommandType.StoredProcedure);
    }

    // ADO.NET stored procedure + SqlParameter + reader by column name
    public async Task<string?> GetCurrentStatusAsync(int customerId)
    {
        await using var conn = new SqlConnection(_connectionString);
        await using var cmd = new SqlCommand("dbo.usp_GetCustomerStatusReport", conn)
        {
            CommandType = CommandType.StoredProcedure
        };
        cmd.Parameters.Add(new SqlParameter("@CustomerId", SqlDbType.Int) { Value = customerId });
        await conn.OpenAsync();
        await using var reader = await cmd.ExecuteReaderAsync();
        return await reader.ReadAsync() ? (string)reader["CurrentStatus"] : null;
    }
}
```

**`python/order_service.py`**
```python
"""Order service: SQLAlchemy models + raw DB-API access to SpireSales (Spire app-code fixture)."""
from __future__ import annotations

import pymssql
import pyodbc
from sqlalchemy import Column, Integer, Numeric, String, text
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class Order(Base):
    __tablename__ = "Orders"
    __table_args__ = {"schema": "dbo"}

    order_id = Column("OrderId", Integer, primary_key=True)
    customer_id = Column("CustomerId", Integer, nullable=False)
    status = Column("Status", String(20), nullable=False)
    sub_total = Column("SubTotal", Numeric(12, 2), nullable=False)


class OrderSummary(Base):
    __tablename__ = "OrderSummary"
    __table_args__ = {"schema": "dbo"}

    order_id = Column("OrderId", Integer, primary_key=True)
    current_status = Column("CurrentStatus", String(20), nullable=False)
    status_rank = Column("StatusRank", Integer, nullable=False)


def latest_status(session: Session, order_id: int) -> str:                  # ORM whole-entity read
    return session.get(Order, order_id).status


def open_orders(session: Session, customer_id: int):                        # text(), adjacent literals
    return session.execute(
        text("SELECT o.OrderId, o.Status FROM dbo.Orders AS o "
             "WHERE o.Status <> 'Closed' AND o.CustomerId = :customer_id"),
        {"customer_id": customer_id},
    ).all()


def orders_by_status(conn: pyodbc.Connection, status: str) -> list[str]:   # EXEC + row accessor
    cur = conn.cursor()
    cur.execute("EXEC dbo.usp_GetOrdersByStatus @Status = ?", status)
    return [row.Status for row in cur.fetchall()]


def refresh_rankings(conn: pyodbc.Connection) -> None:                     # ODBC call escape
    conn.cursor().execute("{CALL dbo.usp_RefreshStatusRanking}")


def mark_shipped(conn: pyodbc.Connection, order_ids: list[int]) -> int:   # f-string write
    placeholders = ", ".join("?" for _ in order_ids)
    sql = f"UPDATE dbo.Orders SET Status = 'Shipped' WHERE OrderId IN ({placeholders})"
    cur = conn.cursor()
    cur.execute(sql, *order_ids)
    return cur.rowcount


def customer_report(conn: pyodbc.Connection, customer_id: int):            # concatenation + local constant
    table = "dbo.OrderSummary"
    sql = "SELECT CurrentStatus, StatusRank FROM " + table + " WHERE CustomerId = ?"
    return conn.cursor().execute(sql, customer_id).fetchall()


def search_customers(conn: pymssql.Connection, pattern: str, sort: str = "FullName"):   # positional callproc
    cur = conn.cursor()
    cur.callproc("dbo.usp_SearchCustomers", (pattern, sort))
    return cur.fetchall()
```

**Expected graph facts** (`app_b2_*.json` also carries these as `graph` assertions):

C# mappings:
- `cs_class Order` maps `dbo.orders` and its columns `orderid`, `customerid`, `status` (through `OrderStatus`,
  `mapping=attribute`), `subtotal` and `orderdate`.
- `cs_class Customer` maps `dbo.customers`, `customerid`, `customercode`, `fullname` (through `Name`,
  `mapping=fluent`) and `email`. It does **not** map `loyaltytier` or `createdat`.

C# methods:
- `GetOpenOrdersAsync`: `app_reads` on every `Order` column, `whole_entity`; literal comparison on `status`.
- `FindByCodeAsync`: `app_reads` on every `dbo.customers` column, `select_star_entity`.
- `CloseOrderAsync`: `app_writes` on `orders.status`.
- `CountShipped`: `app_reads` on `orders.status`, with a line in the `.cs` file equal to the `WHERE` line.
- `ProcessBatchAsync`: `app_calls_proc` from `usp_processorderbatch`, `param_bindings`
  `{@status, @laststatus, @processedcount}`.
- `SearchCustomersAsync`: `app_calls_proc` from `usp_searchcustomers`, `param_bindings`
  `{@namepattern, @sortcolumn}`.
- `GetCurrentStatusAsync`: `app_calls_proc` from `usp_getcustomerstatusreport`, plus a 0.5 `app_reads` from
  `ocol:dbo.usp_getcustomerstatusreport.rs1.currentstatus`.

Python:
- `py_class Order` and `py_class OrderSummary` map their tables and columns.
- `latest_status`: `app_reads` on the `Order` columns, `whole_entity`.
- `open_orders`, `mark_shipped`, `customer_report`: embedded SQL (0.85), resolved.
- `orders_by_status`: `app_calls_proc` from `usp_getordersbystatus` (0.85), plus a 0.5 `app_reads` from
  `ocol:…getordersbystatus.rs1.status`.
- `refresh_rankings`: `app_calls_proc` (0.85).
- `search_customers`: `app_calls_proc` (1.0), `positional_args = 2`.

Weights and containers:
- `confidence_source` weights are exactly 1.0, 0.85 and 0.5 as listed.
- `app_contains`: `OrderRepository` → its 7 methods; `order_service` → 2 classes and 7 functions.

**Expected cascades.** Only app nodes are listed. The SQL part equals the existing `b2_*.json`.

Event: 01_drop_loyaltytier

| Hop | App node | Severity / flags |
| --- | --- | --- |
| 1 | `cs_method …FindByCodeAsync` | soft · `select_star_entity`, needs_review |

- Forbidden: `cs_class Customer`, `GetOpenOrdersAsync`, every Python node.
- LLM golden: `FindByCodeAsync` → FALSE_POSITIVE.

Event: 03_rename_status

| Hop | App node | Severity / flags |
| --- | --- | --- |
| 1 | `cs_class Order` | hard · `mapped_column_missing` |
| 1 | `cs_method …GetOpenOrdersAsync` | hard · `mapped_column_missing` (whole entity + predicate) |
| 1 | `cs_method …CloseOrderAsync`, `…CountShipped` | hard (embedded SQL names `Status`) |
| 1 | `py_class order_service.Order`, `py_function …latest_status` | hard · `mapped_column_missing` |
| 1 | `py_function …open_orders`, `…mark_shipped` | hard |
| 2 | `cs_method …ProcessBatchAsync` | hard · call (`usp_processorderbatch` hard) |
| 2 | `py_function …orders_by_status`, `…refresh_rankings` | hard · call |

- Forbidden: `SearchCustomersAsync`, `FindByCodeAsync`, `GetCurrentStatusAsync`, `search_customers`,
  `customer_report`, `py_class OrderSummary`, `cs_class Customer`.

Event: 05_misc, third event (`ALTER PROCEDURE dbo.usp_SearchCustomers`, `@SortColumn` removed)

| Hop | App node | Severity / flags |
| --- | --- | --- |
| 1 | `cs_method …SearchCustomersAsync` | hard · `signature_change` (passes `@SortColumn`) |
| 1 | `py_function …search_customers` | hard · `param_count_mismatch` (2 positional → 1 parameter) |

- No other app nodes.
- LLM golden: `search_customers` → HARD_BREAK.

Event: 06_status_to_int

| Hop | App node | Severity / flags |
| --- | --- | --- |
| 1 | `cs_class Order` | hard · `clr_type_mismatch` (`string OrderStatus` ↔ `int`), `nullable_mismatch` |
| 1 | `cs_method …GetOpenOrdersAsync` | hard · `clr_type_mismatch`, `literal_type_conflict` (`"Open"`) |
| 1 | `cs_method …CountShipped` | hard · `literal_type_conflict` (the `WHERE` line) |
| 1 | `cs_method …CloseOrderAsync` | hard · `literal_type_conflict` (`'Closed'`, write) |
| 1 | `py_class order_service.Order`, `py_function …latest_status` | soft · `orm_type_mismatch` |
| 1 | `py_function …open_orders`, `…mark_shipped` | hard · `literal_type_conflict` |
| 2 | `cs_method …ProcessBatchAsync`, `py_function …refresh_rankings` | hard · call |
| 2 | `py_function …orders_by_status` | soft · `result_set_type_change` via `rs1.status`, needs_review |
| 2 | `py_function …customer_report`, `py_class order_service.OrderSummary` | soft · upstream data (`ordersummary.currentstatus`) |
| 3 | `cs_method …GetCurrentStatusAsync` | soft · via affected `rs1.currentstatus` of `usp_getcustomerstatusreport` (hop 2, data), needs_review |

- Forbidden: `SearchCustomersAsync`, `FindByCodeAsync`, `search_customers`, `cs_class Customer`.
- LLM golden: `cs_class Order` → HARD_BREAK.

**New `audit_cases`:**
- `app_cs_clr_type_mismatch` (b2_06 × `cs_class Order`)
- `app_py_signature_change` (b2_05c × `search_customers`)
- `app_cs_select_star_fp` (b2_01 × `FindByCodeAsync`)

### 10.7 `tests/test_app_code_scanner.py`

- **A. TestTreeSitterContract:** the pinned grammar's node types are used for:
  - attributes, properties and invocations
  - object initializers and lambdas
  - verbatim, interpolated and raw strings
  - file-scoped namespaces
- **B. TestCSharpMappings:**
  - `[Table]`/`[Column]`, fluent `ToTable`/`HasColumnName` and convention mappings
  - the `DbSet<T>` → entity map
  - ids keep their case, overload suffixes, exact lines
- **C. TestCSharpDataAccess:**
  - Dapper (`DynamicParameters` and anonymous objects), `SqlCommand` + `CommandType`, `SqlParameter`
  - `FromSqlRaw`/`FromSqlInterpolated`/`ExecuteSqlRaw`
  - verbatim multi-line line mapping, raw `"""` strings, `+`/`const` concatenation
  - LINQ lambda binding and the reader-accessor heuristic
- **D. TestPythonMappings:** SQLAlchemy `Column`/`mapped_column`/`__table_args__`; Django `Meta.db_table` and
  `db_column`; SQLModel `table=True`; a plain dataclass is **not** mapped.
- **E. TestPythonDataAccess:**
  - every placeholder style (`?`, `%s`, `%(n)s`, `:n`, `{expr}`) and that they produce no literal conflicts
  - adjacent-literal concatenation and local constant propagation
  - name-position holes → `dynamic_unresolved`
  - ODBC `{CALL}`, `callproc` positional count, the row-accessor heuristic
- **F. TestAppGraph:**
  - no phantom SQL nodes; `app_*` edges only SQL → app; exact weights
  - `app_contains` structure; excludes honoured (a `Migrations/` file is ignored)
  - with no app files the graph is identical to today's
- **G. TestAppCascade:**
  - parametrized over `expected/app_b2_*.json`: hops, severities, flags, required/forbidden, `upstream_kind`
  - SQL-node hops and severities are **identical** with and without app files, for all 9 events
- **H. TestAppRanking:**
  - hub(`cs_class …OrderRepository`) > each of its methods' hubs and > hub(`usp_writeauditentry`)
  - hub(`py_module order_service`) > each of its functions' hubs
  - `table:dbo.orders` stays the top authority
  - the SQL-only `hits_scores.json` is unchanged
- **I. TestAppIndexAndAudit:**
  - Qdrant payloads and filters by `language` / `object_type`
  - the app prompt contains the slice and facts (mapping and binding facts; no callee SQL)
  - the slicer keeps signatures, attributes and `SqlParameter`/`execute` blocks within budget
  - canned verdicts with `suggested_app_fix` parse; `app_fix_unparsed`
  - the cache key changes with `audit-v2`

Also, in `test_api_ui.py`:
- mixed upload; 415 (`.js`); 400 (app-only Batch 1)
- app counts, `languages=` search filter, app node card
- static ids `search-languages`
- E2E step 9: upload Batch 1 with `tests/fixtures/app/**`, then on b2_06 the Hop 1 column shows `C#` and `Py`
  badges, and the inspector on `CountShipped` shows highlighted C# with the `WHERE` line marked

### 10.8 Limitations (v1)
- No app → SQL data paths: values written by app code are not traced into SQL readers.
- No intra-application call graph: method → method calls are not followed.
- No TRY/CATCH softening in application code.
- C# generics, reflection and runtime-built SQL beyond local constant propagation become `needs_review` or are
  missed.
- Only tree-sitter-c-sharp and stdlib `ast` are used: no Roslyn semantic model, no type checker.

---

## 11. Visual blast-radius graph & vector proximity map

**Constraints:**
- Keep the zero-build vanilla UI.
- Graph rendering uses **Cytoscape.js vendored under `static/vendor/`**.
  - Versions are pinned at M16 start, with `vendor/MANIFEST.json` `{file, version, sha256, license}` and the
    LICENSE files. Vendored files must have a permissive license (a test rejects GPL / AGPL).
  - `index.html` loads `/static/vendor/cytoscape.min.js` before `app.js`.
  - **No SVG export** (decided at M16): the `cytoscape-svg` extension is GPLv3, which cannot ship inside this MIT
    project. PNG export and Copy Mermaid cover sharing a picture and a diffable text.
- **No CDN or network URL anywhere**, so offline and air-gapped use keep working.

### 11.1 Graph-view payload — `GET /api/events/{id}/graph-view` (`api/graph_view.py`)

`/blast-radius` stays unchanged, so the hand-authored expected-JSON tests are unaffected.

**Query params:**
- `max_hops`, `decay`, `data_paths`, as for `/blast-radius`
- `layers=tsql,csharp,python`
- `path_kinds=schema,data,call,app`
- `severities=blocker,hard,soft,false_positive,pending`
- `via=true|false` (show intermediate ocols, persisted columns and synonyms)

Filters apply on the server, so the drawn graph and the **Mermaid text always match**.

```jsonc
{ "event": {…},
  "nodes": [{ "id", "label", "layer": "mutation|tsql|csharp|python",
              "asset_kind": "table|column|ocol|view|func|proc|trigger|constraint|synonym|cs_class|cs_method|py_module|py_class|py_function",
              "hop": 0, "severity": "blocker|hard|soft|false_positive|pending|none", "severity_source": "llm|heuristic",
              "is_seed": false, "is_blocker": false, "is_via": false,
              "impact_score": 0.0, "hits_authority": 0.0, "hits_hub": 0.0, "size": 0.0,
              "file_path": "…", "start_line": 0, "path_kind": "schema|data|call|app", "upstream_kind": null,
              "best_path": ["column:dbo.orders.status", "…"] }],
  "edges": [{ "id", "source", "target", "path_kind": "schema|data|call|app",
              "edge_kind": "reads|invokes|schema_bound|computes|derives|exec_by|app_reads|app_writes|app_calls_proc|app_maps_entity|blocks",
              "label": "o.Status → dbo.orders.status (line 58)", "weight": 1.0, "is_blocker": false }],
  "mermaid": "flowchart LR\n…",
  "counts": { "nodes": 0, "edges": 0, "by_layer": {}, "by_severity": {} },
  "params": {…} }
```

**Nodes:**
- the **seed** (the event target, hop 0, layer `mutation`)
- **blockers** (hop 0, `is_blocker`, severity `blocker`)
- every radius node
- with `via=true`, the intermediate path nodes (`is_via`, in their consumer's lane)

**Severity:**
- An LLM verdict, when present, wins: `HARD_BREAK` → hard, `SOFT_IMPACT` → soft, `FALSE_POSITIVE` →
  false_positive, `pending_ollama` → pending.
- Otherwise the heuristic is used.
- `severity_source` says which.

**Size:**
- entities: `hits_authority`; programs and app nodes: `impact`
- min-max normalized to 0–1 within the view; the UI maps that to 24–64 px

**Edges:**
- the consecutive node pairs of every kept path, deduplicated
- plus `seed → blocker` edges (`edge_kind = blocks`, `is_blocker = true`)
- `path_kind` by graph edge kind:
  - `reads`, `invokes`, `schema_bound`, `computes`, `references`, `produces` → schema
  - `derives` into a persisted column, and the following read → data
  - `exec_by` → call
  - `app_*` → app

**Labels:**

| Edge | Label |
| --- | --- |
| reads | the alias binding from `resolved_refs`, plus the line (`o.Status → dbo.orders.status (line 58)`) |
| call | `EXEC line 101` (call-site lines; `in TRY` when caught) |
| data | `by usp_processorderbatch via #temporders` |
| app | the API and file line (`SqlCommand · OrderRepository.cs:63`, `cursor.execute · order_service.py:40`) |
| blocker | the blocker reason |

**`best_path`:** the shortest path from the seed to the node, with ties broken by highest weight, for path
highlighting.

**Mermaid** (`flowchart LR`, built by `graph_view.to_mermaid`):
- one `subgraph` per lane: `Seed`, `Hop 1`, `Hop 2`, `Hop 3+`
- ids sanitized to `n0`, `n1`, …; labels in `"…"` with `#quot;` escaping
- node shapes:

  | Asset | Mermaid shape |
  | --- | --- |
  | table / column | `[("…")]` cylinder |
  | view / func | `{"…"}` rhombus |
  | proc / trigger | `{{"…"}}` hexagon |
  | constraint | `>"…"]` |
  | C# | `["C# …"]` |
  | Python | `(("Py …"))` |

- edge styles:

  | Path kind | Mermaid edge | `linkStyle` |
  | --- | --- | --- |
  | schema | `-->` | — |
  | data | `-.->` | `stroke-dasharray:6 4` |
  | call | `-.->` | `stroke-dasharray:2 3` |
  | app | `==>` | — |
  | blocker | `--x` | — |

  Edge labels are `-- "label" -->` forms, truncated to 60 characters.
- `classDef hard`, `soft`, `fp`, `pending` and `blocker` with the UI colours, assigned with `class nX hard`.
- More than 200 nodes: the highest-impact 200 are kept, plus a `%% truncated: N more nodes` comment.

### 11.2 Vector map — `GET /api/events/{id}/vector-map?related=3&limit=150` (`vector/projection.py`)

**Members:**
- the radius nodes, the blockers and the seed's table
- plus up to `related` nearest neighbours per member, from a cosine search in Qdrant with the member's stored
  vector, deduplicated
- capped at `limit` (members first, then neighbours by similarity)

**Vectors:** `QdrantStore.scroll(with_vectors=True)` by point id. Chunked documents use the mean of their
chunks, L2-normalized. Members without a vector are listed in `missing`.

**Projection, numpy only:**
- `pca_2d`:
  - SVD of the centred, normalized matrix
  - sign convention: each component's largest-absolute loading is positive
  - returns `explained_variance`
- `kmeans`:
  - on the full normalized vectors
  - `k = clamp(round(sqrt(n/2)), 2, 6)`
  - k-means++ seeding, `seed = 42`, at most 100 iterations
- Output is deterministic for the same inputs. Results are cached per `(event, index revision, params)`.

**Cluster label:** the most common table among members' `reads_tables`/`writes_tables`, plus the dominant
layer (e.g. `dbo.orders · PROC`).

**Coupling:** `semantic_only = true` for a point outside the radius whose cosine similarity to its nearest
radius member is ≥ `vector_map.coupling_threshold` (default 0.75; env `SPIRE_VECTOR_COUPLING`). It marks a
candidate for semantic coupling without an AST edge, such as duplicated logic or SQL built at run time.

```jsonc
{ "event_id": "…",
  "points": [{ "node_id", "label", "layer": "tsql|csharp|python", "asset_kind", "x": 0.0, "y": 0.0, "cluster": 0,
               "in_radius": true, "hop": 1, "severity": "hard",
               "nearest_in_radius": "proc:…", "similarity": 0.83, "semantic_only": false }],
  "clusters": [{ "id": 0, "label": "dbo.orders · PROC", "size": 7, "centroid": [0.1, -0.2] }],
  "explained_variance": [0.41, 0.18], "missing": ["…"], "notice": null }
```

**Degraded mode:** always 200, with `points: []` and a clear `notice`, when:
- the index is empty or indexing was skipped
- Qdrant is unreachable
- fewer than 3 members have vectors (Ollama offline, so embeddings are pending)

When only some vectors are missing: "N objects have no embedding yet; they appear once Ollama is back."

### 11.3 UI (`static/`)

The Cascade view gains sub-tabs **Cards | Graph | Vector map** (`#cascade-tabs`). Cards stays the
keyboard-accessible equivalent.

**Graph tab (`#graph-view`).**

Toolbar (`#graph-toolbar`):
- layout toggle: **Swimlane** (default) / **Radial**
- layer chips: T-SQL / C# / Python
- path-kind chips: schema / data / call / app
- severity chips: Blockers / Hard break / Soft impact / False positive & pending
- `max_hops` slider (1–6)
- "via nodes" toggle
- `#export-png`, `#copy-mermaid`

Any filter change refetches `graph-view`.

Layouts are deterministic, computed in `app.js` and applied as a Cytoscape `preset`:
- **Swimlane.** Columns are Mutation seed | Hop 1 | Hop 2 | Hop 3+.
  - Blockers stack under the seed, because they stop the statement itself.
  - Within a lane, nodes are ordered by the barycenter of their parents' rows, with ties broken by impact
    descending.
  - Lane headers are drawn as background labels.
- **Radial.** The seed sits at the centre, with concentric rings for Hop 1, Hop 2 and Hop 3+.
  - Each node's angle comes from a barycentric sort on its parents' angles, so edges stay short.
  - Ring radius grows with ring size.
  - An optional **Relax** toggle runs Cytoscape `cose` (`randomize:false`, `animate:false`) for exploration.

Node encoding:

| Asset | Shape |
| --- | --- |
| table / column | `barrel` (cylinder) |
| view / func | `diamond` |
| proc / trigger | `hexagon` |
| constraint | `tag` |
| C# class / method | `round-rectangle`, with a "C#" badge in the label |
| Python module / class / function | `ellipse`, with a "Py" badge |
| seed | larger, with a thick accent border |

- **Colours:**
  - red: blocker or hard (blockers get a double border)
  - amber: soft
  - slate: false positive or pending
  - read from the CSS custom properties and re-read on theme toggle
- **Size:** `size` maps to 24–64 px.

Edge encoding:

| Path kind | Style |
| --- | --- |
| schema | solid |
| data | dashed, with an animated `line-dash-offset` (static under `prefers-reduced-motion`) |
| call | dotted |
| app | bold double: width 5, with a background-coloured centre `line-outline` |
| blocker | red, with an `x` target arrow |

Edges have arrows. Labels show on hover and on highlighted paths.

**Inspector sync.**
- Clicking a radius node calls the existing `openInspector(node)`.
- Clicking the seed, a blocker or a via node opens its Explore card.
- The clicked node's `best_path` nodes and edges get class `on-path`, with their labels shown. Everything else
  dims.
- Esc or a background click clears the highlight.
- Selecting a card in the Cards tab highlights the same path when the Graph tab is opened.

**Export.**
- `cy.png({full: true, scale: 2, bg})` → `spire-<event>-blast-radius.png`
- **Copy Mermaid** copies the server's `mermaid` string.

**Accessibility.** The canvas container has an `aria-label` and a live text summary ("23 nodes · 2 blockers ·
9 hard · 4 C# · 6 Python"). The toolbar uses real buttons and inputs.

**Test hook:** `window.__spire = { graph: cy, vectorMap: cy2 }`.

**Vector map tab (`#vector-map`).**
- A second Cytoscape instance with `preset` positions from (x, y), scaled to the panel.
- Same shapes by asset kind; **colour by layer** (T-SQL, C#, Python).
- Halo (`underlay`) on `in_radius` points; a dashed outline on `semantic_only` points.
- A legend lists the clusters, and clicking a cluster dims the others.
- Hovering shows the label, layer, cluster and the similarity to the nearest radius member.
- Clicking opens the inspector (radius members) or the Explore card (others).
- The `notice` shows as a banner.

### 11.4 Tests

**`test_api_ui.py` group D, TestGraphView** (fake services; Batch 1 = SQL + `tests/fixtures/app/**`; full
migration):
- **b2_06 payload:**
  - layers ⊇ {mutation, tsql, csharp, python}
  - every edge endpoint is a node
  - node fields complete (`id`, `label`, `layer`, `asset_kind`, `hop`, `severity`, `impact_score`,
    `hits_authority`, `hits_hub`, `file_path`, `start_line`)
  - 2 blocker edges
  - hops equal `/blast-radius`
- **Path kinds:**
  - `usp_processorderbatch → usp_runnightlybatch` is `call`
  - `ordersummary.currentstatus → usp_getcustomerstatusreport` is `data`
  - the edge into `usp_refreshstatusranking` is labelled with the `o.Status` binding
  - `→ cs_method …CountShipped` is `app`, labelled with `OrderRepository.cs:`
  - `→ py_function …mark_shipped` is `app`
- **Filters:**
  - `layers=csharp` keeps only the seed, blockers and C# nodes
  - `severities=hard` keeps only hard nodes, the seed and blockers
  - `path_kinds=app` keeps only app edges
  - the Mermaid text shrinks accordingly
- **`best_path`:** starts at the seed and ends at the node; each step is an edge in the payload.
- **Mermaid validity** (structural check of the emitted subset):
  - the first line is `flowchart LR`
  - balanced `subgraph`/`end`
  - every link endpoint declared
  - ids match `n\d+`
  - no unescaped `"` inside labels
  - `linkStyle` indexes within the link count
  - every `class` assignment refers to a `classDef`
- **Optional:** with the `mermaid` marker, `mmdc` renders the string without error.

**Group E, TestVectorMap:**
- In-memory Qdrant and hash embedder:
  - keys and shapes
  - every radius member is present with `in_radius`
  - coordinates are identical across two calls
  - clusters ≥ 2 with labels
  - `nearest_in_radius` refers to a radius member
- Ollama-offline ingest (embeddings pending): `points == []` with a notice.
- Index cleared: a notice.
- Unit tests of `pca_2d` / `kmeans` on synthetic two-blob vectors:
  - the blobs separate on PC1 into 2 clusters
  - the sign convention holds
  - deterministic

**Group B additions (static):**
- Every `static/vendor/` file is listed in `MANIFEST.json`, its sha256 matches, and its LICENSE file exists.
- `index.html` loads scripts only from `/static/`.
- **No network URLs** in any static or vendor file. Forbidden:
  - `//cdn`
  - `src="http`, `href="http`
  - `fetch("http` / `fetch('http`
  - `import … from "http`
  - `url(http`

  XML namespace strings (`http://www.w3.org/…`) and LICENSE text are allowed.
- New landmark ids: `cascade-tabs`, `graph-view`, `graph-toolbar`, `vector-map`, `export-png`,
  `copy-mermaid`, `search-languages`.

**Group C, Playwright E2E** (continues after step 9, b2_06 with app fixtures):
- **Step 10, Graph tab:**
  - `window.__spire.graph.nodes()` has layers `tsql`, `csharp` and `python`
  - turning off the C# chip removes every `cs_*` node
  - Hard alone leaves only red nodes, plus the seed and blockers
  - clicking `cs_method …CountShipped` opens the inspector on it and marks its `best_path` as `on-path`
  - Radial puts the seed at the centre
  - Export PNG downloads a file with a PNG signature
  - Copy Mermaid puts text starting with `flowchart LR` on the clipboard
- **Step 11, Vector map tab:**
  - points render
  - halos count = radius members present
  - clicking a radius point opens the inspector

### 11.5 Manual checklist additions (§8.4)
- With real services:
  - Swimlane and Radial readability on b2_06 with the app fixtures
  - dark-theme colours
  - PNG exports open correctly
  - the Mermaid text renders in a GitHub PR preview
- On the vector map, check whether `semantic_only` points are plausible couplings with the real embeddings.
