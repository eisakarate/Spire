# Spire → T-SQL Change-Impact Cascade Analyzer — Plan

## Context

Spire today is a proof-of-concept Co-HITS document search engine (`src/prototype/`). It turns a text corpus into a weighted document↔keyword bipartite graph, ranks it with Co-HITS, and projects the top results into a document↔document graph. One README goal is to parse `*.sql` DDL into database entities. This plan reuses the same idea (bipartite graph + HITS-family ranking) on a concrete problem: **given a baseline T-SQL schema (Batch 1) and a migration script (Batch 2), find every downstream object the migration blocks, breaks or changes, rank them, and have a local LLM decide which breaks are real.** The graph is built from sqlglot ASTs with a scope-aware symbol table, Qdrant provides semantic search, Ollama `qwen3:8b` audits the results, and a FastAPI backend serves a vanilla HTML/CSS/JS UI.

Two kinds of breakage are reported separately throughout:
- **BLOCKER**: the Batch 2 statement itself fails at deploy time. Causes: a `SCHEMABINDING` dependent, or a DEFAULT/CHECK constraint, computed column, index or key on the column.
- **Runtime impact** (`HARD_BREAK` / `SOFT_IMPACT` / `FALSE_POSITIVE`): the statement succeeds, but dependents fail or change behaviour.

Impact travels three ways, and every path is labelled `path_kind`:
- **schema**: object reads/writes, functions, views
- **data**: values flowing through temp/staging tables into persisted columns that other objects read
- **call**: a callee proc breaking propagates to the procs that call it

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
| Ollama | **v0.40.20, native**, running on :11434. `qwen3:8b` (Q4_K_M, 5.23 GB, digest `500a1f067a9f`) and `nomic-embed-text:latest` (F16, 0.27 GB, digest `0a109f422b47`) are pulled. Baseline metrics are in the notes log (§7) | re-check with `python -m scripts.setup_env --warmup` once M0 lands |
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
  config.py                         # Pydantic Settings: AppSettings{ollama, qdrant, cascade, api} (§9.1)
  __main__.py                       # CLI: analyze <batch1...> --migration <batch2...> [--json]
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
  vector/  embedder.py  qdrant_store.py  fake.py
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
  api/     app.py  state.py  jobs.py  routes_{ingest,search,impact,audit,health}.py
  static/  index.html  styles.css  app.js
tests/
  conftest.py
  fixtures/batch1/*.sql  fixtures/batch2/*.sql  fixtures/audit_cases/*.json  fixtures/expected/*.json
  test_tsql_parser.py  test_cascade_engine.py  test_hybrid_auditor.py  test_api_ui.py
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
- **Triggers**: `inserted`/`deleted` → the parent table; `UPDATE(col)` → clause `update_check`; a `fires` edge.

---

## 4. Contracts

### 4.1 Canonical identifiers
- Strip `[]` and `""` quoting and lowercase everything. A missing schema becomes `dbo`. A 3-part name is local when its db equals the current database, otherwise external. 4-part names are external.
- Ids:
  - `table:` `column:` `view:` `proc:` `func:` `trigger:` `constraint:` `synonym:` `temp:##x`
  - `ocol:` (view/TVF column `ocol:dbo.v.col`, result set `ocol:dbo.p.rs1.col`, output param `ocol:dbo.p.@x`)

### 4.2 Graph schema (`nx.MultiDiGraph`; edge key = kind; direction = **provider → consumer**)
**Node attributes**
- **All nodes:** `id`, `kind`, `partition` (`entity` = table/column/ocol/temp; `program` = view/proc/func/trigger/constraint; `alias` = synonym), `name`, `schema`, `database`, `external`, `source_file`, `start_line`, `end_line`, `definition`, `hits_authority`, `hits_hub`, `unresolved_refs`.
- **column:** `data_type`, `nullable`, `is_pk`, `is_computed`, `computed_expr`, `persisted`.
- **ocol:** `ocol_kind` (view|tvf|result_set|output_param), `ordinal`, `rs_index`, `data_type`.
- **func:** `func_type`, `params`, `return_type`.
- **proc:** `params`, `result_sets` (count), `rs_wildcard`.
- **view / func:** `schemabound`.
- **programs:** `has_select_star`, `has_dynamic_sql`, `uses_temp_tables`, `uses_table_vars`, `has_insert_exec`, `has_positional_insert`, `uses_synonyms`, `has_try_catch`.
- **synonym:** `target`, `resolved`.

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
| `has_constraint`, `has_column`, `fires`, `fk`/`fk_rev` | as before | |

The core read/write relation is bipartite (entity ↔ program). `invokes` and `exec_by` are typed program→program shortcuts, and ocols keep view/TVF/proc result chains bipartite.

### 4.3 HITS
- Run on the **dependency view** (edges reversed to consumer → provider, except `writes`). `exec_by` is reversed to caller → callee, so orchestrating procs gain hub score.
  - Column-level `has_constraint` is included reversed (a constraint depends on its columns).
  - **Call closure:** a caller also depends on what its callees depend on, at weight 0.5 per call level (up to 4 levels).
- Table authority adds its columns' authority.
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
- keyword: `object_type`, `func_type`, `reads_tables`, `writes_tables`, `reads_columns`, `reads_functions`, `reads_views`, `calls_procs`, `called_by`, `workspace`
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
- **Output**: JSON constrained by Ollama's `format` to `AuditVerdict` (`severity`, `confidence`, `affected_lines`, `reason`, `suggested_tsql_fix`) and validated again with Pydantic. Invalid output → one retry, then status `unparsed`, keeping the heuristic badge (§9.5).
- **Queue**: concurrency 1 by default, ordered by priority = hop decay × HITS authority (§9.5). Progress is streamed over SSE.
- **Cache key**: `(event_id, node_id, model, model_digest, PROMPT_VERSION, options_hash, sha(inputs))`.

### 4.7 REST / SSE API
| Method & path | Purpose |
|---|---|
| `GET /` | UI |
| `GET /api/health` | aggregate status: `{api, qdrant, ollama: "ready"\|"degraded"\|"offline", workspace}` |
| `GET /api/health/ollama` | preflight report (§9.6): reachability, version, models present/resolved, digests, `embedding_length`, `context_length`, loaded models and VRAM, warnings |
| `GET /api/audit/queue` / `POST /api/audit/queue/resume` | queue state (`queued/running/done/pending_ollama/failed`) / resume pending items once Ollama is back |
| `POST /api/batches/1` / `POST /api/batches/2` (multipart `files[]`) | ingestion jobs (409 if Batch 2 comes before Batch 1; 415 if a file is not `.sql`) |
| `GET /api/jobs/{id}/events` SSE | stages split→catalog→resolve→lineage→graph→hits→embed→index→events; `counts`, `warning`, `complete`, `error` |
| `GET /api/summary` | counts, flags, events, top authority/hub |
| `GET /api/search?q=&mode=&types=TABLE,VIEW,PROC,TRIGGER,FUNC,SYNONYM&func_types=&flags=select_star,dynamic_sql,schemabound,insert_exec,positional_insert&limit=` | hybrid search; exact mode also matches synonyms (returned with their target) |
| `GET /api/nodes/{id}`, `/source`, `/call-graph?depth=3` | node card; source with highlights; caller/callee tree with arg bindings |
| `GET /api/events` | event list |
| `GET /api/events/{id}/blast-radius?max_hops=4&decay=0.6&data_paths=false` | `{event, target_authority, blockers, info, hops:{"1":[…],"2":[…],"3+":[…]}, edges}`; each node has `path_kind`, `paths`, `resolved_refs [{line, text, alias, binds_to}]` |
| `GET /api/events/{id}/audit/{node_id}` SSE | one audit. Events: `audit_started`, `severity` (sent early, as soon as the streamed JSON contains it), `reason_delta`, `verdict{AuditRecord}`, `audit_error{kind}` |
| `POST /api/events/{id}/audit-all` → `{job_id}`, progress on `/api/jobs/{id}/events` | queued audits. Events: `queued{order}`, per item the events above, `progress{done,total}`, `pending_ollama{remaining}` |

### 4.8 UI (`static/`, vanilla JS, no build)
- **Ingestion panel**: two drop zones, per-stage progress, count chips (also synonyms, result sets, call edges).
- **Search & explorer**: filters as in §4.7. Node cards show a **call tree** and *Related objects*.
- **Cascade view**:
  - a blocker strip and an info strip
  - Hop 1 / Hop 2 / Hop 3+ columns; cards have a path-kind icon (schema ◆ / data ⇢ / call ↑), impact, A/H, a severity badge and the path breadcrumb
  - hovering a breadcrumb shows alias bindings (`o → dbo.orders`, `CurrentStatus ← o.Status`)
- **Inspector**: the Batch 2 statement next to the candidate definition, with **alias-resolved reference lines highlighted** and a tooltip per line showing the binding. Below them:
  - the streamed `reason` and a **confidence meter**
  - `affected_lines` highlighted in a second colour
  - copyable `suggested_tsql_fix`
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
  | `fk` (constraint events) | schema |
  | `writes→fires`, and whole-table stale-data paths | data; only with `data_paths=true` |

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
- **Call-chain direction**: impact flows **callee → caller only**. A caller's breakage never affects the procs it calls; `usp_writeauditentry` is asserted *not* to be in the radius.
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

- [x] M0 · [x] M1 · [x] M2 · [x] M3 · [x] M4 · [x] M5 · [x] M6 · [ ] M7 · [ ] M8 · [ ] M9 · [ ] M10

**Notes / decisions log**
- 2026-12-01: Prototype frozen; new package `src/spire/`. Env: Python 3.14, Docker daemon not running, Ollama not installed.
- 2026-12-01: Added UDF/SCHEMABINDING rules, blocker pass, fixture/test suite.
- 2026-12-01: Added the Scoped Symbol Table, synonyms, stored-procedure contracts (calls, params, output params, result sets, INSERT…EXEC), call/data path kinds, and fixture scenario b2_06. T-SQL forbids column expressions as EXEC args, so column→callee lineage goes through variables or inherited temps.
- 2026-12-03 **Baseline preflight** (manual, before M0; Ollama 0.40.20):
  - `qwen3:8b` cold load 10.4 s; a 1-token warmup with `think:false` returned `OK` with no `thinking` field.
  - `nomic-embed-text`: 768 dims, context 2048, cold load 1.3 s.
  - A structured-output audit (AuditVerdict schema, 1,984 prompt tokens) took 27.9 s of prompt eval (**71 tok/s**) and generated 174 tokens in 6.4 s (**27 tok/s**), 36.9 s wall in total. The output was valid JSON and parsed.
  - Both models fully in VRAM (GPU, not CPU as assumed). `qwen3:8b` context_length is 40960.
  - Measured 3.06 chars/token, so the default `chars_per_token` becomes 3.0.
  - Observation: on an `UPDATE … SET Status='Shipped'` after `Status → INT`, the model said SOFT_IMPACT (0.95). The heuristic `literal_type_conflict` rule says hard, so the live golden cases may need prompt work or tolerance (M7).
- 2026-12-04 **M6 done.** `vector/embedder.py` (`OllamaEmbedder` over `OllamaClient.embed`, `search_document:`/`search_query:` prefixes, dimension check; `chunk_definition` splits on statement boundaries to ≤ `embed.chunk_tokens`), `vector/fake.py` (`HashEmbedder`, deterministic feature hashing; `SPIRE_FAKE_SERVICES`), `vector/qdrant_store.py` (`QdrantStore`: collection + payload indexes, §9.6 dimension guard raising `DimensionMismatch` and never recreating; §4.5 payloads built from the ranked graph; idempotent uuid5 upsert with stale-point removal; `workspace` isolation; exact / semantic / lexical / hybrid search; `pending_embeddings` + `backfill` for degraded mode). Decisions:
  - Points cover the 16 programs **plus 7 tables and 2 synonyms** (25 in all) so exact search can return a synonym's target. §8.3-C's "20 program points" was a miscount: 3 + 2 + 10 + 1 = 16, and no fixture definition needs a second chunk at 1,500 tokens.
  - `reads_tables` lists tables whose values a program consumes: a DML target whose columns are only used to match rows (JOIN/WHERE keys of `UPDATE … FROM`) counts as a write, not a read. This is why `reads_tables ∋ dbo.ordersummary` → {usp_getcustomerstatusreport} only.
  - Pending points get a placeholder unit vector; semantic queries filter on `embed_status = indexed`. Each chunk's text is kept in the payload (`text`) for the lexical fallback and the backfill.
  - Group B (`integration`) needs both `qdrant-local` and Ollama; it indexes into a throwaway `spire_objects_it_*` collection and deletes it. `pytest`: 542 passed; `-m integration` on `test_hybrid_auditor.py`: 4 passed.
- 2026-12-04 **M5 done.** `sql/batch2_extractor.py`, `sql/sqltypes.py` (new), `graph/blockers.py`, `graph/cascade.py`, `spire/__main__.py` (`python -m spire analyze <batch1…> --migration <batch2…> [--json] [--data-paths]`; exit 1 when any blocker). Hand-authored `expected/b2_01…b2_06.json` cover the 9 events of §8.2. `tests/test_cascade_engine.py` groups C–H plus the CLI; `tests/test_tsql_parser.py` group M, `TestTypeContacts` and `TestSqlTypes`. `pytest`: 501 passed.
  - **All 9 §8.2 events match the hand-authored tables** (blockers, info, exact hop sets, severities, required flags, path kinds, required and forbidden paths). Nothing was relaxed.
  - **Lineage:** `StatementLineage.comparisons` (see §5.1 *Type contacts*). `LocalRelation.inferred` marks `SELECT … INTO` relations, whose column types follow their source. No graph change: still 118 nodes and 329 edges, and the HITS golden file is unchanged.
  - **Extractor:**
    - Events are found from the sqlglot AST (`AlterColumn.allow_null` absent means nullability was omitted). sp_rename is read from positional or named arguments.
    - Redefinitions are analysed with a fresh `Analyzer` on a copy of the Batch 1 catalog where only that program is replaced. The diff covers reads, writes, flags, calls, signature, result sets and output columns.
    - Event ids are `<file stem>:<line>[.<part>]`.
  - **Cascade mechanics:**
    - Severity is re-checked once every affected value is known, and a node upgraded to hard is expanded again, object-level.
    - Ocols only enter the affected set when a provider is affected. Their new type is tracked only through a single direct derivation (not for multi-TVF `@Result` columns or output parameters, which have declared types).
    - `DROP_CONSTRAINT FK`: hop 1 is the programs comparing child and parent key columns (`fk_join_unenforced`). `DEFAULT`/`CHECK`: the inserting writers.
  - **Full migration (`00_full_migration.sql`):** the last event (`Status → INT`) carries `target_renamed_earlier`, because event 3 renamed `Status` to `OrderStatus` earlier in the same script. The per-file scenarios analyse it on its own.
- 2026-12-04 **M4 done.** `graph/model.py`, `builder.py`, `ranking.py`, `projection.py`, `snapshot.py`; `tests/test_cascade_engine.py` groups A–B; generated golden `expected/hits_scores.json`. `pytest`: 359 passed.
  - **Graph:** 118 nodes (7 tables, 37 columns, 20 constraints, 2 synonyms, 3 funcs, 2 views, 1 trigger, 10 procs, 36 ocols) and 329 edges. No build warnings and no unresolved refs. Node ids are exactly the catalog ids plus ocols.
  - **`SpireGraph`** wraps `nx.MultiDiGraph` with edge key = kind. Re-adding an edge merges its attributes (sets unioned, weight = max), so there is one `reads` edge per (ref, program) carrying all lines and clauses. `add_edge` raises on an unknown node, which enforces the no-phantom rule.
  - **New edge kind `references`** (view / TVF → consuming program). Object-level reads of views and TVFs would otherwise be program → program `reads`, breaking the bipartite entity ↔ program core. Table and `##temp` object-level reads stay `reads` with `object_level`.
  - **`has_constraint` roles:** `table`, `key`, `include`, `ref` (FK parent column) and `expression` (columns named in a table-level CHECK). M5 blockers read these.
  - **`exec_by`** has one edge per (callee, caller) with a `sites` list. `in_try_catch` is true only if *every* call site is inside TRY/CATCH.
  - **HITS changes, needed to meet the §8.3-B ranking expectations:**
    - With plain HITS, `usp_runnightlybatch` (it only EXECs other procs) had hub 0.036 < `usp_writeauditentry` 0.094, and the two TVFs out-ranked the scalar UDF.
    - Fix 1, call closure: a caller also depends on what its callees depend on, weighted 0.5 per call level.
    - Fix 2: reversed column-level `has_constraint` edges, since a constraint depends on its columns.
    - Result: hub(runnightlybatch) 0.64 > writeaudit 0.13, and `fn_getcustomertierdiscount` is the top function. `test_call_closure_is_what_lifts_orchestrators` pins the reason.
  - **Co-HITS** (`cohits_propagate`, `cohits`) is a scipy-sparse port of the prototype with no file I/O. It matches `src/prototype/co_hits.py` to 1e-12, including the per-iteration keyword expansion (regression lock).
  - **Fixed in lineage:** a variable read in an IF condition had no line (sqlglot keeps no line on `Parameter` nodes). It now falls back to the statement line.
- 2026-12-04 **M3 done.** `functions.py`, `procedures.py`, `local_relations.py`, `dynamic_sql.py`, `batch1_loader.py`; `lineage.py` extended. `pytest`: 327 passed. Fixture programs still resolve with zero warnings and zero unresolved refs.
  - **Plan count corrections:** 36 ocols, not 37 (only 2 output params exist), and 7 distinct `exec_by` pairs over 8 call sites, not 6 pairs / 7 bindings. §8.1 is updated.
  - **`batch1_loader.load_batch1(paths)`** → `Batch1Model{catalog, analyzer, programs, flags, expression_links, warnings}` with `exec_edges()` (`(callee, caller) → [CallSite]`) and `ocols()` (view / tvf / result_set / output_param). This is the input for the M4 graph builder.
  - **Two-pass analysis** (`Analyzer.analyze_all`): after pass A, `_link()` copies each caller's `#temp` relation (column derives unioned) into callees that use it without creating it. Pass B re-runs everything. `##global` readers analyzed before their writer are fixed by the same re-run. At most 3 rounds.
  - **Variables:** parameters are seeded as `VarSymbol`s. `SET`, `SELECT @v =`, `UPDATE … SET @v =` and `DECLARE … =` union `derives` flow-insensitively. A caller's `OUTPUT` receiver derives from `ocol:<callee>.@param`.
  - **Result sets** are top-level SELECT/WITH statements without `INTO` and without variable assignments. `INSERT … EXEC` maps the callee's `rs1` positionally into the target, with an `insert_exec_count_mismatch` warning.
  - **Dynamic SQL** is resolved in a sub-context (`dynamic=True`) and merged into the statement with `via: dynamic`. A placeholder in a column position gives a table-level `dynamic_unresolved` read. `EXEC ('…' + @x)` is handled on tokens, because sqlglot mis-parses it. Text that won't parse falls back to `literal_mentions`.
  - **Robustness fixes found while testing:**
    - an incomplete `FROM` (empty `Table`) no longer raises
    - unknown statements (DBCC, BULK INSERT, CHECKPOINT …), which sqlglot returns as bare `Column`/`Alias` expressions, are now marked unparsed instead of resolving phantom columns
  - **Known gap:** multi-statement TVF output columns don't keep an aggregate transform (`@Result.ordercount` shows `direct`), because local columns track derives only.
- 2026-12-03 **M2 done.** `catalog.py`, `segments.py` (new), `symbols.py`, `rewrite.py`, `lineage.py`; golden `expected/batch1_catalog.json`. `pytest`: 260 passed. All 16 fixture programs resolve with zero warnings and zero unresolved refs.
  - **Custom resolver, not sqlglot `qualify()`.** `lineage.py` walks the AST over `symbols.py` scopes. Synonyms, TVF calls, locals and `inserted`/`deleted` map straight to `Source`s, so `rewrite.py` holds only the pre-parse text fixes:
    - `OUTPUT … INTO`: sqlglot drops the rest of the statement, including `WHERE`.
    - `DELETE FROM a FROM`: the second FROM is lost.
    - `UPDATE(col)` in trigger conditions.

    Fixes blank their spans, so offsets and lines are unchanged.
  - **Statement segmenter.** sqlglot can't parse bodies with BEGIN/END, IF or TRY/CATCH. `segments.py` splits bodies on tokens, drops control flow, emits IF/WHILE conditions as `CONDITION` segments, and marks `in_try`/`in_catch`. Each segment is parsed on its own.
  - **sqlglot tokenizer quirk:** `END` is a "command" token that swallows text up to `;`. `lexer._SpireTokenizer` removes it from `COMMANDS`.
  - **Constraint ids:**
    - named constraints are schema-scoped (`constraint:dbo.pk_orders`)
    - indexes are table-scoped (`constraint:dbo.orders.ix_…`)
    - unnamed ones are `constraint:dbo.<table>.$auto_<pk|uq|fk|ck|df>[_cols]`
  - **Type spelling:** types use T-SQL spelling (`int`, `decimal`). sqlglot's `integer`/`numeric` are mapped back.
  - **Pulled forward from M3:** view, inline-TVF and multi-statement-TVF output columns (on-demand, memoized, cycle → opaque source); basic local relations (`CREATE TABLE #t`, `DECLARE @t TABLE`, `SELECT INTO #t`, INSERT/UPDATE into locals, `@Result`).
  - **Left for M3:** EXEC call sites and `INSERT … EXEC` mapping (target recorded as a table-level `insert_exec` write); scalar variable lineage; scalar UDF call sites (`invokes`); dynamic SQL; inherited / `##global` temps; EXEC through a synonym; synonym targets in Batch 2 `ALTER TABLE` (M5).
- 2026-12-03 **M1 done.** `batching.py`, `identifiers.py`, `flags.py`, plus `lexer.py` (not in the original layout). `pytest`: 192 passed.
  - Fixtures `tests/fixtures/batch1/01–06` and `batch2/00–06` were written verbatim from §8.1–8.2. `00_full_migration.sql` is a concatenation and must be kept in sync by hand.
  - **Flags are token-based**, not AST-based: sqlglot turns TRY/CATCH, synonym and trigger bodies into `Command`, so the AST can't be trusted for them. All 8 flag sets match §8.1. Known false positive: a bare column spelled like a synonym sets `uses_synonyms` (pinned in a test). M2's AST resolver gives the precise `via_synonym` edges.
  - `GO` inside nested block comments, strings, `[...]` and `"..."` doesn't split. `GO n` → `SqlBatch.repeat`. Comment-only batches are dropped. Files are decoded from UTF-8/UTF-16 (with or without BOM) or cp1252.
  - When the current database is unknown, 3-part names are treated as local. `CREATE DATABASE` sets the current db only if no `USE` came first.
- 2026-12-03 **M0 done.** `pytest`: 91 passed (live 1 passed). `python -m scripts.setup_env --warmup` → status ready, exit 0; ledger row in `data/perf_ledger.jsonl`:
  - `qwen3:8b` (digest 500a1f067a9f) load 9.04 s; ~1k-token structured probe: 1,054 prompt tokens at **124.6 tok/s** (warm cache), 180 tokens generated at **29.4 tok/s**; output validates against AuditVerdict.
  - `nomic-embed-text` 768 dims; both models 100 % GPU offload; 3.08 chars/token.
  - Projected worst-case time-to-first-token ~58 s vs `generate_read_s` 180 s, so the timeouts stand.
  - sqlglot spike finding: a multi-statement TVF keeps its `RETURNS @Result TABLE(...)` header, but only the first body statement attaches to the Create; the rest leak to top level. `functions.py` (M3) must split BEGIN…END bodies itself.
- 2026-12-03: Added §9 (Ollama configuration, runtime tuning, structured output, slicing, queue, preflight, degraded mode, governance) and `test_ollama_config.py`.
  - Machine: Ryzen 7 5700X, 32 GB, RX 5500 XT → CPU inference, `num_thread` 8.
  - Qdrant already runs as `qdrant-local`; Ollama is to be installed natively.
  - The structured `format` JSON replaces the earlier `VERDICT:` header protocol.
  - `think`, `keep_alive` and `format` are **top-level** `/api/chat` fields, not `options`.

---

## 8. Test Strategy & T-SQL Fixture Suite

### 8.0 Layers, markers & commands
| Layer | Marker | Needs | Run |
|---|---|---|---|
| Parser / lineage / graph / cascade / prompts / Ollama config, slicer and failure handling (respx) / API (fakes) / static UI | *(default)* | nothing | `pytest` |
| Qdrant container | `integration` | `qdrant-local` running (or `docker compose up -d qdrant`) | `pytest -m integration` |
| Ollama model | `live` | native Ollama + `qwen3:8b` + `nomic-embed-text` (`python -m scripts.setup_env --pull-models`) | `pytest -m live` |
| Browser E2E | `e2e` | `playwright install chromium` | `pytest -m e2e` |
| SQL Server ground truth (optional) | `sqlserver` | `docker compose --profile mssql up -d` | `pytest -m sqlserver` |

- `addopts = -m "not integration and not live and not e2e and not sqlserver"`. Marked tests skip when their service is unreachable.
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

### 8.4 Manual UI verification
Run `uvicorn spire.api.app:app --reload` with real services:
- repeat the E2E steps by hand
- check the 6 golden LLM verdicts
- stop Ollama and check the heuristic fallback, Pending Ollama badges and Resume
- check keyboard navigation
- record the `setup_env --warmup` timings (load time, prompt tokens/s, generation tokens/s) in the notes log so timeouts can be re-tuned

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
