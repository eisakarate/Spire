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

**Step 0 of implementation:** copy this plan to `PLAN.md` at the repo root, then tick milestones there (§7) as they land.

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

### Local service / package readiness (checked 2026-12-01)
| Item | Status | Action |
|---|---|---|
| Python | 3.14.0 | M0 confirms wheels for `qdrant-client`/`grpcio`/`pydantic-core`/`playwright`. Fallback: a `py -3.13` venv |
| networkx 3.6.1, numpy 2.4.3, httpx 0.28.1 | installed | reuse |
| sqlglot (pinned), scipy, fastapi, uvicorn, python-multipart, qdrant-client; dev: pytest, pytest-asyncio, respx, playwright | **missing** | `pyproject.toml` |
| Docker | CLI 29.5.2, **daemon not running** | start Docker Desktop; `docker compose up -d qdrant` |
| Ollama | **not installed / not listening on :11434** | install; `ollama pull qwen3:8b`, `ollama pull nomic-embed-text` |

The app **degrades gracefully**:
- `/api/health` reports which services are down.
- Search falls back to exact matching.
- Audits fall back to the heuristic verdict.
- `SPIRE_FAKE_SERVICES=1` swaps in in-memory Qdrant, a hash embedder and a canned LLM, for demos and E2E tests.

---

## 2. Directory & module layout

```
pyproject.toml   docker-compose.yml (qdrant; optional "mssql" profile)   .env.example
src/spire/
  config.py  __main__.py            # Settings; CLI: analyze <batch1...> --migration <batch2...> [--json]
  sql/
    batching.py                     # split_go_batches(), SqlSourceFile, SqlBatch(file, start_line, text, sha)
    identifiers.py                  # canonicalize_*; 2/3/4-part names; current-database tracking (USE)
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
  llm/     ollama_client.py  prompts.py  auditor.py  fake.py
  api/     app.py  state.py  jobs.py  routes_{ingest,search,impact,audit,health}.py
  static/  index.html  styles.css  app.js
tests/
  conftest.py
  fixtures/batch1/*.sql  fixtures/batch2/*.sql  fixtures/audit_cases/*.json  fixtures/expected/*.json
  test_tsql_parser.py  test_cascade_engine.py  test_hybrid_auditor.py  test_api_ui.py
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
| `has_constraint`, `has_column`, `fires`, `fk`/`fk_rev` | as before | |

The core read/write relation is bipartite (entity ↔ program). `invokes` and `exec_by` are typed program→program shortcuts, and ocols keep view/TVF/proc result chains bipartite.

### 4.3 HITS
- Run on the **dependency view** (edges reversed to consumer → provider, except `writes`). `exec_by` is reversed to caller → callee, so orchestrating procs gain hub score.
- Table authority adds its columns' authority.
- Sparse power iteration to Δ<1e-8 (≤100 iterations), normalized to max=1.

### 4.4 Mutation events (Batch 2)
`MutationEvent{id, type, target, before, after, statement, source_file, start_line, resolved, flags}`. Types:
- `DROP_COLUMN`, `TYPE_CHANGE`, `NULLABILITY_TIGHTENED`, `RENAME_COLUMN`, `RENAME_TABLE`, `DROP_CONSTRAINT`, `DROP_TABLE`, `ADD_COLUMN` (affects positional INSERT and wildcard result sets), `OBJECT_REDEFINED` (an `ALTER PROCEDURE/VIEW/FUNCTION` lineage diff that includes **signature/result-set contract diffs**).

`TYPE_CHANGE` flags:
- `widening` / `narrowing`
- `family_change`
- `data_conversion_risk`
- `implicit_nullability_change` (`ALTER COLUMN` without `NULL`/`NOT NULL` resets the column to NULL)

Events are analysed against the Batch 1 baseline. A rolling catalog resolves names in later Batch 2 statements.

### 4.5 Qdrant collection `spire_objects`
- Vectors: 768-dim, Cosine (nomic-embed-text with `search_document:`/`search_query:` prefixes).
- Point id: `uuid5(node_id)`.
- Long definitions are split into chunks on statement boundaries.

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

### 4.6 Ollama auditor
- `POST /api/chat` with `{"model":"qwen3:8b","stream":true,"think":false,"options":{"num_ctx":8192,"temperature":0.1}}` through `httpx.AsyncClient`; NDJSON is streamed.
- **SQL context** is only:
  - the Batch 2 statement
  - the Batch 1 effective table DDL
  - the candidate's definition (line-numbered, trimmed to ±15 lines around ref blocks above ~6.5k tokens)
- A short **Known facts** list carries deterministic findings without extra SQL:
  - blockers
  - alias-resolved reference lines (`line 31: o.Status → dbo.orders.status`)
  - CTE alias chain
  - `arg_bindings`/param types
  - literal conflicts
  - call path, plus whether the call is in TRY/CATCH and the predicted callee severity
  - data path
- The output uses the `VERDICT:` / `LINES:` / `REASONING:` / `REMEDIATION:` header lines. If they cannot be parsed, the verdict is `UNPARSED` and the heuristic badge stays.
- Semaphore 1, FIFO. `needs_review` (dynamic SQL) candidates go first. Results are cached by `(event_id, node_id, sha(inputs))`.

### 4.7 REST / SSE API
| Method & path | Purpose |
|---|---|
| `GET /` | UI |
| `GET /api/health` | service status |
| `POST /api/batches/1` / `POST /api/batches/2` (multipart `files[]`) | ingestion jobs (409 if Batch 2 comes before Batch 1; 415 if a file is not `.sql`) |
| `GET /api/jobs/{id}/events` SSE | stages split→catalog→resolve→lineage→graph→hits→embed→index→events; `counts`, `warning`, `complete`, `error` |
| `GET /api/summary` | counts, flags, events, top authority/hub |
| `GET /api/search?q=&mode=&types=TABLE,VIEW,PROC,TRIGGER,FUNC,SYNONYM&func_types=&flags=select_star,dynamic_sql,schemabound,insert_exec,positional_insert&limit=` | hybrid search; exact mode also matches synonyms (returned with their target) |
| `GET /api/nodes/{id}`, `/source`, `/call-graph?depth=3` | node card; source with highlights; caller/callee tree with arg bindings |
| `GET /api/events` | event list |
| `GET /api/events/{id}/blast-radius?max_hops=4&decay=0.6&data_paths=false` | `{event, target_authority, blockers, info, hops:{"1":[…],"2":[…],"3+":[…]}, edges}`; each node has `path_kind`, `paths`, `resolved_refs [{line, text, alias, binds_to}]` |
| `GET /api/events/{id}/audit/{node_id}` SSE, `POST /api/events/{id}/audit-all` | LLM audit |

### 4.8 UI (`static/`, vanilla JS, no build)
- **Ingestion panel**: two drop zones, per-stage progress, count chips (also synonyms, result sets, call edges).
- **Search & explorer**: filters as in §4.7. Node cards show a **call tree** and *Related objects*.
- **Cascade view**:
  - a blocker strip and an info strip
  - Hop 1 / Hop 2 / Hop 3+ columns; cards have a path-kind icon (schema ◆ / data ⇢ / call ↑), impact, A/H, a severity badge and the path breadcrumb
  - hovering a breadcrumb shows alias bindings (`o → dbo.orders`, `CurrentStatus ← o.Status`)
- **Inspector**: the Batch 2 statement next to the candidate definition, with **alias-resolved reference lines highlighted** and a tooltip per line showing the binding; streamed LLM reasoning; copyable remediation.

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

- **Hop counting**: each program, computed column or constraint reached adds one hop. Ocols, persisted columns reached through `derives`, synonyms and structural steps add none. A node keeps its minimum hop plus all its paths.
- **Propagation mode per node**:
  - **object-level** when the node's severity is hard: every consumer of it is affected, including all callers through `exec_by`.
  - **column-precise** when soft: continue only along ocols, persisted columns and **contract surfaces** (result-set columns, output params, variables passed as args) that `derive` from an affected column.

  Hard events (DROP_*, RENAME_*) make every directly referencing node hard. A soft event (TYPE_CHANGE, NULLABILITY) can still make a node hard through `literal_type_conflict`, a positional count mismatch, and similar.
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
| **M0** Env & scaffold | `PLAN.md`, `pyproject.toml`, compose, skeleton, `.gitignore`; **sqlglot spike** | `test_tsql_parser.py::TestSqlglotContract` |
| **M1** Batching & identifiers | `batching.py`, `identifiers.py`, `flags.py` | parser groups A–B |
| **M2** Catalog + Scoped Symbol Table | `catalog.py`, `rewrite.py`, `symbols.py`, `lineage.py` (SELECT/DML/MERGE/OUTPUT, CTE/derived/APPLY, synonyms) | parser groups C–E; golden `expected/batch1_catalog.json` |
| **M3** Program lineage | `functions.py`, `procedures.py`, `local_relations.py`, `dynamic_sql.py`, `batch1_loader.py` | parser groups F–L |
| **M4** Graph + ranking | `graph/model.py`, `builder.py`, `ranking.py`, `projection.py`, `snapshot.py` | cascade groups A–B |
| **M5** Batch 2 + blockers + cascade + CLI | `batch2_extractor.py`, `blockers.py`, `cascade.py`, `__main__.py` | parser group M; cascade groups C–H (data-driven `expected/b2_*.json`) |
| **M6** Qdrant | `embedder.py`, `qdrant_store.py`, `vector/fake.py` | hybrid groups A–B |
| **M7** Ollama auditor | `ollama_client.py`, `prompts.py`, `auditor.py`, `llm/fake.py` | hybrid groups C–D |
| **M8** FastAPI | `api/*` | api_ui group A |
| **M9** Web UI | `static/*` | api_ui groups B–C + manual checklist |
| **M10** Docs | README/CLAUDE.md; prototype archived | fresh-clone walkthrough |

- [ ] M0 · [ ] M1 · [ ] M2 · [ ] M3 · [ ] M4 · [ ] M5 · [ ] M6 · [ ] M7 · [ ] M8 · [ ] M9 · [ ] M10

**Notes / decisions log**
- 2026-12-01: Prototype frozen; new package `src/spire/`. Env: Python 3.14, Docker daemon not running, Ollama not installed.
- 2026-12-01: Added UDF/SCHEMABINDING rules, blocker pass, fixture/test suite.
- 2026-12-01: Added the Scoped Symbol Table, synonyms, stored-procedure contracts (calls, params, output params, result sets, INSERT…EXEC), call/data path kinds, and fixture scenario b2_06. T-SQL forbids column expressions as EXEC args, so column→callee lineage goes through variables or inherited temps.

---

## 8. Test Strategy & T-SQL Fixture Suite

### 8.0 Layers, markers & commands
| Layer | Marker | Needs | Run |
|---|---|---|---|
| Parser / lineage / graph / cascade / prompts / API (fakes) / static UI | *(default)* | nothing | `pytest` |
| Qdrant container | `integration` | `docker compose up -d qdrant` | `pytest -m integration` |
| Ollama model | `live` | Ollama + models | `pytest -m live` |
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
- **Ocols (37):**
  - view/TVF 20
  - result sets 14:
    - `usp_getordersbystatus.rs1` 4
    - `usp_listcustomerdirectory.rs1` 6, wildcard
    - `usp_getcustomerstatusreport.rs1` 4
  - output params 3: `usp_processorderbatch.@laststatus`, `@processedcount`; the dynamic search proc has no static rs
- **`exec_by` edges (6 distinct pairs):**
  - writeaudit→processorderbatch
  - writeaudit→runnightlybatch (2 call sites, `in_try_catch` true for both)
  - writeaudit→archiveclosedorders
  - getordersbystatus→processorderbatch (`insert_exec_target` `#batch`)
  - processorderbatch→runnightlybatch
  - refreshstatusranking→runnightlybatch (3-part)
  - listcustomerdirectory→archiveclosedorders (insert_exec)

  That makes 7 bindings in total, including the repeated pair.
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

**`audit_cases/*.json`** (`{event_file, event_index, candidate_node, expected_verdict, expected_line_contains}`):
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
  - 20 program points (3 funcs, 2 views, 10 procs, 1 trigger, plus chunks where needed); idempotent re-ingest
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
  - trimming; NDJSON order
  - all 6 `audit_cases` canned replies parse; malformed reply → `UNPARSED`
  - disconnect → `error`; cache; semaphore
  - **audit-all queues `needs_review` (dynamic SQL) candidates first**
- **D Ollama live** (`live`): all 6 `audit_cases`, majority of 3 runs must match `expected_verdict` and `expected_line_contains`.

**D. `test_api_ui.py`**
- **A API** (fake services):
  - upload 6 Batch 1 files → SSE stages in order, counts match the golden data
  - `00_full_migration.sql` → 9 events
  - `/events/{b2_06}/blast-radius` equals `expected/b2_06.json`, incl. `path_kind` and `resolved_refs` (`o → dbo.orders`)
  - `/nodes/proc:dbo.usp_runnightlybatch/call-graph` returns the callee tree with arg/output bindings
  - search filters `insert_exec`, `SYNONYM`
  - audit SSE (token → verdict, cache, refresh); 409/415/warnings; health with services down
- **B Static UI:** landmark ids (+ `#call-tree`); CSS light/dark; no external CDN URLs.
- **C Browser E2E** (Playwright, fake services):
  1. upload Batch 1 → chips show 7 tables / 10 procs / 2 synonyms
  2. upload the full migration → 9 events
  3. b2_01 → 2 blockers; Hop 3 has the ETL and archive procs
  4. **b2_06** → 2 blockers; Hop 2 shows `usp_runnightlybatch` with the call icon and `usp_getcustomerstatusreport` with the data icon; the breadcrumb tooltip shows `CurrentStatus ← o.Status`
  5. open `usp_refreshstatusranking` → the highlighted lines include the CTE line and the `<> 'Closed'` line; streamed text; badge fills; Copy works
  6. explorer call tree for `usp_runnightlybatch`
  7. the *Dynamic SQL* filter → 1 result
- **E Optional SQL Server oracle** (`sqlserver`):
  - Apply Batch 1. Each Batch 2 statement runs in `BEGIN TRAN … ROLLBACK`; an error is raised **iff** blockers were predicted.
  - b2_06 with sample rows (`Status='Open'`) also confirms the `literal_type_conflict` runtime error by executing `usp_GetOrdersByStatus 'Open'` after the type change, with the blockers dropped inside the transaction.
  - Hop-1 sets are compared with `sys.dm_sql_referencing_entities`.

### 8.4 Manual UI verification
Run `uvicorn spire.api.app:app --reload` with real services:
- repeat the E2E steps by hand
- check the 6 golden LLM verdicts
- stop Ollama and check the heuristic fallback
- check keyboard navigation
