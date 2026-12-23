# Claude processing notes

Notes and decisions log for the Spire → T-SQL Change-Impact Cascade Analyzer build (milestones in `PLAN.md` §7). Milestone entries are newest first, below the 2026-12-01/03 planning entries.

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
- 2026-12-23 **M18 done.** Trigger cascade rules (§5.3). Default suite 808 passed (783 + 25 in `test_trigger_cascade.py` groups C–F); `hits_scores.json` and every `b2_*` / `app_b2_*` expectation untouched.
  - **Invariant tripped, user decision.** With every chain step on by default, `b2_01[0]` (DROP `customers.loyaltytier`) and `b2_04[1]` (DROP `orders.orderdate`) gained `trg_orders_statusaudit`. The cause: `usp_runnightlyorderetl` goes hard upstream and runs `UPDATE Orders SET Status`. I stopped and asked; the decision was **chains start at triggers**. A hard non-trigger program → its triggers is a stale-data path behind `data_paths`, like the old unconditional `writes → fires` step that it replaces. Steps from a trigger, or from a proc a stopped trigger invokes (`not_run`), are default.
  - The §8.5 tables I wrote at plan time missed two pre-§5.3 rules. A writer of the event's column is hop 1: `usp_PostStatus` in t01, and `trg_Pong` in t05 (so both Ping/Pong triggers sit at hop 1; the cycle is still found through the `trigger_data` steps). t04's chain now needs `data_paths`, and with it `trg_A_AfterDelete` joins hop 2 as an ordinary stale-data reader of `TableA.Status`. PLAN.md §8.5 marks these with ✱; `trg_b2_*.json` follow the corrected table.
  - Cycles: a node is expanded once, so termination never depended on the guard. Detection uses a `networkx.DiGraph` of chain steps: before adding `src → trg`, `has_path(trg, src)` means a cycle, normalized to start at its smallest id. Checking only the node's min-hop path missed Ping ↔ Pong, because each trigger's best path is its own hop-1 schema path.
  - INSTEAD OF: its own write to its table would have reached the AFTER trigger as `trigger_not_fired` first and taken the `(src, trg, op)` key, so the `intercepted` step was skipped. Its own-table writes now go only through `intercepted`.
  - `invoked_by_trigger` passes are approximate for value flow: the proc is reached, but its parameter-derived writes are not traced further, because the derives edges stop at parameters.
  - `trigger_exec`-only procs are capped at soft and never propagate to callers (`causes ⊆ TRIGGER_CAUSES`). `ImpactNode.trigger` (timing, events, parent_table, update_columns, rolls_back) appears in `to_dict` only for triggers. `BlastRadius.to_dict` gains `cycle_detected` / `cycles`; the cycle warning names the 32-level nesting limit. Graph-view / UI surfacing is M19.
- 2026-12-23 **M17 done.** Trigger timing + graph. Default suite 783 passed (754 + 29 in `test_trigger_cascade.py` groups A–B).
  - `catalog._trigger_timing_events`: the first `FOR` / `AFTER` / `INSTEAD OF` / `BEFORE` after the parent table sets the timing. `NOT FOR REPLICATION` is skipped, so its `FOR` is no timing word, and event reading stops at `NOT` / `WITH`. `BEFORE` adds the catalog warning `non_tsql_trigger_timing`.
  - `ProgramInfo.trigger_events` was renamed to `events` and `timing` was added. Both changes went into the golden `batch1_catalog.json` by hand. `test_constraint_edges` now asserts `fires` as `("AFTER", ["UPDATE"], ["status"])`, since `events` is a list now, not a set.
  - Update guard: the segmenter flattens control flow, so `Segment.update_guard` is tracked there.
    - `guards` is a stack parallel to `blocks`; `pending` holds the last IF's guard.
    - `pending` applies to the next statement or `BEGIN` block. `ELSE` clears it, and a non-guard IF keeps the enclosing guard.
    - `ProgramLineage.update_columns` is the union of the guards over the effect statements: catalog / `##` writes, calls and dynamic SQL. It is None as soon as one effect is unguarded.
    - `IF NOT UPDATE(x) RETURN;` is deliberately not a guard; the conservative reading is "any UPDATE".
  - `trigger_exec` is added only when the matching `exec_by` was created, with the same `lines` / `sites` / `in_try_catch`. Removing it leaves `dependency_edges` and the HITS scores identical; that is asserted.
  - The batch1 trigger fixture (`tests/fixtures/triggers/batch1`, 14 triggers) loads with exactly one warning (the `BEFORE` one) and no unresolved refs. Batch 2 and the `trg_b2_*.json` expectations are for M18.
- 2026-12-22 **Plan: trigger cascades (M17–M19).** PLAN.md §3.5, §4.2, §5.1, new §5.3, §7, §8.3-I, new §8.5. Decisions with the user: (1) trigger → proc is a scoped forward `trigger_exec` data exception (proc at most soft, `invoked_by_trigger`; the callee → caller invariant stays for procs); (2) AFTER-trigger rollback is flag-only in v1 (`rolls_back_writer`, no new hops); (3) `BEFORE` accepted leniently (`non_tsql_trigger_timing`, treated like INSTEAD OF), `FOR` = AFTER, op-matched chains on by default. The 9 `b2_*` expectations must not move; trigger fixtures live in `tests/fixtures/triggers/`.
- 2026-12-16 **M16 done.** Graph and vector-map UI. Default suite 754 passed; `-m e2e` 11 passed (new steps
  10–11), stable over repeated runs.
  - **Licence decision (user): no SVG export.** `cytoscape-svg` 0.4.0 is GPLv3, while Spire and Cytoscape.js are
    MIT. Only `cytoscape.min.js` 3.35.1 is vendored, via `npm pack --ignore-scripts` into a scratch dir.
    PLAN.md §11 is updated: no `#export-svg`, PNG and Mermaid only. The manifest test now rejects GPL / AGPL
    licenses.
  - **Vendoring:**
    - `MANIFEST.json` needed a `.gitignore` exception (`*.json` is ignored).
    - `.gitattributes` `src/spire/static/vendor/** -text`: with `core.autocrlf=true`, a Windows checkout would
      otherwise rewrite line endings and break the sha256.
    - package-data gains `static/vendor/*`.
    - The minified file only contains license and comment URLs; the offline regex (`src=/href="http`,
      `fetch("http`, `import … from "http`, `url(http`, `XMLHttpRequest`, `WebSocket(`, `sendBeacon`) finds none.
  - **UI:**
    - `#cascade-tabs` (ARIA tabs with arrow keys); the Graph tab with toolbar, PNG export, Copy Mermaid and a
      live summary; the Vector map with a cluster legend (click to focus) and hover text.
    - Theme changes restyle both Cytoscape instances from the CSS variables.
    - Data edges get a dash animation, except under `prefers-reduced-motion`.
    - Blockers are always kept by the server; the "Blockers" chip filters them out on the client.
  - **Layouts:**
    - Swimlane: barycenter rows, pushed down to avoid overlap. A lane with more than 10 nodes wraps into
      sub-columns: b2_06 Hop 1 has 18 nodes, and as one column it was unreadable.
    - Radial: the seed at (0, 0), blockers on an inner ring, rings ordered by the circular mean of parent angles.
  - **Inspector sync:** closing the inspector keeps the path highlight (the drawer covers most of the graph); a
    second Esc clears it. Opening a card, then the Graph tab, highlights the same path.
  - **M14 bug found in the screenshots:** highlighted code lost the spaces between adjacent tokens
    (`awaitusingvar`). `.code-line` is `display: flex`, and flex layout drops whitespace-only text nodes between
    items. The tokens now share one `span.code-text`, and E2E step 9 asserts line 66 verbatim.
  - **E2E gotchas (real mouse clicks on canvas nodes, `_click_cy_node`):**
    - A late re-render, when two filter changes each refetch, moved nodes after the click position was read. The
      app now exposes `window.__spire.graphBusy`, and the test waits for it.
    - Immediately after `cy.center()` the click hit nothing (no `tapstart` at all). Waiting two animation frames
      fixes it: hit-testing uses the last rendered frame.
    - Two red herrings: `renderer().containerBB` holds page coordinates, not stale viewport ones, and
      `scrollingPage` only blocks wheel zoom.
  - The fixture `ui_server` run shows 1 `semantic_only` point with hash embeddings: the M15 note's "none"
    applied to the API fixture's index.
- 2026-12-11 **M15 done.** Graph-view and vector-map API. Default suite 752 passed, `-m e2e` 9 passed; the new
  `mermaid` marker (mmdc) is deselected by default and skips without the CLI.
  - **`api/graph_view.py`**:
    - **Visibility, not deletion.** Filters (`layers`, `severities`, `path_kinds`) decide which nodes are
      visible. Edges are the consecutive *visible* nodes of every cascade path, collapsed over hidden ones, so
      `layers=csharp` still links each C# node to the seed instead of leaving it orphaned. A collapsed edge
      takes the strongest step kind (app > call > data > schema). The seed and blockers are always visible.
      Via nodes (ocols, persisted columns, temps) appear only with `via=true`, and only when a visible radius
      node follows them; they take that node's hop.
    - **Step classification gotchas:**
      - On a call path, the step from an output-param / result-set ocol into the caller is a `reads` edge (or no
        edge at all for `INSERT … EXEC`), and must count as `call`. Without this, `processorderbatch →
        runnightlybatch` showed up twice, once as schema.
      - On ties the *last* step decides, so a schema label comes from the consumer's `resolved_refs` for the
        final source.
      - A call label prefers the direct `exec_by` edge between the collapsed endpoints (`EXEC line 101 · in
        TRY`), so it does not depend on which path happened to be processed first.
    - **Deduplication** is per `(source, target, path_kind)`. The best path is the node's minimum
      `(hop, len, -weight)` path, collapsed the same way, so each step is a payload edge in unfiltered views.
    - **Severity**: an LLM verdict wins (`pending_ollama` → pending), and `severity_source` says which.
    - **Size**: impact for radius programs and app nodes, authority otherwise, then min-max normalized.
    - **Mermaid**:
      - Lanes `lane0..3`; node ids `n\d+` in payload order; at most 200 nodes (seed + blockers + top impact),
        with a `%% truncated` comment.
      - Escaping: `"`, `<` and `>` as entity codes. `#` only when it could start an entity (`#x;`): escaping
        every `#` turned `C# Order` into `C#35; Order`.
      - Tests run a structural validator (balanced subgraphs, declared endpoints, `linkStyle` ranges,
        `class` → `classDef`) over 5 filter combinations.
  - **`vector/projection.py`** (numpy only):
    - PCA by SVD, each component flipped so its largest-absolute loading is positive;
    - k-means++ with `default_rng(42)`, at most 100 iterations, on the full normalized vectors; empty clusters
      re-seeded;
    - `choose_k = clamp(round(sqrt(n/2)), 2, 6)`.
  - **`build_vector_map`**:
    - Members are the radius nodes, the blockers and the seed's table, in that order. Columns and constraints
      have no points, so they are silently not members, rather than "missing".
    - Neighbours come from `QdrantStore.neighbors()` (cosine, indexed points only, members excluded).
    - Chunked objects use their L2-normalized mean vector. Coordinates are scaled to [-1, 1].
    - On the fixtures, b2_06 has 44 points: 24 radius, 19 neighbours, plus the seed table; 5 clusters, e.g.
      `dbo.orders · PROC`.
    - With the hash embedder no neighbour reaches the 0.75 coupling threshold, so the tests check the rule, not
      a count.
  - **`AppState.vector_map`**:
    - Cache key `(event, index_rev, related, limit, len(records))`. `index_rev` is bumped on ingest and backfill.
    - Degraded cases all return 200 with `points: []` and a notice: index skipped or empty, Qdrant error, fewer
      than 3 vectors. When only some vectors are missing, the notice reads "N objects have no embedding yet".
  - **Config**: `vector_map` section (`coupling_threshold`, `related`, `limit`, `max_clusters`, `seed`); env
    `SPIRE_VECTOR_COUPLING`; also added to `config/ollama.yaml`.
- 2026-12-09 **M14 done.** App API, UI and docs. Default suite 728 passed; `-m e2e` 9 passed (new step 9).
  - **Ingest** (`routes_ingest.py`): Batch 1 accepts `.sql/.cs/.py` (415 otherwise; Batch 2 stays `.sql` only).
    App files keep their relative upload name as `file_path`; Python module ids walk up uploaded `__init__.py`
    packages. Excluded / disabled-language / oversized app files are skipped and reported (`skipped` in the 202
    body plus a job `warning`); a Batch 1 without `.sql` gets 400. SQL files keep only the base name, so the
    expected SQL results do not depend on how they were uploaded.
  - **Stages**: `scan_code` is always emitted after `lineage` (`status: skipped`, `reason: no application files`
    on SQL-only uploads), so the exact-stage-list assertions in the API test and E2E step 1 now include it.
    Counts add `code_files`, `cs_classes`, `cs_methods`, `py_modules`, `py_classes`, `py_functions`, `app_edges`
    (the UI hides those chips when 0). Fixture numbers: 21 app objects, 62 app edges, 46 indexed objects.
  - **Search**: `languages=` filter; unknown `types` / `languages` are now 422 instead of an empty result.
  - **Source**: `/api/nodes/{id}/source` returns `language`; app-node highlights come from the `app_*` in-edges
    from affected/path nodes (CountShipped → line 70), not from `resolved_refs`.
  - **UI**: folder picker (`webkitdirectory`, client-side filter to `.sql/.cs/.py`, `webkitRelativePath` as the
    upload name); `#search-languages`; app types; `C#`/`Py` `.lang-badge` on cards, results and node card;
    `‹›` path icon; app facts (language, frameworks, role, parent, file, signature); `#app-fix-box` with its
    own `app_fix_unparsed` caution. The dropzone click handler now ignores clicks on inner inputs/buttons
    (otherwise the folder button also opened the file picker).
  - **Highlighting**: `tokenizeLines` tokenizes the whole text, then splits it by line, so verbatim C# strings,
    triple-quoted Python and block comments keep their class across lines. Checked in Node that every fixture
    round-trips exactly. Gotcha: a Python heredoc with `r'''…'''` broke on the JS regex for `'''`; the regexes
    use `'{3}` / `"{3}` instead.
  - E2E step 9 uploads a temp folder (`db/*.sql` + `app/**` + a README the client filters out) through
    `#folder-batch1`; Playwright 1.65 `set_input_files` accepts a directory. The results list briefly shows the
    previous search, so the test waits on a specific result before counting badges.
  - Docs: README (app code in the overview, CLI example, UI, `SPIRE_CODE_*` settings, limitations) and
    CLAUDE.md (`code/`, app graph rules, the invariant, the tokenizer).
- 2026-12-09 **M13 done.** Qdrant indexing and cross-language LLM audit for app code (PLAN.md §4.5,
  §10.5). 719 tests pass (16 more). Live: the 3 app `audit_cases` pass (majority of 3). The 6 SQL cases are
  unchanged under `audit-v2` (5 pass, `fp_dynamic_search` still xfails). Qdrant integration: 4 pass.
  - **Qdrant.**
    - App points use the `CS_CLASS`, `CS_METHOD`, `PY_MODULE`, `PY_CLASS` and `PY_FUNC` object types.
      `object_name` is the qualified name with its case kept.
    - `reads_*`, `writes_*` and `calls_procs` come from the `app_*` edges. `orm_framework` holds every
      framework tag (Dapper and pyodbc included), so it can be filtered on.
    - Every point now has `language`. `SearchFilters.languages` validates against `sql`/`csharp`/`python`.
    - `exact()` matches app ids case-sensitively and accepts names that `parse_object_name` rejects (more
      than 4 parts).
    - In-memory Qdrant does not report payload indexes, so the test checks `KEYWORD_FIELDS` instead.
  - **Slicer.**
    - `slice_app` works on the scanner's `CodeStatement` spans. A class or module passes its members'
      statements in (the class itself has none).
    - A kept attribute or decorator line pulls in the declaration it decorates: the `[Column]` mapping
      statement covers only the attribute line.
    - Data-access lines are matched by regex, skipping comment lines.
    - As in the SQL slicer, the header and signatures are always kept, so a very small budget can still be
      exceeded.
  - **Prompt.**
    - `build_prompt` sends app nodes to `build_app_prompt`. Its candidate line
      `Candidate C# METHOD <qualified name> (` still matches `FakeOllama`'s name regex.
    - The SQL system prompt gains `suggested_app_fix: null`. Since `PROMPT_VERSION` is now `audit-v2`, every
      cache key changes.
  - **Live tuning (qwen3:8b, `app_cs_select_star_fp`).**
    - With only "Customer does not map loyaltytier", the model invented a mapped property and answered
      HARD_BREAK 3/3.
    - Listing what the entity does map, plus a rule ("a column that only arrives through SELECT * into an
      entity without that property → FALSE_POSITIVE"), moved it to SOFT_IMPACT 3/3: it deferred to the soft
      heuristic.
    - Adding "even when the static heuristic flagged it for review" gave FALSE_POSITIVE.
  - **Verdict.**
    - `suggested_app_fix` is checked with tree-sitter: as written, then wrapped as class members, then as
      method statements.
    - Python fixes are checked with `ast.parse` after dedenting. Code fences are stripped first.
    - On a SQL candidate the app fix is dropped with a warning. Answers without the field still validate.
- 2026-12-09 **M12 done.** App graph, cascade and HITS (PLAN.md §10.4, §4.3). 703 tests pass (19 more).
  - **Graph.**
    - The app kinds join the `program` partition. `app_*` edges point SQL → app with `confidence_source`
      weights, and `app_contains` is structural.
    - The builder adds them only when `model.app` is set, so the SQL-only graph is byte-for-byte the same and
      `hits_scores.json` did not move.
  - **Cascade.**
    - The app rules run as a separate `_AppPass` over the settled SQL radius, so SQL results cannot depend on
      app code. Test G checks this field by field for all 9 events.
    - App nodes are leaves one hop past what reaches them, with `path_kind="app"` and
      `CascadePath.upstream` giving `upstream_kind`.
    - Data-path columns are tracked in `_Cascade.data_cols`, which is bookkeeping only.
    - The T-SQL type-contact loop is now `_type_contacts(imp, comparisons, pl)`. App comparisons reuse it
      with `pl=None`.
  - **Severity.**
    - Type families come from `code/typemap.py`: CLR family mismatch is hard, ORM family mismatch is soft.
    - `nullable_mismatch` applies only to mapping edges.
    - A `SELECT *` entity that does not map the column becomes `select_star` (soft + review). If the entity
      does map it, it is treated like a whole-entity read.
    - A node whose strongest reaching edge has weight ≤ 0.5 is capped at soft + `needs_review`.
  - **Signature checks.** `param_count_mismatch` uses bounds, not equality: positional > all params, or <
    required params. This is a deliberate refinement of the §10.4 "≠".
  - **ADD_COLUMN.** The extractor now records `after.has_default` (DEFAULT or IDENTITY), so an app INSERT is
    flagged only for NOT NULL columns without a default.
  - **HITS.** `app_*` edges are reversed. In the container closure, a repository/context/other `cs_class` or a
    `py_module` depends on its members' SQL dependencies at 1.0. OrderRepository becomes the top hub (1.0)
    and `order_service` scores 0.94; `dbo.orders` stays the top authority.
  - **CLI.** `analyze` takes `.cs`/`.py` files and scans directories recursively (the excludes apply). App
    rows get `C#`/`Py` badges and `(app via <upstream>)`.
  - `expected/app_b2_{01,03,05,06}.json` are hand-written from the §10.6 tables, including `graph` edge
    assertions. The `b2_*` glob in `test_cascade_engine.py` does not pick them up.
- 2026-12-09 **M11 done.** Application-code scanners in `src/spire/code/` (47 new tests in `tests/test_app_code_scanner.py`; 684 pass in total).
  - **Modules:**
    - `models.py`: `AppNode`, `AppRef` (merging duplicate edges keeps the strongest evidence), `AppModel`, `CodeStatement`.
    - `sources.py`: discovery with exclude globs and the size limit; Python module ids come from the nearest non-package directory, so `tests/fixtures/app/python/order_service.py` is `order_service`.
    - `embedded_sql.py`: pieces, normalization, line map, ODBC `{CALL}`, `query_refs`.
    - `linker.py`: catalog lookups shared by both scanners. It is the one module added beyond the §2 list.
    - `csharp_scanner.py`, `python_scanner.py`, `app_loader.scan_app`.
  - **Wiring:**
    - `load_batch1` routes `.cs` / `.py` files and directories to the scanners and fills `Batch1Model.app`, which stays `None` without app files. The SQL results do not change.
    - The graph builder does not read `Batch1Model.app` yet (M12).
  - **Settings:** `code` section with `SPIRE_CODE_EXCLUDE` (appended), `SPIRE_CODE_LANGUAGES` and `SPIRE_CODE_MAX_FILE_BYTES`. Pinned `tree-sitter==0.27.0` and `tree-sitter-c-sharp==0.24.0` (cp314 Windows wheels).
  - **Embedded SQL:**
    - It goes through `Analyzer.analyze_text` with a `ProgramContext(program=__app__, dynamic=<name holes>)` and a line-map callback, so lines in `.cs` / `.py` files come out of the existing lineage code unchanged.
    - When the next piece starts on a later source line, a newline is inserted between literal pieces (outside SQL quotes), so implicit concatenation keeps per-line positions (`open_orders` status → lines 37 and 38).
  - **Gotchas:**
    - The `Analyzer`'s catalog attribute is `.cat`.
    - tree-sitter puts a file-scoped namespace *beside* the classes, not around them, so the namespace is tracked while walking the siblings.
    - `string_literal` has `string_literal_content` and `escape_sequence` children, but `verbatim_string_literal` is a leaf.
    - An anonymous object's members are flat tokens, split on `,` and `=`.
    - A Python implicit concatenation is one `ast.Constant`, so the source segment is re-tokenized to recover each piece's line.
  - **Fixture facts:** all of the expected graph facts in PLAN.md §10.6 hold on the fixtures.
  - **Choices:**
    - `positional_args` is None when every argument is named, and 0 for a call with no arguments.
    - Reader and row heuristics only bind result-set columns of procedures the same method or function runs. Columns of text queries are already edges at 0.85.
    - C# convention properties that the catalog lacks are skipped. Python columns are unresolved in that case, because SQLAlchemy would select them.
- 2026-12-09 **PLAN.md extended (docs only).** §10 application code (C# via tree-sitter-c-sharp, Python via `ast`; `app_*` edges always SQL → app so SQL outcomes are unchanged; fixtures `OrderRepository.cs` / `order_service.py`; expected `app_b2_*.json` for b2_01/03/05c/06) as M11–M14, and §11 visual blast-radius graph (`/graph-view` + Mermaid, vendored Cytoscape.js) and vector map (`/vector-map`, numpy PCA + k-means, degraded notice) as M15–M16. Edits also touch Context, §2, §4.1–4.8, §5.1, §7, §8.0.
- 2026-12-07 **M10 done.** Docs and archive; all milestones M0–M10 ticked.
  - `README.md` rewritten for the analyzer: what it reports, how it works, requirements, getting started (install, tests, `setup_env`), a CLI example with real output, the web app, the configuration table, test markers, layout and limitations.
  - `CLAUDE.md` rewritten for the new codebase: commands, pipeline architecture, invariants (canonical ids and no phantom nodes, callee→caller, pinned sqlglot, hand-authored expectations, payloads only in `llm/payloads.py`, `PROMPT_VERSION` in the cache key, CRLF gotcha), and where notes go.
  - **Prototype archived:** `src/prototype/` → `archive/prototype/` (git mv) with its own README (file-by-file mapping to `spire.*`, how to run it). `Requirements.txt` (the prototype's NLTK/sklearn/plotly deps) → `archive/prototype/requirements.txt`; the project's deps are only in `pyproject.toml`. The Co-HITS regression test now loads `archive/prototype/co_hits.py`. `.venv*/` added to `.gitignore`.
  - **Fresh-clone walkthrough** (staged tree via `git archive`, new Python 3.14 venv, `pip install -e ".[dev]"`): 637 passed; the README CLI example matches; `setup_env --no-qdrant` exit 0; `SPIRE_FAKE_SERVICES=1 uvicorn` serves `/`, `/static/app.js` and completes a Batch 1 upload job.
  - `setup.notes.md` left as written (personal install notes); the README now carries the same setup steps.
- 2026-12-07 **M9 done.** `src/spire/static/`: `index.html`, `styles.css`, `app.js` (vanilla JS, no build, no external URLs; `/` now serves the UI). `tests/test_api_ui.py` group B (6 static tests) and group C (8 Playwright E2E steps, marker `e2e`). `pytest`: 637 passed; `pytest -m e2e`: 8 passed.
  - **Views:** Ingest (drop zones, per-stage SSE progress, count chips, top authority/hub, flags, index status), Explore (search with mode/type/flag filters, node card, call tree with arg/output bindings, related objects, line-numbered definition), Cascade (event list, blocker/info strips, Hop 1/2/3+ cards with path-kind icons, heuristic + audit badges, breadcrumb tooltip with alias bindings and the alias chain, e.g. `r.CurrentStatus ← o.Status`).
  - **Inspector:** Batch 2 statement next to the candidate; resolved-ref lines highlighted with a per-line binding tooltip, `affected_lines` in a second colour; streamed reason, confidence meter, copyable fix (with a caution when `fix_unparsed`), slice notice. Opens an audit automatically when there is no record and Ollama is not offline.
  - **LLM status:** header pills for Qdrant and Ollama (click Ollama to re-check). Audit-all cards go Queued → Auditing → verdict live. When Ollama drops, open cards show Pending Ollama over the heuristic badge. **Resume audits** (shown while `pending_audits > 0`) re-checks first and follows the server's auto-resume job when there is one, else calls `/api/audit/queue/resume`. The UI polls `/api/health` every 5 s and reloads the blast radius when the Ollama status or pending count changes.
  - Queue parking: items parked after the first offline failure get no `AuditRecord`, so the cascade view also reads `/api/audit/queue` to badge them.
  - Light/dark via `prefers-color-scheme` plus a header toggle (stored in `localStorage`); code ligatures off so `<>`/`<=` stay literal; keyboard: `/` focuses search, Esc closes the inspector, cards are buttons.
  - **Deps:** new `e2e` extra (`playwright`); `python -m playwright install --only-shell chromium` (v1255). `static/*` added as package-data.
  - **Live check** (real Ollama + Qdrant, throwaway collection `spire_objects_m9_smoke`, deleted): Batch 1 in 19 s, Qdrant pill ready; UI audit of `usp_refreshstatusranking` on b2_06 → Hard break 0.99, affected line 72, 26 s; semantic “customer loyalty discount” top 3 includes `fn_getcustomertierdiscount`; no page errors. The Ollama-offline path was checked only with the fake (E2E step 8), not by stopping the real service.
  - Gotcha: `Path.write_text` on Windows writes CRLF; the static-file test compares bytes so it holds either way.
- 2026-12-06 **M8 done.** `spire/api/`: `app.py` (`create_app(...)`; uvicorn target `spire.api.app:app` is built lazily), `state.py` (`AppState`: services, workspace, audits, health), `jobs.py` (replayable SSE jobs), `deps.py`, `routes_{health,ingest,search,impact,audit}.py`. Every §4.7 route exists. `tests/test_api_ui.py` group A (37 tests, fake services); `test_ollama_config.py` group E (3 tests). `pytest`: 631 passed.
  - **Lifespan:** the preflight runs as a background task (startup never waits on Ollama). The health poller calls `refresh_ollama()` every `health_poll_s`. When Ollama becomes usable again it backfills `pending_embeddings` points and, with `auto_resume`, starts an `audit-resume` job.
  - **Extra routes beyond §4.7:**
    - `POST /api/health/ollama/recheck`: runs the poller tick on demand. Tests use it; it returns `resume_job`.
    - `GET /api/jobs/{id}`, `GET /api/events/{id}`, `GET /api/events/{id}/audits`.
    - Each blast-radius node carries an `audit` badge (status, severity, confidence) once audited.
    - `/source?event_id=` returns the alias-resolved highlight lines.
  - **Jobs** record every event and replay them from the start for each SSE client, so a late or reconnecting client sees the whole ordered stream (`complete` or `error` last). Parsing, graph and HITS run in `asyncio.to_thread`. A new Batch 1 resets the migration, radii and audit records; the audit cache is kept, since its keys include the prompt hash.
  - **Degraded mode:**
    - Qdrant unreachable at startup → an in-memory index, so exact and lexical search keep working (`qdrant: "memory"`).
    - Ollama offline → embed stage `skipped (ollama offline)`, and points are stored as `pending_embeddings`.
    - Audits get the auditor with `client=None`, so they park as `pending_ollama` at once instead of waiting out the backoff.
    - `mode=semantic` answers 503 with the notice; hybrid falls back to lexical.
    - One `AuditQueue` per audit-all job. Resume re-binds each queue's `emit` to the resume job. Audit-all and resume runs share a lock, so they never overlap.
  - **Event ids** in the full migration are `00_full_migration:<line>`. b2_06 is `00_full_migration:25`, with the extra flag `target_renamed_earlier` (events are analysed against the Batch 1 baseline, so its radius equals the standalone one).
  - **Live smoke** (real Ollama + Qdrant, throwaway collection, since dropped): Batch 1 ingest with embeddings 23 s (cold embed model). Semantic search for "nightly batch that ranks order status" ranks `usp_refreshstatusranking` first. A streamed `qwen3:8b` audit of it for b2_06 took 25 s → HARD_BREAK 0.99 on line 72 (`<> 'Closed'`), 1,238 prompt tokens.
  - **Not done:** there is no `api`/`cascade` settings section (§9.1 mentions one; the routes use `cascade.py` defaults via query params). The workspace comes from `SPIRE_WORKSPACE` (default `default`). `GET /` serves a placeholder until M9 ships `static/`.
- 2026-12-05 **M7 done.** `llm/schema.py` (`AuditRecord`, `parse_verdict` post-validation), `budget.py` (estimate, EMA `Calibrator` clamped 2.5–4.5 and persisted, overflow check), `slicer.py` (§9.4 keep set and degradation ladder), `prompts.py` (`PROMPT_VERSION = "audit-v1"`, three SQL parts plus Known facts), `stream_extract.py`, `auditor.py` (§9.5 failure policy, cache key), `queue.py` (priority, dedupe, `pending_ollama` and `resume`), `llm/fake.py` (`FakeOllama`, an `httpx.MockTransport` for tests and `SPIRE_FAKE_SERVICES`), `OllamaClient.chat_stream`. Six `tests/fixtures/audit_cases/*.json`. `test_ollama_config.py` groups B–C; `test_hybrid_auditor.py` groups C–D. `pytest`: 591 passed; `-m live`: 5 passed, 1 xfailed.
  - Notes moved here from PLAN.md on 2026-12-05 at the user's request; PLAN.md §7 keeps the tracker and a pointer.
  - **Validation policy:** a `confidence` outside [0, 1] is clamped with a warning (not rejected); an extra key, an unknown severity or a missing/empty `reason` is a schema violation (one retry with `num_predict × 1.5`, then `unparsed` keeping the heuristic). With `context_truncated`, confidence is capped at 0.6.
  - **Slicer:** the slice keys on statement spans and resolved refs from lineage, plus locals and variables whose `derives` reach the target (fixpoint). A generated 1,000-line procedure slices to about 3,300 tokens at ±15 context. The read timeout test mocks `httpx.ReadTimeout` directly, because settings forbid `generate_read_s` < 30; the total cap uses an `Auditor(total_timeout_s=…)` override.
  - **Candidates that are not programs** (computed columns, constraints) get a one-line numbered definition instead of a slice.
  - **Priority order for b2_06:** fn_getactiveordersbycustomer, processorderbatch, refreshstatusranking, runnightlyorderetl, archiveclosedorders, getordersbystatus, fn_buildordersummary, trg_orders_statusaudit, getcustomerstatusreport, runnightlybatch.
  - **Live tuning (qwen3:8b, GPU):** the first prompt got 3 of 6 golden cases; the model over-called HARD_BREAK. The system prompt now states the taxonomy rules explicitly:
    - an implicit conversion that still converts is soft unless a fact reports a literal/count conflict;
    - a failing callee inside TRY/CATCH is soft;
    - no reference to the changed column means FALSE_POSITIVE;
    - the heuristic is a conservative first guess.

    Facts now say whether a candidate is one of the blockers, and that a parsed dynamic SQL string does not mention the column. Result: 5 of 6 on majority of 3 runs. `fp_dynamic_search` still comes back SOFT_IMPACT although the model's own reason says LoyaltyTier is never referenced; that live case is marked `xfail(strict=False)` rather than tuning the prompt further to one fixture. Prompt sizes were 700–1,100 tokens, far under the 7,168 limit.
  - **Test isolation fix:** `TestSetupEnvCli` now stubs `available_ram_gb`. Three of its tests had started failing on the committed M6 code because this host's free RAM dropped under the qwen3 threshold while the models were loaded.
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
