# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Spire is a document search engine based on the **Co-HITS** algorithm (a continuation of a master's research project in Graph Algorithms). It is a proof of concept: a document corpus becomes a weighted document–keyword bipartite graph, Co-HITS ranks documents and expands the query keywords, and a one-mode projection of the top results produces a document–document graph.

README goals: author wiki/citations; let the corpus engine take a custom `lexicon`; possibly a `*.sql` DDL parser (pushdown-automaton FSM) to extract database entities; better Co-HITS parameterization.

## Running

There is no build system, test suite, linter or package layout. Everything lives in `src/prototype/` as flat scripts that import each other by bare module name (`from graph import Graph`), so **run them from inside `src/prototype/`**:

```sh
pip install -r Requirements.txt     # at the repo root (capital R)
cd src/prototype
python main.py                      # full pipeline on the 20-newsgroups dataset
python one_mode.py                  # small demo; expects test_files/doc{1,2,3}.txt (not committed)
python graph.py                     # graph class smoke test
```

- Needs Python 3.12+ (`main.py` nests double quotes inside an f-string).
- The first run downloads NLTK data (`stopwords`, `punkt`, `punkt_tab`) and scikit-learn's 20-newsgroups dataset. `WordNetLemmatizer` also needs the `wordnet` corpus, which the code does not download: run `python -c "import nltk; nltk.download('wordnet')"` if lemmatization fails.
- Experiments are set up by editing module-level variables at the top of `main.py` (`categories`/`eval_index`, `query`/`query_index`, `custom_lambda`, `apply_additional_cleanup`); the commented-out alternatives there are earlier evaluation runs.
- Outputs (`test_json_*.json`, `qryStat_*.json`, `omp_*.json`, `one_mode_projection_*.png`) go next to `main.py`; `co_hits.py` writes `new_keywords_<query>.json` to the **current working directory**. `*.json` and `*.png` are gitignored as test data.

## Architecture (pipeline in `main.py`)

1. **Parsing — `parsedocs.py`.** `file_parse_engine` holds the NLTK config (English stop words plus a few extras, punctuation, lemmatizer) and readers for `.txt`/`.md`/`.docx`. `file_detail` is the per-document record: `tokenize_text()` fills `token_info` (`{lemma: count}`, alphabetic tokens longer than 2 chars) and sets `file_id` to the SHA-512 of the text. `main.py` skips `load_text()` and injects newsgroup text straight into `fd.text`. `file_search.py` is an older standalone copy of this module that runs on import against a hard-coded local path; `main.py` does not use it.
2. **Co-HITS — `co_hits.py`.** `convert_json_to_adjacency_matrix` builds the docs × keywords weight matrix `W` (pure Python lists, keywords sorted alphabetically). `calculate_cohits` row-normalizes `W` for doc→keyword (`W_u`) and column-normalizes it for keyword→doc (`W_v`), seeds query keywords with 1.0, and iterates `x = (1-λ)x₀ + λ·W_vᵀy`, `y = (1-λ)y₀ + λ·W_uᵀx` for `cnt_iteration` rounds. It returns `(doc_id→score, keyword→score, metrics)`. Document scores are keyed by `file_id` (the hash); `main.py` maps them back to file names.
3. **One-mode projection — `one_mode.py`.** Restricts the corpus to the top docs and keywords, builds bipartite edge records with `visualize_graph.To_bipartite_graph`, and connects every pair of documents that share a keyword with weight `Σ w_a·w_b`. It returns an undirected `graph.Graph` with file names as node labels.
4. **Output — `graph_generator.generate_graph_as_png`** (networkx + matplotlib PNG) and JSON dumps. `visualize_graph.graph_as_png` (plotly HTML of the full bipartite graph) is commented out in `main.py`, and it expects dicts, not `file_detail` objects.

`graph.py` is a hand-written graph library (`Graph`/`Node`/`Edge` adjacency dicts, `GraphMatrix`, clustering coefficient, neighborhood subgraph) used for the projection result. Edges are keyed by neighbor index, so there is one edge per neighbor; undirected graphs store both directions, and code that updates a weight must update both. `graph.py` prints `"skipped"` whenever it is imported.

Serialization convention: domain objects expose `encode_for_json()` and are dumped with `json.dumps(..., default=lambda x: x.encode_for_json())`; `Graph` uses `graph.graph_to_dict`.

Performance: Co-HITS uses dense nested Python loops (O(iterations × docs × keywords)), and `main.py` caps the corpus at about 5000 documents.
