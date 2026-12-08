# Spire prototype (archived)

This folder holds the original proof of concept from the master's research project in Graph Algorithms: a
**Co-HITS document search engine**. A text corpus becomes a weighted document–keyword bipartite graph. Co-HITS
ranks the documents and expands the query keywords, and a one-mode projection of the top results produces a
document–document graph.

It is kept as a frozen reference and is not part of the `spire` package. Nothing in `src/spire` imports it.
The one link is a regression test, `tests/test_cascade_engine.py::TestRanking::test_cohits_matches_prototype`,
which loads `co_hits.py` from here by path. It checks that the sparse `spire.graph.ranking.cohits_propagate`
returns the same scores as `calculate_cohits`.

## What became of each file

| Prototype file | Now |
| --- | --- |
| `co_hits.py` (`calculate_cohits`, `convert_json_to_adjacency_matrix`) | `spire.graph.ranking` (`cohits_propagate`, `adjacency`, plus `hits`) on scipy sparse matrices, without the file output |
| `one_mode.py` | `spire.graph.projection` (programs that share columns or tables) |
| `parsedocs.py` (`file_detail`) | `spire.sql.batching` (`SqlSourceFile`, `SqlBatch`) |
| `graph.py`, `graph_generator.py`, `visualize_graph.py` | `networkx.MultiDiGraph` (`spire.graph.model`) and the web UI |
| `main.py`, `file_search.py`, `review_sci_kit_posts.py` | `python -m spire analyze …` and `uvicorn spire.api.app:app` |

## Running it

The scripts import each other by bare module name, so run them from inside this folder. They need Python
3.12+ and their own dependencies, which differ from the main project's:

```sh
cd archive/prototype
python -m venv .venv-proto && .venv-proto/Scripts/activate      # or: source .venv-proto/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"   # the lemmatizer needs it; the code does not download it
python main.py        # full pipeline on scikit-learn's 20-newsgroups dataset (downloaded on first run)
python graph.py       # graph class smoke test
```

- Experiments are configured with the variables at the top of `main.py` (`categories`, `query`,
  `custom_lambda`, `apply_additional_cleanup`).
- Outputs (`test_json_*.json`, `qryStat_*.json`, `omp_*.json`, `one_mode_projection_*.png`) are written next to
  `main.py`.
- `co_hits.py` writes `new_keywords_<query>.json` to the current working directory.
