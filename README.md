# MUSTER

Clean code-only release of **MUSTER: Marginal Utility for Set-conditioned
Traversal and Evidence Retrieval**.

This directory intentionally excludes model checkpoints, datasets, rendered
pages, embedding caches, raw experiment outputs, logs, and machine-specific
paths. It contains the retrieval objective, deterministic query-unit rules,
the reported M=3/H=4 pipeline, PDF inference, tests, and a small synthetic
example.

## Reported protocol

| Setting | Value |
|---|---:|
| Initial seeds, M | 3 |
| Route horizon, H | 4 |
| Initial/final page budget, K | 8 |
| Semantic neighbors per page | 3 |
| Visual proposals per expansion | 8 |
| Auxiliary seed routes | 0 |
| Traversal structural weight | 0.25 |
| Final structural weight | 0.0 |

H includes the seed page: each route contains the seed and at most three
additional pages. Evidence is shared across the three seed routes. The final
selector uses residual marginal gain with both beta and the supplied prior map
set to zero; this avoids an unintended prior-based tie break.

## Layout

```text
configs/muster_m3_h4_k8.json        reported configuration
src/residual_evidence_graph/core.py objective, traversal, and selection
src/residual_evidence_graph/query_units.py deterministic query units
src/residual_evidence_graph/pipeline.py M=3/H=4/K=8 orchestration
src/residual_evidence_graph/visual_index.py precomputed visual-cache loader
scripts/inspect_query_units.py       inspect lexical units for one question
scripts/check_release.py             reject large/private artifacts
examples/minimal_demo.py             dependency-light synthetic run
Dockerfile                           GPU inference environment
tests/                               deterministic unit tests
provenance/SOURCE_HASHES.json        executed-source lineage
project-page/                        data-free GitHub Pages site
```

## Installation and checks

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/check_release.py
python examples/minimal_demo.py
```

## Docker inference on a user PDF

MUSTER itself is training-free and has no separately trained checkpoint. The
default retriever is the public `vidore/colqwen2-v1.0` model. The container
downloads that model from its official Hugging Face repository on first use;
we do not redistribute third-party weights.

```bash
docker build -t muster:latest .
mkdir -p inputs outputs hf-cache
cp /path/to/manual.pdf inputs/manual.pdf

docker run --rm --gpus all \
  -v "$PWD/inputs:/inputs:ro" \
  -v "$PWD/outputs:/outputs" \
  -v "$PWD/hf-cache:/opt/huggingface" \
  muster:latest \
  --pdf /inputs/manual.pdf \
  --question "Which component provides the required support?" \
  --output /outputs/retrieval.json
```

The output contains native Top-8, MUSTER Top-8, route traces, the candidate
pool, and paths to rendered evidence pages. The command performs retrieval; it
does not run an answer-generating VLM.

The same command can be launched with Compose:

```bash
mkdir -p inputs outputs
docker compose run --rm muster \
  --pdf /inputs/manual.pdf \
  --question "Which component provides the required support?" \
  --output /outputs/retrieval.json
```

## Using the pipeline

`run_muster_query` receives a native ranking, normalized native relevance,
the page graph, and query-specific text/visual coverage states. It returns the
three routes, deduplicated candidate pool, final Top-8, and selection trace.

```python
from residual_evidence_graph import run_muster_query

result = run_muster_query(
    initial_ranking=ranked_pages,
    relevance=page_relevance,
    graph=page_graph,
    text_state=text_coverage,
    visual_state=visual_coverage,
)
print(result["final_pages"])
```

The benchmark corpora and retriever-specific embedding generation are separate
artifacts. Their expected interfaces are described in
[`docs/INPUT_INTERFACES.md`](docs/INPUT_INTERFACES.md).

## Dataset availability

The defense-manual corpus and MUSTER-Bench annotations are not distributed in
this repository. Consequently, public users can run inference on their own
PDFs and execute all code-level tests, but cannot reproduce the paper's exact
benchmark table without separately authorized access to the evaluation data.
This limitation is stated explicitly rather than silently substituting a
different dataset.

The local directory `5143_MUSTER_Supplementary_Material/` is intentionally
ignored because it contains non-redistributable source-page examples. GitHub
Pages must deploy only `project-page/`.

## Reproducibility note

The released `core.py` is byte-identical to the source recorded by the final
M=3/H=4 execution logs. Query-unit behavior is extracted without changing the
rules from the recorded production source. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
