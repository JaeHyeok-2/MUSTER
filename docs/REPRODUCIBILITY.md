# Reproducibility and lineage

## Canonical settings

The release fixes the paper configuration to M=3, H=4, and K=8. H counts the
seed page. The initial native Top-8 is retained in the candidate pool, the
first three native pages seed graph traversal, and evidence state is shared
across routes. No auxiliary seed route is used.

Traversal uses residual textual/visual coverage plus structural weight 0.25.
Final evidence selection uses residual gain only: final structural weight is
zero and the final prior map is explicitly zeroed.

## Source identity

The final experiment protocols record SHA-256
`a581d419e73e3c793f4f6f821827976e9704d0f8059bb8815fd2ee3b45432632`
for the core implementation. The `core.py` in this release has the same hash.

The production query-unit implementation was recorded as SHA-256
`7de75827f4671ceba51496244a8b163da5f27e00abd370320e5983fe3ef34ab1`.
`query_units.py` extracts its tokenizer, stopwords, relation lexicon,
constraint rules, n-gram construction, deduplication, weighting, and support
calculation into a standalone module.

## Query units

- Tokenization: lowercased ASCII alphanumeric regex `[a-z0-9]+`.
- Content n-grams: adjacent after stopword removal; overlapping bigrams and
  trigrams are retained.
- Constraints: words containing digits or all-uppercase acronyms of length at
  least two, paired with the first non-stopword neighbor (left, then right).
- Relations: fixed surface-form lexicon with nearest informative terms on the
  left and right.
- Bridge pairs: IDF-descending lexical anchors with lexical tie-breaking.
- Deduplication key: `(unit_type, ordered_token_tuple)`; overlaps across types
  are retained.

## Excluded artifacts

The release excludes checkpoints, model weights, original PDFs, page images,
embedding tensors, caches, raw rankings, per-query traces, result tables,
process logs, lock files, and machine-specific environment directories.

Because the evaluation corpus is not publicly redistributable, exact paper
table reproduction requires an authorized local copy conforming to the input
interfaces. Docker inference on arbitrary user PDFs and all code-level tests
remain public and do not use the benchmark data.
