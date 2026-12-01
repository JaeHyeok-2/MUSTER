# Input interfaces

MUSTER is retriever-agnostic. A benchmark adapter supplies the following
query-local objects without reading gold annotations.

## Native ranking and relevance

- `initial_ranking`: page IDs ordered by the native retriever; at least eight
  unique pages are required.
- `relevance`: a mapping from page ID to normalized native relevance.
- Page IDs use the stable form `document_id::page_index`.

## Page graph

```python
graph = {
    "outgoing": {
        "manual::10": [
            {
                "source_page": "manual::10",
                "target_page": "manual::11",
                "edge_type": "adjacent",  # adjacent/reference/semantic
                "edge_score": 1.0,
            }
        ]
    }
}
```

Semantic edges use Top-3 neighbors after excluding the source page. Reference
and semantic edges are directed. Identical `(source, target, edge_type)` edges
should be deduplicated during offline graph construction.

## Coverage states

Both text and visual states implement:

```python
score(page_ids: Sequence[str]) -> float
```

The visual proposal state additionally implements:

```python
query_neighbors(source_page: str, count: int)
# -> list[(target_page, query_similarity, source_similarity)]
```

`StructuredEvidence` is the released OCR/text state. `VisualCoverage` and
`LightweightVisualIndex` implement the multi-vector visual state and cache
loader used by ColQwen2/M3DocRAG-style backbones.

## Visual cache files

`LightweightVisualIndex` expects:

- `page_ids.json`
- `page_tokens_<region_prototypes>.float16.npy`
- `page_vectors.float16.npy`
- `query_tokens.pt` with `ids` and `embeddings`

These files are generated artifacts and are deliberately excluded from the
code release.
