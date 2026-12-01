"""Portable loader for precomputed multi-vector visual caches."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .core import stable_unique


class LightweightVisualIndex:
    """Tensors required by VisualCoverage and visual proposals."""

    def __init__(self, cache_root, device="cpu", region_prototypes=16):
        cache_root = Path(cache_root)
        self.device = torch.device(device)
        self.page_ids = json.loads((cache_root / "page_ids.json").read_text())
        self.page_index = {page: index for index, page in enumerate(self.page_ids)}
        self.page_tokens = torch.from_numpy(
            np.array(np.load(
                cache_root / f"page_tokens_{region_prototypes}.float16.npy",
                mmap_mode="r",
            ))
        ).to(self.device, dtype=torch.float16)
        self.page_vectors = torch.from_numpy(
            np.array(np.load(cache_root / "page_vectors.float16.npy", mmap_mode="r"))
        ).to(self.device, dtype=torch.float16)
        query_payload = torch.load(
            cache_root / "query_tokens.pt", map_location="cpu", weights_only=False
        )
        self.query_tokens = {
            uid: tensor.contiguous()
            for uid, tensor in zip(query_payload["ids"], query_payload["embeddings"])
        }
        grouped = defaultdict(list)
        for index, page in enumerate(self.page_ids):
            grouped[page.rsplit("::", 1)[0]].append(index)
        self.document_tensors = {
            document: torch.tensor(indices, dtype=torch.long, device=self.device)
            for document, indices in grouped.items()
        }


def calibration_pages(index, base_pages):
    """Gold-free calibration: native Top-K plus document boundary anchors."""
    pages = stable_unique(list(base_pages))
    documents = stable_unique(page.rsplit("::", 1)[0] for page in pages)
    for document in documents:
        indices = index.document_tensors[document]
        if len(indices):
            positions = stable_unique([0, len(indices) // 2, len(indices) - 1])
            pages.extend(
                index.page_ids[int(indices[position].item())] for position in positions
            )
    return stable_unique(pages)
