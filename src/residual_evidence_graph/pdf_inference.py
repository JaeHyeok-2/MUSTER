"""Run MUSTER retrieval on a user-provided PDF and question.

The default ColQwen2 checkpoint is downloaded from its official Hugging Face
repository. No benchmark data or gold annotations are read by this command.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F

from .core import VisualCoverage
from .pipeline import run_muster_query
from .query_units import StructuredEvidence, TOKEN_PATTERN
from .visual_index import calibration_pages


REFERENCE = re.compile(r"\b(?:fig(?:ure)?\.?|table)\s+([a-z]?[- ]?\d+(?:[-.]\d+)*)", re.I)
CAPTION = re.compile(r"(?im)^\s*(?:fig(?:ure)?\.?|table)\s+([a-z]?[- ]?\d+(?:[-.]\d+)*)")


def normalize_label(value):
    return re.sub(r"\s+", "", value).lower()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def render_pdf(pdf_path, output_dir, dpi):
    import pymupdf
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(pdf_path)
    pages = []
    scale = dpi / 72.0
    for index, page in enumerate(document):
        image_path = output_dir / f"page-{index + 1:04d}.jpg"
        if not image_path.exists():
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            pixmap.save(image_path)
        with Image.open(image_path) as image:
            width, height = image.size
        pages.append({
            "page_id": f"{Path(pdf_path).stem}::{index + 1}",
            "page_number": index + 1,
            "image": str(image_path),
            "width": width,
            "height": height,
            "text": page.get_text("text"),
        })
    document.close()
    if len(pages) < 8:
        raise ValueError("MUSTER K=8 inference requires a PDF with at least eight pages")
    return pages


def load_model(model_id, device):
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from huggingface_hub import hf_hub_download

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = ColQwen2.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device,
    ).eval()
    # Adapter repositories can contain an empty additional_chat_templates
    # directory that recent Transformers releases cannot parse. The processor
    # is inherited unchanged from the adapter's declared base model.
    processor_id = model_id
    try:
        adapter_path = hf_hub_download(model_id, "adapter_config.json")
        adapter = json.loads(Path(adapter_path).read_text())
        processor_id = adapter.get("base_model_name_or_path", model_id)
    except Exception:
        pass
    # ColQwen2 was trained with the slow Qwen2-VL image processor.
    processor = ColQwen2Processor.from_pretrained(processor_id, use_fast=False)
    return model, processor, processor_id


def encode_pages(rows, model, processor, batch_size):
    from PIL import Image

    output = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = []
        try:
            for row in batch:
                with Image.open(row["image"]) as image:
                    images.append(image.convert("RGB").copy())
            inputs = processor.process_images(images).to(model.device)
            with torch.inference_mode():
                encoded = model(**inputs).to(torch.float16).cpu()
            output.extend(tensor.contiguous() for tensor in encoded)
        finally:
            for image in images:
                image.close()
    return output


def encode_query(query, model, processor):
    inputs = processor.process_queries([query]).to(model.device)
    with torch.inference_mode():
        return model(**inputs)[0].to(torch.float16).cpu().contiguous()


def native_scores(query_tokens, page_tokens, device, batch_size=128):
    query = query_tokens.to(device)
    values = []
    with torch.inference_mode():
        for start in range(0, len(page_tokens), batch_size):
            batch = page_tokens[start:start + batch_size]
            padded = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).to(device)
            scores = torch.einsum("qd,pnd->pqn", query, padded).max(dim=2).values.sum(dim=1)
            values.extend(scores.float().cpu().tolist())
    return values


def corpus_idf(rows):
    page_sets = [set(TOKEN_PATTERN.findall(row["text"].lower())) for row in rows]
    frequency = Counter(token for tokens in page_sets for token in tokens)
    count = len(rows)
    return {
        token: math.log((count + 1.0) / (document_frequency + 1.0)) + 1.0
        for token, document_frequency in frequency.items()
    }


class InMemoryVisualIndex:
    def __init__(self, rows, page_embeddings, query_tokens, uid, device):
        self.device = torch.device(device)
        self.page_ids = [row["page_id"] for row in rows]
        self.page_index = {page: index for index, page in enumerate(self.page_ids)}
        self.page_tokens = torch.nn.utils.rnn.pad_sequence(
            page_embeddings, batch_first=True
        ).to(self.device, dtype=torch.float16)
        vectors = []
        for embedding in page_embeddings:
            active = embedding[embedding.float().norm(dim=1) > 0.5]
            vectors.append(F.normalize(active.float().mean(dim=0), p=2, dim=0))
        self.page_vectors = torch.stack(vectors).to(self.device, dtype=torch.float16)
        self.query_tokens = {uid: query_tokens}
        document = self.page_ids[0].rsplit("::", 1)[0]
        self.document_tensors = {
            document: torch.arange(len(rows), device=self.device)
        }


def build_graph(rows, page_vectors, semantic_top_k=3):
    outgoing = defaultdict(list)
    seen = set()

    def add(source, target, edge_type, score):
        key = (source, target, edge_type)
        if source == target or key in seen:
            return
        seen.add(key)
        outgoing[source].append({
            "source_page": source,
            "target_page": target,
            "edge_type": edge_type,
            "edge_score": float(score),
        })

    ids = [row["page_id"] for row in rows]
    for index, page in enumerate(ids):
        if index:
            add(page, ids[index - 1], "adjacent", 1.0)
        if index + 1 < len(ids):
            add(page, ids[index + 1], "adjacent", 1.0)

    captions = defaultdict(list)
    for row in rows:
        for value in CAPTION.findall(row["text"]):
            captions[normalize_label(value)].append(row["page_id"])
    for row in rows:
        for value in REFERENCE.findall(row["text"]):
            targets = captions.get(normalize_label(value), ())
            for target in targets:
                add(row["page_id"], target, "reference", 1.0)

    matrix = F.normalize(page_vectors.float(), p=2, dim=1)
    similarity = matrix @ matrix.T
    similarity.fill_diagonal_(-1e9)
    take = min(semantic_top_k, max(0, len(ids) - 1))
    if take:
        values, indices = torch.topk(similarity, take, dim=1)
        for source_index, source in enumerate(ids):
            for score, target_index in zip(values[source_index], indices[source_index]):
                add(source, ids[int(target_index)], "semantic", float(score))
    return {"outgoing": dict(outgoing)}


def normalized_relevance(ids, scores):
    values = np.asarray(scores, dtype=np.float64)
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-12:
        normalized = np.ones_like(values)
    else:
        normalized = (values - low) / (high - low)
    return {page: float(score) for page, score in zip(ids, normalized)}


def run(args):
    output = args.output.resolve()
    work_dir = args.work_dir.resolve() if args.work_dir else output.parent / f"{args.pdf.stem}_muster"
    rows = render_pdf(args.pdf.resolve(), work_dir / "pages", args.dpi)
    model, processor, processor_id = load_model(args.model, args.device)
    page_embeddings = encode_pages(rows, model, processor, args.page_batch_size)
    query_tokens = encode_query(args.question, model, processor)
    scores = native_scores(query_tokens, page_embeddings, args.device)
    ids = [row["page_id"] for row in rows]
    order = np.lexsort((np.asarray(ids), -np.asarray(scores)))
    ranking = [ids[int(index)] for index in order]
    relevance = normalized_relevance(ids, scores)
    uid = "user-query"
    index = InMemoryVisualIndex(rows, page_embeddings, query_tokens, uid, args.device)
    visual = VisualCoverage(index, uid, calibration_pages(index, ranking[:8]))
    idf = corpus_idf(rows)
    texts = {row["page_id"]: row["text"] for row in rows}
    text = StructuredEvidence(args.question, idf, texts, mode="typed", bridge_weight=0.0)
    graph = build_graph(rows, index.page_vectors.detach().cpu(), semantic_top_k=3)
    result = run_muster_query(
        initial_ranking=ranking,
        relevance=relevance,
        graph=graph,
        text_state=text,
        visual_state=visual,
    )
    page_lookup = {row["page_id"]: row for row in rows}
    payload = {
        "question": args.question,
        "pdf": args.pdf.name,
        "model": args.model,
        "processor_model": processor_id,
        "native_top8": ranking[:8],
        "muster_top8": result["final_pages"],
        "muster_pages": [page_lookup[page] for page in result["final_pages"]],
        "candidate_pool": result["candidate_pool"],
        "routes": [route["pages"] for route in result["routes"]],
        "config": result["config"],
        "gold_used": False,
    }
    atomic_json(output, payload)
    return payload


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--model", default="vidore/colqwen2-v1.0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--page-batch-size", type=int, default=4)
    return parser


def main():
    args = build_parser().parse_args()
    payload = run(args)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "native_top8": payload["native_top8"],
        "muster_top8": payload["muster_top8"],
    }, indent=2))


if __name__ == "__main__":
    main()
