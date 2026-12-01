#!/usr/bin/env python3
"""Print deterministic MUSTER query units for one question."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from residual_evidence_graph.query_units import StructuredEvidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--idf", type=Path, help="Optional token-to-IDF JSON")
    args = parser.parse_args()
    idf = json.loads(args.idf.read_text()) if args.idf else {}
    state = StructuredEvidence(args.question, idf, texts={})
    rows = [
        {"type": kind, "tokens": list(tokens), "weight": weight}
        for kind, tokens, weight in state.units
    ]
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
