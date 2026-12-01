#!/usr/bin/env python3
"""Render a checked result CSV as a compact Markdown table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DISPLAY = {
    "retriever": "Retriever",
    "method": "Method",
    "strict_pct": "Strict@8",
    "any_hit_pct": "Any-hit@8",
    "coverage_pct": "Coverage@8",
    "mrr_pct": "MRR@8",
    "multi_strict_pct": "Multi-ref Strict@8",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    with args.csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"empty result file: {args.csv_path}")
    fields = [field for field in DISPLAY if field in rows[0]]
    print("| " + " | ".join(DISPLAY[field] for field in fields) + " |")
    print("|" + "|".join("---" if index < 2 else "---:" for index in range(len(fields))) + "|")
    for row in rows:
        print("| " + " | ".join(row[field] for field in fields) + " |")


if __name__ == "__main__":
    main()
