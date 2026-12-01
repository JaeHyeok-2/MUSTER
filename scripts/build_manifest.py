#!/usr/bin/env python3
"""Regenerate SHA-256 hashes for public release files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MANIFEST.sha256"
SKIP_TOP_LEVEL = {".git", "5143_MUSTER_Supplementary_Material"}


def main():
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == OUTPUT:
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] in SKIP_TOP_LEVEL or "__pycache__" in relative.parts:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  ./{relative.as_posix()}")
    OUTPUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} hashes to {OUTPUT.name}")


if __name__ == "__main__":
    main()
