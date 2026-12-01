#!/usr/bin/env python3
"""Fail if private paths or heavyweight artifacts enter the code release."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".bin", ".ckpt", ".joblib", ".log", ".npy", ".npz", ".pickle",
    ".pkl", ".pt", ".pth", ".safetensors",
}
FORBIDDEN_PARTS = {
    ".git", ".venv", "__pycache__", "cache", "caches", "checkpoints",
    "data", "models", "outputs", "results", "runs",
}
MAX_FILE_BYTES = 5 * 1024 * 1024
LOCAL_PRIVATE_DIRS = {".git", "5143_MUSTER_Supplementary_Material"}


def main():
    errors = []
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if relative.parts and relative.parts[0] in LOCAL_PRIVATE_DIRS:
            continue
        if any(part in FORBIDDEN_PARTS for part in relative.parts):
            errors.append(f"forbidden directory: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden artifact: {relative}")
        if path.stat().st_size > MAX_FILE_BYTES:
            errors.append(f"file larger than 5 MiB: {relative}")
        if path.suffix.lower() in {".py", ".md", ".json", ".toml", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            markers = ("/" + "home/", "CVPR" + "2027", "CUDA_VISIBLE_" + "DEVICES=")
            for marker in markers:
                if marker in text:
                    errors.append(f"private/runtime marker {marker!r}: {relative}")
        files.append(relative)
    if errors:
        print("Release check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Release check passed: {len(files)} files")


if __name__ == "__main__":
    main()
