"""Measure the Q4 GGUF tensor budget before expanding beyond 205 projections."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from openternary.research.gguf_footprint import footprint_inventory
from openternary.research.q4_gguf_teacher import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    source = args.gguf.resolve(strict=True)
    actual_hash = sha256_file(source)
    if actual_hash != args.sha256:
        raise ValueError("GGUF source hash mismatch")
    reader = importlib.import_module("gguf").GGUFReader(source)
    report = footprint_inventory(reader, source.stat().st_size)
    report["gguf_sha256"] = actual_hash
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"entries", "largest_unconverted_by_bytes"}}
        )
    )


if __name__ == "__main__":
    main()
