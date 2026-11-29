"""Freeze disjoint Q4 train-side rows before expensive teacher caching."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from openternary.adapters.runtime import load_processor
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.services.identity import snapshot_identity
from scripts.cache_gemma4_q4_projection import selected_training_rows, training_window


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    parser.add_argument("--start-row", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--selection-rows", type=int, required=True)
    parser.add_argument("--exclude-cache-dir", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        args.output.exists() or args.start_row < 0 or args.rows < 4 or args.rows % 4
        or args.train_rows < 4 or args.train_rows % 4 or args.selection_rows < 4
        or args.selection_rows % 4 or args.train_rows + args.selection_rows >= args.rows
        or (args.rows - args.train_rows - args.selection_rows) % 4
    ):
        raise ValueError("invalid balanced Q4 schedule or existing output")
    source = args.source.resolve(strict=True)
    data_path = args.data.resolve(strict=True)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("invalid frozen data schema")
    config = load_config("configs/gemma4-e2b.yaml", cli_overrides={"model.id": str(source)})
    processor = load_processor(config, source)
    skipped: list[str] = []
    chosen = selected_training_rows(data, args.rows, processor, skipped, start_row=args.start_row)
    rows = [
        {"id": str(row.get("document_id", row.get("id"))), "language": row["language"],
         "kind": row["kind"], "tokens": int(training_window(row, processor).numel())}
        for row in chosen
    ]
    ids = {row["id"] for row in rows}
    held_ids = {str(row.get("document_id", row.get("id"))) for row in data.get("held", [])}
    if len(ids) != args.rows or ids & held_ids:
        raise ValueError("Q4 schedule repeats or overlaps frozen held rows")
    expected_groups = {
        (language, kind): args.rows // 4 for language in ("en", "ja") for kind in ("text", "chat")
    }
    if Counter((row["language"], row["kind"]) for row in rows) != expected_groups:
        raise ValueError("Q4 schedule group imbalance")
    excluded = {}
    for cache_dir in args.exclude_cache_dir:
        path = cache_dir.resolve(strict=True) / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != "COMPLETE" or manifest.get("split") != "train"
            or manifest.get("data_sha256") != sha256_file(data_path)
            or manifest.get("teacher_gguf_sha256") != args.gguf_sha256
            or ids & {row["id"] for row in manifest.get("rows", [])}
        ):
            raise ValueError("Q4 schedule overlaps or mismatches excluded cache")
        excluded[str(cache_dir.resolve())] = sha256_file(path)
    payload = {
        "status": "PREFLIGHT_ONLY_NO_GPU_CACHE", "source_identity": snapshot_identity(source),
        "data_sha256": sha256_file(data_path), "teacher_gguf_sha256": args.gguf_sha256,
        "start_row": args.start_row, "skipped_overlong_ids": skipped,
        "excluded_cache_manifests": excluded,
        "groups": {f"{language}_{kind}": count for (language, kind), count in expected_groups.items()},
        "total_tokens": sum(row["tokens"] for row in rows),
        "train": rows[: args.train_rows],
        "selection": rows[args.train_rows : args.train_rows + args.selection_rows],
        "audit": rows[args.train_rows + args.selection_rows :],
    }
    if args.dry_run:
        print(json.dumps({"status": payload["status"], "groups": payload["groups"],
                          "total_tokens": payload["total_tokens"], "excluded": excluded}))
        return
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "groups": payload["groups"],
                      "total_tokens": payload["total_tokens"]}))


if __name__ == "__main__":
    main()
