"""Cache fixed BF16 eager teacher top-64 plus tail for frozen train/dev rows."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.global_ternary.data import token_windows
from openternary.research.global_ternary.math import coarse_teacher_distribution
from openternary.services.identity import snapshot_identity


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def balanced_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Stable interleaving of the four language/task groups."""
    groups = [
        sorted(
            (row for row in rows if row["language"] == language and row["kind"] == kind),
            key=lambda row: row["document_id"],
        )
        for language, kind in (("en", "text"), ("ja", "text"), ("en", "qa"), ("ja", "qa"))
    ]
    if sum(map(len, groups)) != len(rows):
        raise ValueError("unexpected language/kind in global data")
    return [row for group in itertools.zip_longest(*groups) for row in group if row is not None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows-per-split", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-windows-per-document", type=int, default=2)
    args = parser.parse_args()
    source, data_path, output_dir = args.source.resolve(), args.data.resolve(), args.output_dir.resolve()
    if output_dir.exists() or args.max_rows_per_split < 0:
        raise FileExistsError(output_dir) if output_dir.exists() else ValueError("negative max-rows")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or set(data) != {"schema_version", "source_revisions", "train", "dev"}:
        raise ValueError("unexpected global data schema")
    output_dir.mkdir(parents=False)
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, object] = {
        "status": "IN_PROGRESS",
        "source_identity": snapshot_identity(source),
        "data_sha256": sha256_file(data_path),
        "teacher_dtype": "bfloat16",
        "attention": "eager",
        "temperature": 2.0,
        "top_k": 64,
        "seq_len": args.seq_len,
        "max_windows_per_document": args.max_windows_per_document,
        "window_policy": "english_text_one_window_other_text_up_to_limit_qa_one_window",
        "max_rows_per_split": args.max_rows_per_split,
        "entries": {"train": [], "dev": []},
    }
    write_manifest(manifest_path, manifest)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    started = time.monotonic()
    try:
        for split in ("train", "dev"):
            rows = balanced_rows(data[split])
            if args.max_rows_per_split:
                rows = rows[: args.max_rows_per_split]
            for row_index, row in enumerate(rows):
                windows = token_windows(
                    row,
                    processor,
                    length=args.seq_len,
                    max_windows=1
                    if row["language"] == "en" and row["kind"] == "text"
                    else args.max_windows_per_document,
                )
                if not windows:
                    raise ValueError(f"no valid token windows: {row['id']}")
                for window_index, window in enumerate(windows):
                    ids = window["input_ids"].unsqueeze(0).to("cuda:0")
                    with torch.no_grad():
                        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
                        indices, top_probs, tail = coarse_teacher_distribution(logits, 64, 2)
                    tensors = {
                        "input_ids": window["input_ids"].cpu().to(torch.int32).contiguous(),
                        "attention_mask": window["attention_mask"].cpu().to(torch.int8).contiguous(),
                        "loss_mask": window["loss_mask"].cpu().to(torch.int8).contiguous(),
                        "position_ids": torch.arange(ids.shape[-1], dtype=torch.int32),
                        "teacher_top_ids": indices[0].cpu().to(torch.int32).contiguous(),
                        "teacher_top_probs": top_probs[0].cpu().to(torch.float32).contiguous(),
                        "teacher_tail_prob": tail[0].cpu().to(torch.float32).contiguous(),
                    }
                    name = f"{split}-{row_index:05d}-{window_index:02d}.safetensors"
                    path = output_dir / name
                    save_file(tensors, str(path))
                    entry = {
                        "file": name,
                        "sha256": sha256_file(path),
                        "document_id": row["document_id"],
                        "row_id": row.get("id", row["document_id"]),
                        "language": row["language"],
                        "kind": row["kind"],
                        "input_tokens": int(ids.numel()),
                        "scored_tokens": int(window["loss_mask"].sum().item()),
                    }
                    manifest["entries"][split].append(entry)  # type: ignore[index]
                if row_index % 16 == 15:
                    manifest["elapsed_s"] = time.monotonic() - started
                    write_manifest(manifest_path, manifest)
                    print(f"[teacher-cache] {split} {row_index + 1}/{len(rows)}", flush=True)
        manifest["status"] = "COMPLETE"
        manifest["elapsed_s"] = time.monotonic() - started
        write_manifest(manifest_path, manifest)
    except Exception as exc:
        manifest["status"] = "FAILED"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["elapsed_s"] = time.monotonic() - started
        write_manifest(manifest_path, manifest)
        raise
    print(
        json.dumps(
            {"status": manifest["status"], "counts": {key: len(value) for key, value in manifest["entries"].items()}}
        ),
        flush=True,
    )  # type: ignore[union-attr]


if __name__ == "__main__":
    main()
