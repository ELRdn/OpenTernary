"""Audit BF16 NLL on two fixed train-cache text rows, without accessing dev/test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.catq_quality_audit import audit_perplexity_reference
from openternary.research.global_ternary.contracts import sha256_file
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, cache, output = (path.resolve() for path in (args.source, args.teacher_cache, args.output))
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("source_identity") != snapshot_identity(source):
        raise ValueError("teacher cache/source mismatch")
    entries = [
        next(row for row in manifest["entries"]["train"] if row["language"] == lang and row["kind"] == "text")
        for lang in ("en", "ja")
    ]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={
            "model.id": str(source),
            "device": "cuda",
            "dtype": "bf16",
            "seed": 42,
        },
    )
    processor = load_processor(cfg, source)
    tokenizer = getattr(processor, "tokenizer", processor)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    model.eval()
    rows = []
    for entry in entries:
        path = cache / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError("teacher cache shard changed")
        tensors = load_file(str(path), device="cpu")
        if not bool(tensors["attention_mask"].bool().all()):
            raise ValueError("audit requires unpadded text")
        row = audit_perplexity_reference(model, tensors["input_ids"].long())
        row.update(
            {
                "row_id": entry["row_id"],
                "language": entry["language"],
                "shard_sha256": entry["sha256"],
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "final_logit_softcapping": model.config.get_text_config().final_logit_softcapping,
            }
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "status": "PASS_BF16_NLL_REFERENCE" if all(row["passed"] for row in rows) else "FAIL_BF16_NLL_REFERENCE",
        "scope": "Two fixed training text shards; score-only reference on actual BF16 output logits",
        "source_identity": snapshot_identity(source),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "max_length": 128,
        "stride": 64,
        "rows": rows,
        "final_test_accessed": False,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    if not all(row["passed"] for row in rows):
        raise RuntimeError("independent NLL reference failed")


if __name__ == "__main__":
    main()
