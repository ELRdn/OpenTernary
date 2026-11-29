"""Score the verified Q4 GGUF teacher through the same HF new-dev quality path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.catq_quality_trace import quality_with_token_trace
from openternary.research.global_ternary.contracts import quality_gate, sha256_file
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--quality-data", type=Path, required=True)
    parser.add_argument("--bf16-baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    source = args.source.resolve(strict=True)
    gguf = args.gguf.resolve(strict=True)
    data = args.quality_data.resolve(strict=True)
    baseline_path = args.bf16_baseline.resolve(strict=True)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("protocol", {}).get("split") != "validation":
        raise ValueError("matched BF16 validation quality baseline required")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, gguf, expected_sha256=args.gguf_sha256)
    processor = load_processor(config, source)
    quality, trace = quality_with_token_trace(config, data, model=model, processor=processor)
    if (
        quality["dataset_fingerprint"] != baseline.get("dataset_fingerprint")
        or quality["protocol_fingerprint"] != baseline.get("protocol_fingerprint")
    ):
        raise ValueError("Q4 teacher quality protocol mismatch")
    report = {
        "status": "Q4_GGUF_TEACHER_HF_NEW_DEV_QUALITY_ONLY",
        "split": "validation",
        "source_identity": snapshot_identity(source),
        "bridge": bridge,
        "data_sha256": sha256_file(data),
        "baseline_sha256": sha256_file(baseline_path),
        "quality": quality,
        "quality_gate_vs_bf16": quality_gate(baseline["summary"], quality["summary"]),
        "instruction_token_trace": trace,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": quality["summary"], "gate_vs_bf16": report["quality_gate_vs_bf16"]}), flush=True)


if __name__ == "__main__":
    main()
