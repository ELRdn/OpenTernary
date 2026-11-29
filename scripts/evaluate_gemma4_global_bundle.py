"""Fresh-process BF16 or hard-bundle quality evaluation on a frozen split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark.quality_runner import run_quality_benchmark
from openternary.config.loader import load_config
from openternary.research.global_ternary.artifacts import install_exported_bundle
from openternary.research.global_ternary.contracts import quality_gate, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rotation-manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--final-lock", type=Path)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source = args.source.resolve()
    if args.split == "test":
        if args.final_lock is None:
            raise ValueError("sealed final test requires an explicit locked recipe")
        lock = json.loads(args.final_lock.read_text(encoding="utf-8"))
        candidate_hash = sha256_file(args.bundle.resolve() / "manifest.json") if args.bundle else None
        if (
            lock.get("status") != "LOCKED"
            or lock.get("final_data_sha256") != sha256_file(args.data.resolve())
            or not lock.get("candidate_bundle_manifest_sha256")
            or (candidate_hash is not None and candidate_hash != lock["candidate_bundle_manifest_sha256"])
            or not lock.get("recipe")
            or not lock.get("training_seed")
        ):
            raise ValueError("final-test recipe, candidate, or data lock mismatch")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    count = 0
    if args.bundle is not None:
        count = len(
            install_exported_bundle(model, args.bundle.resolve(), source=source, rotation_manifest=args.rotation_manifest)
        )
        if count != 205:
            raise ValueError("incomplete hard bundle installation")
    quality = run_quality_benchmark(
        cfg, args.data.resolve(), model=model, processor=processor, split=args.split, max_length=128, stride=64
    )
    report = {
        "status": "MEASURED_NOT_AUTOMATICALLY_ACCEPTED",
        "split": args.split,
        "data_sha256": sha256_file(args.data.resolve()),
        "bundle_manifest_sha256": sha256_file(args.bundle.resolve() / "manifest.json") if args.bundle else None,
        "installed_targets": count,
        "quality": quality,
    }
    if args.baseline_report is not None:
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        control = baseline["quality"]
        if (
            baseline["data_sha256"] != report["data_sha256"]
            or baseline["split"] != args.split
            or control["dataset_fingerprint"] != quality["dataset_fingerprint"]
            or control["protocol_fingerprint"] != quality["protocol_fingerprint"]
        ):
            raise ValueError("BF16/candidate quality protocol mismatch")
        report["quality_gate"] = quality_gate(control["summary"], quality["summary"])
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({key: value for key, value in report.items() if key != "quality"}), flush=True)


if __name__ == "__main__":
    main()
