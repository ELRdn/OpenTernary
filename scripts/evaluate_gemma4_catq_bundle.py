"""Fresh-process new-dev evaluation of a code/scale-only no-rotation 205 bundle."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import install_bundle, untargeted_parameter_fingerprint
from openternary.research.catq_quality_trace import quality_with_token_trace
from openternary.research.global_ternary.contracts import canonical_target_names, quality_gate, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--canonical-manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_fraction <= 0.8:
        raise ValueError("GPU memory fraction must be in (0, 0.8]")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    source, manifest, bundle, data = (
        args.source.resolve(),
        args.canonical_manifest.resolve(),
        args.bundle.resolve(),
        args.data.resolve(),
    )
    baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    if baseline.get("split") != "validation" or baseline.get("data_sha256") != sha256_file(data):
        raise ValueError("matched BF16 new-dev report required")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    print(json.dumps({"stage": "loaded", "elapsed_seconds": time.monotonic() - started}), flush=True)
    names = canonical_target_names(manifest, source)
    untargeted_before = untargeted_parameter_fingerprint(model, names)
    print(json.dumps({"stage": "source_hash_complete", "elapsed_seconds": time.monotonic() - started}), flush=True)
    installed = install_bundle(model, bundle, source=source, rotation_manifest=manifest)
    if len(installed) != 205:
        raise ValueError("incomplete 205 bundle")
    untargeted_after = untargeted_parameter_fingerprint(model, names)
    if untargeted_before != untargeted_after:
        raise ValueError("untargeted source parameters changed")
    print(json.dumps({"stage": "bundle_verified", "elapsed_seconds": time.monotonic() - started}), flush=True)
    quality, token_trace = quality_with_token_trace(cfg, data, model=model, processor=processor)
    control = baseline["quality"]
    if (
        control["dataset_fingerprint"] != quality["dataset_fingerprint"]
        or control["protocol_fingerprint"] != quality["protocol_fingerprint"]
    ):
        raise ValueError("quality protocol mismatch")
    gate = quality_gate(control["summary"], quality["summary"])
    report = {
        "status": "PASS_DEV_ONLY" if gate["passed"] else "FAIL_QUALITY",
        "split": "validation",
        "data_sha256": sha256_file(data),
        "bundle_manifest_sha256": sha256_file(bundle / "manifest.json"),
        "installed_targets": len(installed),
        "quality": quality,
        "quality_gate": gate,
        "gpu_memory_fraction_cap": args.gpu_memory_fraction,
        "untargeted_parameters": {"unchanged": True, **untargeted_after},
        "instruction_token_trace": token_trace,
        "attention_implementation": "eager",
        "elapsed_seconds": time.monotonic() - started,
        "evaluator_sha256": sha256_file(Path(__file__)),
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "installed_targets": len(installed),
                "summary": quality["summary"],
                "quality_gate": gate,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
