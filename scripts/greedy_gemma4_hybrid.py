"""Validation-only greedy promotion of ternary modules over the q hybrid.

Each proposed addition is evaluated after all previously accepted additions.
The untouched test split is reserved for one final selected candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark.acceptance import compare_quality_metrics
from openternary.benchmark.quality_runner import run_quality_benchmark
from openternary.config.loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ranked", type=Path, required=True)
    parser.add_argument("--bf16-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    source, quantized = args.source.resolve(), args.quantized.resolve()
    baseline = json.loads(args.bf16_quality.read_text(encoding="utf-8"))
    report = json.loads((quantized / "quantization.json").read_text(encoding="utf-8"))
    targets = {row["name"]: row for row in report["per_tensor"] if row["quantizable"]}
    q_names = {name for name in targets if ".self_attn.q_proj.weight" in name}
    if len(targets) != 205 or len(q_names) != 35:
        raise ValueError("canonical target contract mismatch")
    index = json.loads((quantized / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    ranked = [json.loads(line) for line in args.ranked.read_text(encoding="utf-8").splitlines()]
    ranked = [row for row in ranked if "error" not in row]
    ranked.sort(
        key=lambda row: (
            row["candidate_ppl"]["en"] / baseline["summary"]["general_ppl"]
            + row["candidate_ppl"]["ja"] / baseline["summary"]["japanese_ppl"]
        )
    )
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "auto", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    parameters = dict(model.named_parameters())
    selected = set(q_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)

    def evaluate(label: str) -> dict[str, Any]:
        quality = run_quality_benchmark(
            cfg, args.data, model=model, processor=processor, split="validation", max_length=128, stride=64
        )
        if quality["protocol_fingerprint"] != baseline["protocol_fingerprint"]:
            raise ValueError("quality protocol differs from BF16 baseline")
        if quality["dataset_fingerprint"] != baseline["dataset_fingerprint"]:
            raise ValueError("quality data differs from BF16 baseline")
        detail = args.output.with_name(f"{args.output.stem}.{label}.quality.json")
        detail.write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
        return cast(dict[str, Any], quality)

    def append(row: dict) -> None:
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as source_handle:
        with torch.no_grad():
            for name in sorted(q_names):
                with safe_open(quantized / index[name], framework="pt", device="cpu") as handle:
                    parameters[name].copy_(handle.get_tensor(name).to("cuda:0"))
        q_quality = evaluate("q-base")
        q_gate = compare_quality_metrics(baseline["summary"], q_quality["summary"])
        if not q_gate["accepted"]:
            raise ValueError("q hybrid failed starting quality gate")
        append({"step": 0, "accepted": True, "summary": q_quality["summary"], "selected_modules": len(selected)})
        for position, row in enumerate(ranked[: args.limit], start=1):
            name = row["name"]
            if name in selected:
                continue
            try:
                with torch.no_grad(), safe_open(quantized / index[name], framework="pt", device="cpu") as handle:
                    parameters[name].copy_(handle.get_tensor(name).to("cuda:0"))
                quality = evaluate(f"step{position:03d}")
                gate = compare_quality_metrics(baseline["summary"], quality["summary"])
                accepted = bool(gate["accepted"])
                if accepted:
                    selected.add(name)
                append(
                    {
                        "step": position,
                        "name": name,
                        "param_count": targets[name]["param_count"],
                        "accepted": accepted,
                        "summary": quality["summary"],
                        "quality_gate": gate,
                        "selected_modules": len(selected),
                    }
                )
            except Exception as exc:
                accepted = False
                append({"step": position, "name": name, "accepted": False, "error": f"{type(exc).__name__}: {exc}"})
            finally:
                if not accepted:
                    with torch.no_grad():
                        parameters[name].copy_(source_handle.get_tensor(name).to("cuda:0"))
    selection = {
        "selected_names": sorted(selected),
        "selected_names_sha256": hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest(),
        "ternary_module_count": len(selected),
        "ternary_parameter_count": sum(targets[name]["param_count"] for name in selected),
        "eligible_module_count": len(targets),
        "eligible_parameter_count": sum(row["param_count"] for row in targets.values()),
        "source": str(source),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in selection.items() if key != "selected_names"}), flush=True)


if __name__ == "__main__":
    main()
