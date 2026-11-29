"""Check frozen validation instructions for pre-ranked single-module additions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.adapters.runtime import load_model, load_processor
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
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()
    source, quantized = args.source.resolve(), args.quantized.resolve()
    report = json.loads((quantized / "quantization.json").read_text(encoding="utf-8"))
    q_names = sorted(row["name"] for row in report["per_tensor"] if row["quantizable"] and ".q_proj." in row["name"])
    if len(q_names) != 35:
        raise ValueError("expected canonical q-projection set")
    index = json.loads((quantized / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    ranked = [json.loads(line) for line in args.ranked.read_text(encoding="utf-8").splitlines()]
    ranked = [row for row in ranked if "error" not in row]
    bf16 = json.loads(args.bf16_quality.read_text(encoding="utf-8"))["summary"]
    ranked.sort(
        key=lambda row: (
            row["candidate_ppl"]["en"] / bf16["general_ppl"] + row["candidate_ppl"]["ja"] / bf16["japanese_ppl"]
        )
    )
    selected = ranked[: args.top]
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "auto", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in q_names:
            with safe_open(quantized / index[name], framework="pt", device="cpu") as handle:
                params[name].copy_(handle.get_tensor(name).to("cuda:0"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as source_handle:
        for rank, row in enumerate(selected, start=1):
            name = row["name"]
            try:
                with torch.no_grad(), safe_open(quantized / index[name], framework="pt", device="cpu") as handle:
                    params[name].copy_(handle.get_tensor(name).to("cuda:0"))
                quality = run_quality_benchmark(
                    cfg, args.data, model=model, processor=processor, split="validation", max_length=128, stride=64
                )
                detail = args.output.with_name(f"{args.output.stem}.rank{rank:02d}.json")
                detail.write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
                result = {"rank": rank, "name": name, "param_count": row["param_count"], "summary": quality["summary"]}
            except Exception as exc:
                result = {"rank": rank, "name": name, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                with torch.no_grad():
                    params[name].copy_(source_handle.get_tensor(name).to("cuda:0"))
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
