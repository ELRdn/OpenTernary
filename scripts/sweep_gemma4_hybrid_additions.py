"""Validation-only sweep of one additional G128 ternary weight over the q hybrid.

Rows are independent single-module ablations; the sweep does not select a
final candidate or use the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark.quality import evaluate_perplexity
from openternary.benchmark.quality_runner import _load_dataset
from openternary.config.loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    source, quantized = args.source.resolve(), args.quantized.resolve()
    report = json.loads((quantized / "quantization.json").read_text(encoding="utf-8"))
    targets = {row["name"]: row for row in report["per_tensor"] if row["quantizable"]}
    q_names = {name for name in targets if ".self_attn.q_proj.weight" in name}
    if len(targets) != 205 or len(q_names) != 35:
        raise ValueError("canonical target contract mismatch")
    index = json.loads((quantized / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    data, data_fingerprint, _ = _load_dataset(args.data)
    data_sha256 = hashlib.sha256(args.data.read_bytes()).hexdigest()
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "auto", "dtype": "bf16", "seed": 42},
    )
    tokenizer = load_processor(cfg, source).tokenizer
    sequences = {
        language: [
            tokenizer(row["text"], return_tensors="pt", padding=False, truncation=False)["input_ids"][0]
            for row in data["splits"]["validation"]
            if row["language"] == language
        ]
        for language in ("en", "ja")
    }
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    parameters = dict(model.named_parameters())
    if not set(targets) <= parameters.keys():
        raise ValueError("model is missing target weights")

    def ppl() -> dict[str, float]:
        return {
            language: float(evaluate_perplexity(model, rows, max_length=128, stride=64, device="cuda:0")["perplexity"])
            for language, rows in sequences.items()
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as source_handle:
        with torch.no_grad():
            for name in sorted(q_names):
                with safe_open(quantized / index[name], framework="pt", device="cpu") as quant_handle:
                    parameters[name].copy_(quant_handle.get_tensor(name).to("cuda:0"))
        base = ppl()
        print(f"q baseline: {base}", flush=True)
        additions = sorted(set(targets) - q_names)
        if args.limit is not None:
            additions = additions[: args.limit]
        for position, name in enumerate(additions, start=1):
            start = time.monotonic()
            try:
                with torch.no_grad(), safe_open(quantized / index[name], framework="pt", device="cpu") as quant_handle:
                    parameters[name].copy_(quant_handle.get_tensor(name).to("cuda:0"))
                measured = ppl()
                row = {
                    "name": name,
                    "param_count": targets[name]["param_count"],
                    "base_ppl": base,
                    "candidate_ppl": measured,
                    "dataset_fingerprint": data_fingerprint,
                    "data_sha256": data_sha256,
                    "elapsed_s": time.monotonic() - start,
                }
            except Exception as exc:
                row = {"name": name, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                with torch.no_grad():
                    parameters[name].copy_(source_handle.get_tensor(name).to("cuda:0"))
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            if position % 10 == 0 or position == len(additions):
                print(f"completed {position}/{len(additions)}: {name}", flush=True)


if __name__ == "__main__":
    main()
