"""Screen sensitivity to restoring one ternary q projection at a time.

The fast pass scores only validation cases where BF16 and the q hybrid differ.
Every promising selection still requires the complete frozen validation suite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark.runner import _run_single_prompt
from openternary.config.loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bf16-quality", type=Path, required=True)
    parser.add_argument("--q-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, quantized = args.source.resolve(), args.quantized.resolve()
    bf16 = json.loads(args.bf16_quality.read_text(encoding="utf-8"))
    q_report = json.loads(args.q_quality.read_text(encoding="utf-8"))
    dataset = json.loads(args.data.read_text(encoding="utf-8"))
    bf16_results = {row["id"]: row for row in bf16["instructions"]["results"]}
    q_results = {row["id"]: row for row in q_report["instructions"]["results"]}
    discordant = [
        case
        for case in dataset["instruction_cases"]["validation"]
        if bf16_results[case["id"]]["exact_match"] != q_results[case["id"]]["exact_match"]
    ]
    if not discordant or len(discordant) > len(dataset["instruction_cases"]["validation"]):
        raise ValueError("invalid discordant validation case set")
    q_quant = json.loads((quantized / "quantization.json").read_text(encoding="utf-8"))
    q_names = sorted(row["name"] for row in q_quant["per_tensor"] if row["quantizable"])
    if len(q_names) != 35 or any(".self_attn.q_proj.weight" not in name for name in q_names):
        raise ValueError("expected saved 35-q hybrid")
    index = json.loads((quantized / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(quantized), "device": "auto", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, quantized)
    model = load_model(cfg, quantized, torch.bfloat16, {"": "cuda:0"}).eval()
    parameters = dict(model.named_parameters())
    generation = {"do_sample": False, "num_beams": 1, "max_new_tokens": 64}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as source_handle:
        for position, name in enumerate(q_names, start=1):
            try:
                with torch.no_grad():
                    parameters[name].copy_(source_handle.get_tensor(name).to("cuda:0"))
                responses = {}
                for case in discordant:
                    output = _run_single_prompt(
                        processor=processor,
                        model=model,
                        prompt=case["prompt"],
                        thinking=False,
                        generation_kwargs=generation,
                    )
                    responses[case["id"]] = str(output["parsed_output_text"])
                correct = sum(responses[case["id"]] == case["expected"] for case in discordant)
                row = {
                    "name": name,
                    "correct_discordant": correct,
                    "total_discordant": len(discordant),
                    "responses": responses,
                }
            except Exception as exc:
                row = {"name": name, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                with torch.no_grad(), safe_open(quantized / index[name], framework="pt", device="cpu") as quant_handle:
                    parameters[name].copy_(quant_handle.get_tensor(name).to("cuda:0"))
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            print(f"{position}/{len(q_names)} {name}: {row.get('correct_discordant', row.get('error'))}", flush=True)


if __name__ == "__main__":
    main()
