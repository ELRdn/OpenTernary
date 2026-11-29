"""Compare Gemma 4 shared-K/V gradients with and without checkpointing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.lrqat_linear import install_global_ternary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.source.resolve()
    rotations, _ = load_rotation_plan(args.manifest, source)
    names = (
        "model.language_model.layers.14.self_attn.k_proj",
        "model.language_model.layers.14.self_attn.v_proj",
        "model.language_model.layers.15.self_attn.q_proj",
    )
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    text_model = model.get_submodule("model.language_model")
    text_model.config._attn_implementation = "eager"
    shared_layers = text_model.config.num_kv_shared_layers
    if shared_layers != 20:
        raise ValueError(f"unexpected shared K/V layer count: {shared_layers}")
    modules = install_global_ternary(model, {name: rotations[name] for name in names}, rank=8, seed=42)
    model.train()
    token_ids = processor.tokenizer("Short text for shared key value gradient verification.", return_tensors="pt")[
        "input_ids"
    ].to("cuda:0")
    results = []
    for checkpointing in (False, True):
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        logits = model(input_ids=token_ids, use_cache=False).logits.float()
        loss = logits[..., :16].square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite checkpoint comparison loss")
        loss.backward()
        gradients = {}
        for name, module in modules.items():
            if module.adapter_b is None or module.adapter_b.grad is None or module.log_scale.grad is None:
                raise ValueError(f"missing gradient: {name}")
            gradients[name] = {
                "adapter_b": module.adapter_b.grad.detach().float().cpu().clone(),
                "scale": module.log_scale.grad.detach().float().cpu().clone(),
            }
        results.append(
            {
                "checkpointing": checkpointing,
                "loss": float(loss.item()),
                "logits": logits.detach().cpu(),
                "gradients": gradients,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            }
        )
        del logits, loss
        torch.cuda.empty_cache()
    off, on = results
    rows = {}
    for name in names:
        rows[name] = {}
        for key in ("adapter_b", "scale"):
            left, right = off["gradients"][name][key], on["gradients"][name][key]
            if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                raise ValueError(f"nonfinite gradient: {name}.{key}")
            rows[name][key] = float((left - right).norm() / left.norm().clamp_min(1e-12))
    max_diff = max(value for row in rows.values() for value in row.values())
    logit_diff = float((off["logits"] - on["logits"]).abs().max().item())
    passed = max_diff <= 1e-3 and logit_diff <= 1e-4 and abs(off["loss"] - on["loss"]) <= 1e-5
    report = {
        "status": "PASS" if passed else "FAIL",
        "source": str(source),
        "shared_kv_layers": shared_layers,
        "selected_targets": names,
        "checkpoint_off_peak_vram_bytes": off["peak_vram_bytes"],
        "checkpoint_on_peak_vram_bytes": on["peak_vram_bytes"],
        "loss_without": off["loss"],
        "loss_with": on["loss"],
        "max_logit_abs_difference": logit_diff,
        "gradient_relative_differences": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
