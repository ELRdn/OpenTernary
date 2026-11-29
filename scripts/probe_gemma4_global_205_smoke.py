"""One-update full-205 LR-QAT feasibility probe; never selects a quality candidate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as functional

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.contracts import canonical_target_names
from openternary.research.global_ternary.lrqat_linear import install_global_ternary
from openternary.research.global_ternary.math import coarse_kl, coarse_teacher_distribution


def write_report(path: Path, report: dict[str, object]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.source.resolve()
    names = canonical_target_names(args.manifest.resolve(), source)
    started = time.monotonic()
    report: dict[str, object] = {"status": "STARTED", "target_count": len(names), "source": str(source)}
    write_report(args.output, report)
    try:
        rotations, _ = load_rotation_plan(args.manifest, source)
        if set(rotations) != set(names):
            raise ValueError("rotation and canonical target sets differ")
        cfg = load_config(
            config_path="configs/gemma4-e2b.yaml",
            cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
        )
        processor = load_processor(cfg, source)
        model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
        text_model = model.get_submodule("model.language_model")
        text_model.config._attn_implementation = "eager"
        ids = processor.tokenizer("A short English sentence for a gradient smoke test.", return_tensors="pt")[
            "input_ids"
        ].to("cuda:0")
        with torch.no_grad():
            teacher_logits = model(input_ids=ids, use_cache=False).logits.float()
            top_ids, top_probs, tail = coarse_teacher_distribution(teacher_logits, 64, 2)
        report["teacher_ready_s"] = time.monotonic() - started
        write_report(args.output, report)
        modules = install_global_ternary(model, rotations, rank=8, seed=42)
        report["installed_targets"] = len(modules)
        report["install_s"] = time.monotonic() - started
        write_report(args.output, report)
        model.eval()
        for module in modules.values():
            module.lambda_mix = 0.0
        with torch.no_grad():
            lambda_zero_logits = model(input_ids=ids, use_cache=False).logits.float()
        report["lambda_zero_logits_relative_mse"] = float(
            ((lambda_zero_logits - teacher_logits).square().mean() / teacher_logits.square().mean()).item()
        )
        report["lambda_zero_top1_equal"] = bool(torch.equal(lambda_zero_logits.argmax(-1), teacher_logits.argmax(-1)))
        report["lambda_zero_s"] = time.monotonic() - started
        write_report(args.output, report)
        for module in modules.values():
            module.lambda_mix = 1.0
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        adapter_b = [module.adapter_b for module in modules.values() if module.adapter_b is not None]
        adapters = [
            parameter
            for module in modules.values()
            for parameter in (module.adapter_a, module.adapter_b)
            if parameter is not None
        ]
        scales = [module.log_scale for module in modules.values()]
        optimizer = torch.optim.AdamW(
            [
                {"params": adapters, "lr": 1e-4, "weight_decay": 0.0},
                {"params": scales, "lr": 1e-5, "weight_decay": 0.0},
            ]
        )
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits.float()
        mask = torch.ones_like(ids, dtype=torch.float32)
        kl = coarse_kl(logits, top_ids, top_probs, tail, temperature=2, mask=mask)
        ce = functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        loss = kl + 0.1 * ce
        if not torch.isfinite(loss):
            raise ValueError("nonfinite full-205 smoke loss")
        report["initial_hard_kl"] = float(kl.item())
        report["initial_hard_ce"] = float(ce.item())
        report["forward_s"] = time.monotonic() - started
        write_report(args.output, report)
        loss.backward()
        nonzero_b = sum(parameter.grad is not None and parameter.grad.abs().max().item() > 0 for parameter in adapter_b)
        finite_scales = sum(
            parameter.grad is not None and torch.isfinite(parameter.grad).all().item() for parameter in scales
        )
        report["nonzero_adapter_b_gradients"] = nonzero_b
        report["finite_scale_gradients"] = finite_scales
        report["backward_s"] = time.monotonic() - started
        report["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        write_report(args.output, report)
        if nonzero_b != 205 or finite_scales != 205:
            raise ValueError("missing or invalid full-205 gradients")
        torch.nn.utils.clip_grad_norm_([*adapters, *scales], 1.0)
        optimizer.step()
        report["update_count"] = 1
        report["status"] = "PASS_RESOURCE_SMOKE_ONLY"
        report["elapsed_s"] = time.monotonic() - started
        write_report(args.output, report)
    except Exception as exc:
        report["status"] = "FAIL_RESOURCE_SMOKE"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        report["elapsed_s"] = time.monotonic() - started
        write_report(args.output, report)
        raise
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
