"""Fresh-process one-update replay for the no-rotation research recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_no_rotation import install_catq_targets, trainable_registry
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def digest(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().contiguous().cpu()
    return hashlib.sha256(contiguous.view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("one", "all"), required=True)
    parser.add_argument("--rank", type=int, choices=(0, 8, 64), default=8)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--trace-first-b", action="store_true")
    parser.add_argument("--stable-lowrank-cpu", action="store_true")
    parser.add_argument("--stable-lowrank-outer", action="store_true")
    parser.add_argument("--initial-trainables", type=Path)
    parser.add_argument("--factors-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source, manifest, cache = args.source.resolve(), args.manifest.resolve(), args.teacher_cache.resolve()
    names = canonical_target_names(manifest, source)
    chosen = names if args.mode == "all" else ("model.language_model.layers.0.self_attn.q_proj",)
    if not set(chosen) <= set(names):
        raise ValueError("noncanonical target")
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if (
        cache_manifest.get("status") != "COMPLETE"
        or cache_manifest.get("source_identity") != snapshot_identity(source)
        or cache_manifest.get("temperature") != 2.0
        or cache_manifest.get("top_k") != 64
        or cache_manifest.get("attention") != "eager"
    ):
        raise ValueError("teacher cache mismatch")
    entry = cache_manifest["entries"]["train"][0]
    shard = cache / entry["file"]
    if sha256_file(shard) != entry["sha256"]:
        raise ValueError("teacher shard hash mismatch")
    tensors = load_file(str(shard), device="cpu")
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if args.stable_lowrank_cpu:
        torch.set_num_threads(1)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    started = time.monotonic()
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_catq_targets(
        model,
        chosen,
        rank=args.rank,
        seed=42,
        stable_lowrank_cpu=args.stable_lowrank_cpu,
        stable_lowrank_outer=args.stable_lowrank_outer,
    )
    if args.initial_trainables is not None:
        saved = load_file(str(args.initial_trainables.resolve()), device="cpu")
        expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        if set(saved) != expected:
            raise ValueError("initial trainable parameter set mismatch")
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in saved:
                    parameter.copy_(saved[name].to(parameter.device))
    if args.factors_only:
        for module in modules.values():
            assert module.adapter_a is not None and module.adapter_b is not None
            module.adapter_a.requires_grad_(False)
            module.adapter_b.requires_grad_(False)
    for module in modules.values():
        module.hard = args.hard
        module.sharpness = 2.0
    model.train()
    if args.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    registry = trainable_registry(modules)
    params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if len(params) != len(registry):
        raise ValueError("trainable registry mismatch")
    optimizer = torch.optim.AdamW((p for _, p in params), lr=1e-4, weight_decay=0)
    ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
    attention = tensors["attention_mask"].long().unsqueeze(0).to("cuda:0")
    loss_mask = tensors["loss_mask"].float().unsqueeze(0).to("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
    kl = coarse_kl(
        logits,
        tensors["teacher_top_ids"].long().unsqueeze(0).to("cuda:0"),
        tensors["teacher_top_probs"].unsqueeze(0).to("cuda:0"),
        tensors["teacher_tail_prob"].unsqueeze(0).to("cuda:0"),
        temperature=2,
        mask=loss_mask,
    )
    next_ce = functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
    )
    ce = (next_ce * loss_mask[:, :-1].reshape(-1)).sum() / loss_mask.sum()
    loss = kl + 0.1 * ce
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    logit_hash = digest(logits)
    loss.backward()
    gradients = {name: digest(param.grad) for name, param in params if param.grad is not None}
    if len(gradients) != len(params):
        raise ValueError("missing gradient")
    if any(not torch.isfinite(param.grad).all() for _, param in params):
        raise ValueError("nonfinite gradient")
    if args.trace_first_b:
        first = dict(params)["model.language_model.layers.0.self_attn.q_proj.adapter_b"]
        assert first.grad is not None
        save_file(
            {"gradient": first.grad.detach().cpu().contiguous()}, str(args.output.with_suffix(".grad.safetensors"))
        )
    optimizer.step()
    result = {
        "status": "ONE_UPDATE_COMPLETE",
        "mode": args.mode,
        "rank": args.rank,
        "checkpoint": args.checkpoint,
        "hard": args.hard,
        "stable_lowrank_cpu": args.stable_lowrank_cpu,
        "stable_lowrank_outer": args.stable_lowrank_outer,
        "initial_trainables_sha256": sha256_file(args.initial_trainables.resolve())
        if args.initial_trainables is not None
        else None,
        "factors_only": args.factors_only,
        "target_count": len(modules),
        "input_row": entry["row_id"],
        "input_sha256": entry["sha256"],
        "source_identity": snapshot_identity(source),
        "manifest_sha256": sha256_file(manifest),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "trainable_registry": registry,
        "logits_sha256": logit_hash,
        "kl": float(kl.item()),
        "ce": float(ce.item()),
        "gradient_sha256": gradients,
        "post_step_sha256": {name: digest(param) for name, param in params},
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"trainable_registry", "gradient_sha256", "post_step_sha256"}
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
