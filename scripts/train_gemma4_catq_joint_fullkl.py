"""Bounded full-vocabulary KL ablation from the frozen window checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import export_bundle, verify_bundle
from openternary.research.catq_no_rotation import install_catq_targets, trainable_registry
from openternary.research.full_kl import full_kl_chunked
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--initial-trainables", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.max_updates <= 8:
        raise ValueError("joint smoke must use 1..8 updates")
    source = args.source.resolve()
    manifest = args.manifest.resolve()
    cache = args.teacher_cache.resolve()
    initial = args.initial_trainables.resolve()
    root = args.run_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    names = canonical_target_names(manifest, source)
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if (
        cache_manifest.get("status") != "COMPLETE"
        or cache_manifest.get("source_identity") != snapshot_identity(source)
        or cache_manifest.get("temperature") != 2.0
        or cache_manifest.get("top_k") != 64
        or cache_manifest.get("attention") != "eager"
    ):
        raise ValueError("teacher cache mismatch")
    rows = cache_manifest["entries"]["train"][: args.max_updates]
    if len(rows) != args.max_updates:
        raise ValueError("insufficient train cache rows")
    root.mkdir(parents=False)
    identity = {
        "status": "IN_PROGRESS",
        "recipe": "catq-inspired-no-rotation-g128-v1+hard-factor-fullkl-smoke-v1",
        "source_identity": snapshot_identity(source),
        "canonical_manifest_sha256": sha256_file(manifest),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "initial_trainables_sha256": sha256_file(initial),
        "target_count": len(names),
        "seed": 42,
        "hard": True,
        "sharpness": 2.0,
        "stable_lowrank_outer": True,
        "trainables": "mu_factor,log_scale_factor,log_threshold_factor; A/B frozen",
        "objective": "temperature-2 full-vocabulary chunked KL + 0.1 next-token CE",
        "teacher": "same frozen BF16 source with all 205 quantizers disabled, computed on each train row",
        "learning_rate": 1e-4,
        "max_updates": args.max_updates,
        "max_nonpad_tokens": 2**20,
        "max_gpu_seconds": 0.8 * 24 * 3600,
    }
    atomic_json(root / "identity.json", identity)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    started = time.monotonic()
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_catq_targets(model, names, rank=8, seed=42, stable_lowrank_outer=True)
    saved = load_file(str(initial), device="cpu")
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(saved) != expected:
        raise ValueError("initial trainable parameter set mismatch")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved:
                parameter.copy_(saved[name].to(parameter.device))
    for module in modules.values():
        module.hard = True
        module.sharpness = 2.0
        assert module.adapter_a is not None and module.adapter_b is not None
        module.adapter_a.requires_grad_(False)
        module.adapter_b.requires_grad_(False)
    registry = trainable_registry(modules)
    params = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if {entry["name"] for entry in registry} != {name for name, _ in params}:
        raise ValueError("trainable registry mismatch")
    identity["trainable_registry"] = registry
    atomic_json(root / "identity.json", identity)
    optimizer = torch.optim.AdamW((parameter for _, parameter in params), lr=1e-4, weight_decay=0)
    model.train()
    progress: dict[str, Any] = {"status": "IN_PROGRESS", "updates": [], "processed_nonpad_tokens": 0}
    for index, entry in enumerate(rows):
        shard = cache / entry["file"]
        if sha256_file(shard) != entry["sha256"]:
            raise ValueError("teacher shard hash mismatch")
        tensors = load_file(str(shard), device="cpu")
        ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
        attention = tensors["attention_mask"].long().unsqueeze(0).to("cuda:0")
        mask = tensors["loss_mask"].float().unsqueeze(0).to("cuda:0")
        tokens = int(attention.sum().item())
        if progress["processed_nonpad_tokens"] + tokens > identity["max_nonpad_tokens"]:
            raise ValueError("pilot token budget exceeded")
        if time.monotonic() - started > identity["max_gpu_seconds"]:
            raise TimeoutError("GPU phase budget stop")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        step_started = time.monotonic()
        model.eval()
        for module in modules.values():
            module.quant_enabled = False
        with torch.no_grad():
            teacher_logits_cpu = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float().cpu()
        for module in modules.values():
            module.quant_enabled = True
        model.train()
        teacher_logz_cpu = torch.logsumexp(teacher_logits_cpu / 2.0, dim=-1)
        top_logits = teacher_logits_cpu.gather(-1, tensors["teacher_top_ids"].long().unsqueeze(0))
        top_probs = (top_logits / 2.0 - teacher_logz_cpu.unsqueeze(-1)).exp()
        max_teacher_cache_delta = float(
            (top_probs - tensors["teacher_top_probs"].unsqueeze(0)).abs()[mask.cpu().bool()].max()
        )
        if max_teacher_cache_delta > 1e-3:
            raise ValueError("live BF16 teacher and frozen teacher cache disagree")
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
        kl = full_kl_chunked(logits, teacher_logits_cpu, mask)
        ce_items = functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
        )
        ce = (ce_items * mask[:, :-1].reshape(-1)).sum() / mask.sum()
        loss = kl + 0.1 * ce
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for _, parameter in params):
            raise ValueError("missing or nonfinite gradient")
        optimizer.step()
        row = {
            "update": index + 1,
            "row_id": entry["row_id"],
            "shard_sha256": entry["sha256"],
            "nonpad_tokens": tokens,
            "kl": float(kl.item()),
            "ce": float(ce.item()),
            "loss": float(loss.item()),
            "max_teacher_cache_top_probability_delta": max_teacher_cache_delta,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "update_seconds": time.monotonic() - step_started,
        }
        progress["updates"].append(row)
        progress["processed_nonpad_tokens"] += tokens
        atomic_json(root / "progress.json", progress)
        print(json.dumps(row), flush=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainables = {
        name: parameter.detach().cpu().contiguous() for name, parameter in model.named_parameters() if name in expected
    }
    temporary = root / "trainables.tmp"
    save_file(trainables, str(temporary))
    temporary.replace(root / "trainables.safetensors")
    bundle = root / "hard_bundle"
    bundle_manifest = export_bundle(bundle, modules, source=source, rotation_manifest=manifest)
    verify_bundle(bundle, source=source, rotation_manifest=manifest)
    progress.update(
        status="HARD_BUNDLE_EXPORTED_NOT_QUALITY_ACCEPTED",
        hard_only_nonpad_tokens=progress["processed_nonpad_tokens"],
        trainables_sha256=sha256_file(root / "trainables.safetensors"),
        bundle_manifest_sha256=sha256_file(bundle_manifest),
        elapsed_seconds=time.monotonic() - started,
    )
    atomic_json(root / "progress.json", progress)
    print(json.dumps({key: value for key, value in progress.items() if key != "updates"}), flush=True)


if __name__ == "__main__":
    main()
