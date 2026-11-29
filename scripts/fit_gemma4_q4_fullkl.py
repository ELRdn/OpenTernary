"""Bounded full-vocabulary Q4 distillation of one converged FP32 latent."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.full_kl import full_kl_chunked
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import LayerFitLinear, pull_latent_toward_g128
from openternary.research.ternary_convergence import convergence_report, nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--max-gpu-seconds", type=int, default=1800)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--proximity-weight", type=float, default=10.0)
    parser.add_argument("--hardness", type=float, default=1.0)
    parser.add_argument("--warm-start-run-dir", type=Path)
    parser.add_argument("--proximal-pull", type=float, default=0.0)
    args = parser.parse_args()
    if (
        args.output_dir.exists()
        or not 1 <= args.updates <= 100
        or args.max_gpu_seconds <= 0
        or args.learning_rate <= 0
        or args.proximity_weight < 0
        or not 0 <= args.hardness <= 1
        or not 0 <= args.proximal_pull < 1
    ):
        raise ValueError("invalid full-KL fit budget")
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    cache_path = cache_dir / "manifest.json"
    manifest = json.loads(cache_path.read_text(encoding="utf-8"))
    fit_path = args.fit_report.resolve(strict=True)
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("split") != "train"
        or not manifest.get("full_vocab_logits_cached")
        or manifest.get("source_identity") != snapshot_identity(source)
        or len(manifest.get("rows", [])) < 2
        or fit.get("status") != "LOCAL_LAYER_FIT_ONLY_NO_TERNARY_EXPORT"
        or fit.get("source_identity") != snapshot_identity(source)
        or fit.get("cache_manifest_sha256") != sha256_file(cache_path)
        or fit.get("module") != manifest.get("module")
        or not fit.get("rounds")
        or fit["rounds"][-1].get("convergence", {}).get("converged") is not True
    ):
        raise ValueError("Q4 full-KL teacher or converged fit provenance mismatch")
    last = fit["rounds"][-1]
    latent_path = fit_path.parent / last["latent_file"]
    if latent_path.resolve().parent != fit_path.parent or sha256_file(latent_path) != last["latent_sha256"]:
        raise ValueError("converged latent hash mismatch")
    with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"latent_fp32"}:
            raise ValueError("unexpected converged latent contents")
        starting_latent = handle.get_tensor("latent_fp32")
    actual_start_sha256 = last["latent_sha256"]
    warm_start = None
    if args.warm_start_run_dir:
        prior_root = args.warm_start_run_dir.resolve(strict=True)
        prior_identity_path = prior_root / "identity.json"
        prior_progress_path = prior_root / "progress.json"
        prior_identity = json.loads(prior_identity_path.read_text(encoding="utf-8"))
        prior_progress = json.loads(prior_progress_path.read_text(encoding="utf-8"))
        if (
            prior_identity.get("source_identity") != snapshot_identity(source)
            or prior_identity.get("cache_manifest_sha256") != sha256_file(cache_path)
            or prior_identity.get("module") != fit["module"]
            or prior_identity.get("rotation") != fit["rotation"]
            or prior_progress.get("status") != "COMPLETE_LATENT_ONLY"
            or not prior_progress.get("updates")
        ):
            raise ValueError("full-KL warm-start provenance mismatch")
        prior_last = prior_progress["updates"][-1]
        prior_latent_path = prior_root / prior_last["latent_file"]
        if (
            prior_latent_path.resolve().parent != prior_root
            or sha256_file(prior_latent_path) != prior_last["latent_sha256"]
        ):
            raise ValueError("full-KL warm-start latent hash mismatch")
        with safe_open(str(prior_latent_path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"latent_fp32"}:
                raise ValueError("unexpected full-KL warm-start tensors")
            starting_latent = handle.get_tensor("latent_fp32")
        actual_start_sha256 = prior_last["latent_sha256"]
        warm_start = {
            "prior_identity_sha256": sha256_file(prior_identity_path),
            "prior_progress_sha256": sha256_file(prior_progress_path),
            "prior_latent_sha256": prior_last["latent_sha256"],
        }
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    model.requires_grad_(False)
    name = fit["module"]
    original = model.get_submodule(name)
    if not isinstance(original, torch.nn.Linear):
        raise ValueError("full-KL target is not Linear")
    wrapper = LayerFitLinear(original.weight.detach().float(), name=name, rotation=fit["rotation"]).to("cuda:0")
    if starting_latent.shape != wrapper.latent.shape or not torch.isfinite(starting_latent).all():
        raise ValueError("converged latent shape/value mismatch")
    with torch.no_grad():
        wrapper.latent.copy_(starting_latent.to("cuda:0"))
    parent, role = name.rsplit(".", 1)
    model.get_submodule(parent).set_submodule(role, wrapper)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    wrapper.hardness = args.hardness
    optimizer = torch.optim.AdamW([wrapper.latent], lr=args.learning_rate, weight_decay=0)
    root = args.output_dir
    root.mkdir(parents=False)
    identity = {
        "source_identity": snapshot_identity(source),
        "cache_manifest_sha256": sha256_file(cache_path),
        "fit_report_sha256": sha256_file(fit_path),
        "starting_latent_sha256": actual_start_sha256,
        "warm_start": warm_start,
        "module": name,
        "rotation": fit["rotation"],
        "updates": args.updates,
        "learning_rate": args.learning_rate,
        "proximity_weight": args.proximity_weight,
        "proximal_pull": args.proximal_pull,
        "hardness": args.hardness,
        "temperature": 2.0,
        "full_vocabulary": True,
        "train_rows": len(manifest["rows"]) - 1,
        "held_train_rows": 1,
    }
    atomic_json(root / "identity.json", identity)
    progress: dict[str, object] = {"status": "IN_PROGRESS", "updates": []}
    started = time.monotonic()
    snapshots: list[torch.Tensor] = []
    try:
        for update in range(args.updates):
            if time.monotonic() - started > args.max_gpu_seconds:
                raise TimeoutError("full-KL GPU budget reached")
            entry = manifest["rows"][update % (len(manifest["rows"]) - 1)]
            path = cache_dir / entry["file"]
            if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
                raise ValueError("Q4 full-KL shard hash mismatch")
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                ids = handle.get_tensor("input_ids").long().unsqueeze(0).to("cuda:0")
                teacher = handle.get_tensor("logits_fp16").float().unsqueeze(0)
            mask = torch.ones(ids.shape, dtype=torch.float32, device="cuda:0")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            step_start = time.monotonic()
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits.float()
            kl = full_kl_chunked(logits, teacher, mask)
            with torch.no_grad():
                hard, _, _ = nearest_g128_ternary(wrapper.latent.detach())
            proximity = (wrapper.latent - hard).square().mean() / wrapper.latent.detach().square().mean().clamp_min(
                1e-8
            )
            loss = kl + args.proximity_weight * proximity
            if not torch.isfinite(loss):
                raise ValueError("nonfinite full-KL loss")
            loss.backward()
            if wrapper.latent.grad is None or not torch.isfinite(wrapper.latent.grad).all():
                raise ValueError("missing or nonfinite full-KL gradient")
            optimizer.step()
            pull_latent_toward_g128(wrapper.latent, args.proximal_pull)
            snapshots.append(wrapper.latent.detach().cpu().clone())
            if len(snapshots) > 3:
                snapshots.pop(0)
            checkpoint = root / f"latent-{update + 1:04d}.safetensors"
            save_file({"latent_fp32": snapshots[-1]}, str(checkpoint))
            row = {
                "update": update + 1,
                "file": entry["file"],
                "kl_t2": float(kl.detach()),
                "proximity": float(proximity.detach()),
                "latent_file": checkpoint.name,
                "latent_sha256": sha256_file(checkpoint),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "seconds": time.monotonic() - step_start,
            }
            progress["updates"].append(row)  # type: ignore[union-attr]
            atomic_json(root / "progress.json", progress)
            print(json.dumps(row), flush=True)
        progress["status"] = "COMPLETE_LATENT_ONLY"
        progress["convergence"] = (
            convergence_report(tuple(snapshots)) if len(snapshots) == 3 else "INSUFFICIENT_SNAPSHOTS"
        )
    except Exception as exc:
        progress["status"] = "FAILED"
        progress["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        atomic_json(root / "progress.json", progress)


if __name__ == "__main__":
    main()
