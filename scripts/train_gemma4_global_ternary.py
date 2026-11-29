"""Bounded full-205 global symmetric ternary training from a fixed teacher cache."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.lrqat_linear import LRQATTernaryLinear, install_global_ternary
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cache_entries(cache_dir: Path, source: Path, data: Path) -> list[dict[str, Any]]:
    cache = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    if (
        cache.get("status") != "COMPLETE"
        or cache.get("source_identity") != snapshot_identity(source)
        or cache.get("data_sha256") != sha256_file(data)
        or cache.get("teacher_dtype") != "bfloat16"
        or cache.get("attention") != "eager"
        or cache.get("temperature") != 2.0
        or cache.get("top_k") != 64
        or not cache.get("entries", {}).get("train")
        or not cache.get("entries", {}).get("dev")
    ):
        raise ValueError("teacher cache provenance or completion mismatch")
    return cast(list[dict[str, Any]], cache["entries"]["train"])


def load_example(cache_dir: Path, entry: dict[str, Any]) -> dict[str, torch.Tensor]:
    path = cache_dir / entry["file"]
    if path.resolve().parent != cache_dir.resolve() or sha256_file(path) != entry["sha256"]:
        raise ValueError(f"teacher cache shard hash mismatch: {entry['file']}")
    tensors = load_file(str(path), device="cpu")
    required = {
        "input_ids",
        "attention_mask",
        "loss_mask",
        "position_ids",
        "teacher_top_ids",
        "teacher_top_probs",
        "teacher_tail_prob",
    }
    if set(tensors) != required:
        raise ValueError("teacher cache tensor set mismatch")
    length = tensors["input_ids"].numel()
    if (
        tensors["teacher_top_ids"].shape != (length, 64)
        or tensors["teacher_top_probs"].shape != (length, 64)
        or tensors["teacher_tail_prob"].shape != (length,)
        or tensors["loss_mask"].shape != (length,)
        or int(tensors["loss_mask"].sum()) != entry["scored_tokens"]
        or not torch.isfinite(tensors["teacher_top_probs"]).all()
        or not torch.isfinite(tensors["teacher_tail_prob"]).all()
        or (tensors["teacher_tail_prob"] < 0).any()
        or not torch.allclose(
            tensors["teacher_top_probs"].sum(-1) + tensors["teacher_tail_prob"],
            torch.ones(length),
            atol=2e-5,
        )
    ):
        raise ValueError("invalid cached teacher distribution or mask")
    return {name: tensor.to("cuda:0") for name, tensor in tensors.items()}


def optimizer_for(modules: dict[str, LRQATTernaryLinear]) -> torch.optim.AdamW:
    adapters = [
        parameter
        for module in modules.values()
        for parameter in (module.adapter_a, module.adapter_b)
        if parameter is not None
    ]
    scales = [module.log_scale for module in modules.values()]
    groups = [{"params": scales, "lr": 1e-5, "weight_decay": 0.0}]
    if adapters:
        groups.insert(0, {"params": adapters, "lr": 1e-4, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def save_checkpoint(
    path: Path,
    modules: dict[str, LRQATTernaryLinear],
    optimizer: torch.optim.AdamW,
    *,
    state: dict[str, Any],
    rng: random.Random,
) -> None:
    parameters = {
        name: {
            "log_scale": module.log_scale.detach().cpu().clone(),
            "adapter_a": module.adapter_a.detach().cpu().clone() if module.adapter_a is not None else None,
            "adapter_b": module.adapter_b.detach().cpu().clone() if module.adapter_b is not None else None,
        }
        for name, module in modules.items()
    }
    payload = {
        "schema_version": 1,
        "state": state,
        "parameters": parameters,
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, modules: dict[str, LRQATTernaryLinear], optimizer: torch.optim.AdamW, rng: random.Random
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or set(payload.get("parameters", {})) != set(modules):
        raise ValueError("checkpoint schema or target set mismatch")
    with torch.no_grad():
        for name, module in modules.items():
            saved = payload["parameters"][name]
            module.log_scale.copy_(saved["log_scale"].to(module.log_scale.device))
            if module.adapter_a is not None and module.adapter_b is not None:
                module.adapter_a.copy_(saved["adapter_a"].to(module.adapter_a.device))
                module.adapter_b.copy_(saved["adapter_b"].to(module.adapter_b.device))
            elif saved["adapter_a"] is not None or saved["adapter_b"] is not None:
                raise ValueError("checkpoint rank mismatch")
    optimizer.load_state_dict(payload["optimizer"])
    rng.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    return cast(dict[str, Any], payload["state"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--arm", choices=("scale_only_global_control", "ternary_lrqat_rank8", "ternary_lrqat_rank16"), required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-updates", type=int, default=8)
    parser.add_argument("--planned-token-budget", type=int, default=2**20)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_updates < 1 or args.checkpoint_every < 1 or not (1 <= args.planned_token_budget <= 2**23):
        raise ValueError("invalid bounded training request")
    source, manifest, data, cache_dir, run_dir = (
        args.source.resolve(),
        args.manifest.resolve(),
        args.data.resolve(),
        args.teacher_cache.resolve(),
        args.run_dir.resolve(),
    )
    names = canonical_target_names(manifest, source)
    entries = cache_entries(cache_dir, source, data)
    rank = 0 if args.arm == "scale_only_global_control" else 8 if args.arm == "ternary_lrqat_rank8" else 16
    if rank == 16:
        raise ValueError("rank16 requires an audited rank8 plateau and is not opened by this script yet")
    if run_dir.exists() and not args.resume:
        raise FileExistsError(run_dir)
    if not run_dir.exists() and args.resume:
        raise FileNotFoundError(run_dir)
    if args.resume and (run_dir / "STOP_AT_CHECKPOINT").exists():
        raise ValueError("remove the acknowledged stop marker before resuming")
    if not args.resume:
        run_dir.mkdir(parents=False)
    identity = {
        "source_identity": snapshot_identity(source),
        "rotation_manifest_sha256": sha256_file(manifest),
        "data_sha256": sha256_file(data),
        "teacher_cache_manifest_sha256": sha256_file(cache_dir / "manifest.json"),
        "arm": args.arm,
        "rank": rank,
        "seed": args.seed,
        "planned_token_budget": args.planned_token_budget,
        "target_count": len(names),
    }
    if args.resume:
        if json.loads((run_dir / "identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("resume identity mismatch")
    else:
        with (run_dir / "identity.json").open("x", encoding="utf-8") as handle:
            json.dump(identity, handle, indent=2)
    started = time.monotonic()
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": args.seed},
    )
    rotations, _ = load_rotation_plan(manifest, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_global_ternary(model, rotations, rank=rank, seed=args.seed)
    if set(modules) != set(names):
        raise ValueError("incomplete global target installation")
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = optimizer_for(modules)
    rng = random.Random(args.seed)
    state: dict[str, Any] = {
        "update": 0,
        "processed_tokens": 0,
        "processed_nonpad_tokens": 0,
        "hard_updates": 0,
        "cursor": 0,
        "order": list(range(len(entries))),
        "epoch": 0,
    }
    rng.shuffle(state["order"])
    checkpoint_path = run_dir / "checkpoint_latest.pt"
    if args.resume:
        state = load_checkpoint(checkpoint_path, modules, optimizer, rng)
        if "processed_nonpad_tokens" not in state or "hard_updates" not in state:
            raise ValueError("checkpoint predates the non-pad resource accounting contract")
    terminal_path = run_dir / "terminal_status.json"
    metrics_path = run_dir / "training_metrics.jsonl"
    if args.resume:
        if not metrics_path.is_file():
            raise ValueError("resume metrics are missing")
        last_metric = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
        if (
            last_metric["update"] != state["update"]
            or last_metric["processed_nonpad_tokens"] != state["processed_nonpad_tokens"]
        ):
            raise ValueError("resume metrics do not match the checkpoint cursor")
    stop_at_checkpoint = run_dir / "STOP_AT_CHECKPOINT"
    requested_stop = False
    try:
        while state["update"] < args.max_updates and state["processed_nonpad_tokens"] < args.planned_token_budget:
            if state["cursor"] == len(state["order"]):
                state["cursor"] = 0
                state["epoch"] += 1
                rng.shuffle(state["order"])
            entry = entries[state["order"][state["cursor"]]]
            if state["processed_nonpad_tokens"] + entry["input_tokens"] > args.planned_token_budget:
                break
            tensors = load_example(cache_dir, entry)
            ids = tensors["input_ids"].long().unsqueeze(0)
            attention = tensors["attention_mask"].long().unsqueeze(0)
            loss_mask = tensors["loss_mask"].float().unsqueeze(0)
            scored = int(loss_mask.sum().item())
            nonpad = int(attention.sum().item())
            if nonpad != entry["input_tokens"]:
                raise ValueError("teacher cache non-pad token count mismatch")
            if scored < 1:
                raise ValueError("zero scored tokens")
            progress = state["processed_nonpad_tokens"] / max(1, args.planned_token_budget // 4)
            lambda_mix = 1.0 if rank == 0 else min(1.0, progress)
            for module in modules.values():
                module.lambda_mix = lambda_mix
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            update_started = time.monotonic()
            logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
            kl = coarse_kl(
                logits,
                tensors["teacher_top_ids"].long().unsqueeze(0),
                tensors["teacher_top_probs"].unsqueeze(0),
                tensors["teacher_tail_prob"].unsqueeze(0),
                temperature=2,
                mask=loss_mask,
            )
            next_ce = functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
            )
            ce = (next_ce * loss_mask[:, :-1].reshape(-1)).sum() / loss_mask.sum()
            loss = kl + 0.1 * ce
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in params):
                raise ValueError("missing or nonfinite global parameter gradient")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            state["cursor"] += 1
            state["update"] += 1
            state["processed_tokens"] += scored
            state["processed_nonpad_tokens"] += nonpad
            state["hard_updates"] += int(lambda_mix == 1.0)
            metric = {
                "update": state["update"],
                "processed_tokens": state["processed_tokens"],
                "processed_nonpad_tokens": state["processed_nonpad_tokens"],
                "input_nonpad_tokens": nonpad,
                "scored_tokens": scored,
                "row_id": entry["row_id"],
                "language": entry["language"],
                "kind": entry["kind"],
                "lambda_mix": lambda_mix,
                "coarse_kl": float(kl.detach().item()),
                "next_token_ce": float(ce.detach().item()),
                "gradient_norm": float(grad_norm.item()),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "update_seconds": time.monotonic() - update_started,
            }
            if state["update"] % args.checkpoint_every == 0 or state["update"] == args.max_updates:
                save_checkpoint(checkpoint_path, modules, optimizer, state=state, rng=rng)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric, ensure_ascii=False) + "\n")
            print(json.dumps(metric), flush=True)
            if stop_at_checkpoint.exists() and state["update"] % args.checkpoint_every == 0:
                requested_stop = True
                break
            if time.monotonic() - started >= 0.8 * 24 * 3600:
                break
        terminal = {
            "status": "PAUSED_AT_CHECKPOINT"
            if requested_stop
            else "SMOKE_COMPLETE_NOT_QUALITY_ACCEPTED"
            if state["update"] >= args.max_updates
            else "STOPPED_RESOURCE_LIMIT",
            "update": state["update"],
            "processed_tokens": state["processed_tokens"],
            "processed_nonpad_tokens": state["processed_nonpad_tokens"],
            "planned_token_budget": args.planned_token_budget,
            "hard_training_complete": rank == 0 or state["hard_updates"] > 0,
            "elapsed_s": time.monotonic() - started,
            "max_updates": args.max_updates,
        }
        if not checkpoint_path.exists():
            save_checkpoint(checkpoint_path, modules, optimizer, state=state, rng=rng)
        atomic_json(terminal_path, terminal)
    except Exception as exc:
        terminal = {
            "status": "FAILED_TRAINING",
            "error": f"{type(exc).__name__}: {exc}",
            "update": state["update"],
            "processed_tokens": state["processed_tokens"],
            "processed_nonpad_tokens": state["processed_nonpad_tokens"],
            "elapsed_s": time.monotonic() - started,
        }
        atomic_json(terminal_path, terminal)
        if state["update"] and not checkpoint_path.exists():
            save_checkpoint(checkpoint_path, modules, optimizer, state=state, rng=rng)
        raise
    print(json.dumps(terminal), flush=True)


if __name__ == "__main__":
    main()
