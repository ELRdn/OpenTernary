"""Approved one-pass R1 F/U hard-ternary response repair v2."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_checked import install_checked_targets
from openternary.research.catq_followup_joint import atomic_json, digest
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.response_repair import region_loss, response_mask
from openternary.services.identity import snapshot_identity


def load_shard(cache: Path, entry: dict) -> tuple[torch.Tensor, torch.Tensor]:
    path = cache / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"cache shard changed: {path}")
    tensors = load_file(str(path), device="cpu")
    ids = tensors["input_ids"].long().flatten()
    mask = tensors["loss_mask"].bool().flatten()
    if len(ids) != entry["input_tokens"] or int(mask.sum()) != entry["scored_tokens"]:
        raise ValueError("cache token/mask count mismatch")
    return ids, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initial-trainables", type=Path, required=True)
    parser.add_argument("--initial-bundle-manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("R1-F", "R1-U"), required=True)
    parser.add_argument("--max-this-call", type=int, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if args.max_this_call < 1:
        raise ValueError("invalid call update limit")
    source = args.source.resolve()
    names = canonical_target_names(args.manifest, source)
    if len(names) != 205:
        raise ValueError("canonical target count changed")
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    cache_manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if (schedule["status"] != "FROZEN_BEFORE_TRAINING"
            or schedule["recipe"] != "gemma4-t3-response-repair-v2-one-pass"
            or schedule["final_test_access_count"] != 0
            or split["final_test_access_count"] != 0):
        raise ValueError("repair data is not frozen")
    if schedule["source_split_sha256"] != sha256_file(args.split):
        raise ValueError("repair split hash changed")
    if schedule["replay_cache_manifest_sha256"] != sha256_file(args.cache / "manifest.json"):
        raise ValueError("replay cache hash changed")
    objective = args.arm[:2]
    unlocked = args.arm.endswith("U")
    arm_schedule = schedule["r1"]
    planned_updates = arm_schedule["updates"]
    identity = {
        "recipe": "gemma4-t3-response-repair-v2-one-pass",
        "arm": args.arm,
        "source_identity": snapshot_identity(source),
        "canonical_manifest_sha256": sha256_file(args.manifest),
        "initial_trainables_sha256": sha256_file(args.initial_trainables),
        "initial_hard_manifest_sha256": sha256_file(args.initial_bundle_manifest),
        "cache_manifest_sha256": sha256_file(args.cache / "manifest.json"),
        "repair_split_sha256": sha256_file(args.split),
        "schedule_sha256": sha256_file(args.schedule),
        "teacher_identity_sha256": sha256_file(args.responses / "identity.json"),
        "target_count": len(names), "seed": 42, "hard": True,
        "sharpness": 2.0, "stable_lowrank_outer": True,
        "checkpointing": "non-reentrant", "checkpoint_every": 8,
        "checkpoint_slots": 2, "max_updates": planned_updates,
        "max_nonpad_tokens": arm_schedule["student_nonpad_tokens"],
        "trainables": "factor plus rank8 A/B" if unlocked else "factor only; rank8 A/B frozen",
        "factor_lr": 1e-4, "adapter_lr": 3e-5 if unlocked else None,
        "weight_decay": 0.0, "betas": [0.9, 0.999], "eps": 1e-8, "grad_clip": None,
        "temperature": 2.0, "full_vocab_kl": True,
        "loss": "R0:KL+0.1CE" if objective == "R0" else "R1:0.5*(CE_answer+0.5KL_answer)+0.5*(KL_replay+0.1CE_replay)",
        "gpu_fraction_cap": 0.8,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    root = args.root.resolve()
    if root.exists():
        if json.loads((root / "identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("resume identity mismatch")
    else:
        root.mkdir(parents=False)
        atomic_json(root / "identity.json", identity)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(config_path="configs/gemma4-e2b.yaml", cli_overrides={
        "model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42,
    })
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_checked_targets(model, names, rank=8, seed=42, stable_lowrank_outer=True)
    saved = load_file(str(args.initial_trainables), device="cpu")
    expected = {
        f"{name}.{part}" for name in names
        for part in ("adapter_a", "adapter_b", "mu_factor", "log_scale_factor", "log_threshold_factor")
    }
    if set(saved) != expected:
        raise ValueError("all 205 initial latent parameters are required")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved:
                parameter.copy_(saved[name].to(parameter.device))
    del saved
    for module in modules.values():
        module.hard = True
        module.sharpness = 2.0
        if not unlocked:
            assert module.adapter_a is not None and module.adapter_b is not None
            module.adapter_a.requires_grad_(False)
            module.adapter_b.requires_grad_(False)
    factors, adapters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (adapters if name.endswith(("adapter_a", "adapter_b")) else factors).append((name, parameter))
    if len(factors) != 615 or len(adapters) != (410 if unlocked else 0):
        raise ValueError("F/U optimizer registry mismatch")
    groups = [{"params": [p for _, p in factors], "lr": 1e-4}]
    if unlocked:
        groups.append({"params": [p for _, p in adapters], "lr": 3e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    atomic_json(root / "TRAINABLE_PARAMETER_AUDIT.json", {
        "arm": args.arm, "factor_tensors": len(factors), "adapter_tensors": len(adapters),
        "factor_bytes": sum(p.numel() * p.element_size() for _, p in factors),
        "adapter_bytes": sum(p.numel() * p.element_size() for _, p in adapters),
        "all_205_adapter_names_present": len(adapters) == 410 if unlocked else True,
        "optimizer_rule": {"factor_lr": 1e-4, "adapter_lr": 3e-5 if unlocked else None, "weight_decay": 0.0},
    })
    params = factors + adapters
    progress = {"status": "IN_PROGRESS", "updates": [], "processed_nonpad_tokens": 0,
                "response_loss_active_tokens": 0, "complete_teacher_answers": 0}
    cursor = 0
    started = time.monotonic()
    prior_seconds = 0.0
    pointer_path = root / "checkpoint_latest.json"
    if pointer_path.exists():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        checkpoint = root / pointer["file"]
        if checkpoint.resolve().parent != root or sha256_file(checkpoint) != pointer["sha256"]:
            raise ValueError("resume checkpoint hash mismatch")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["cursor"] != pointer["cursor"]:
            raise ValueError("resume cursor mismatch")
        with torch.no_grad():
            for name, parameter in params:
                parameter.copy_(state["parameters"][name].to(parameter.device))
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        cursor = state["cursor"]
        progress = state["progress"]
        prior_seconds = state["elapsed_seconds"]
        if len(progress["updates"]) != cursor:
            raise ValueError("resume progress mismatch")

    def checkpoint_at(step: int) -> None:
        current = json.loads(pointer_path.read_text(encoding="utf-8"))["file"] if pointer_path.exists() else None
        filename = "checkpoint_b.pt" if current == "checkpoint_a.pt" else "checkpoint_a.pt"
        state = {
            "identity": identity, "cursor": step,
            "parameters": {name: p.detach().cpu().clone() for name, p in params},
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(), "progress": progress,
            "elapsed_seconds": prior_seconds + time.monotonic() - started,
        }
        destination = root / filename
        temporary = root / (filename + ".tmp")
        torch.save(state, temporary)
        temporary.replace(destination)
        atomic_json(pointer_path, {"file": filename, "sha256": sha256_file(destination), "cursor": step})

    def forward_region(ids_cpu: torch.Tensor, mask_cpu: torch.Tensor, *, response: bool):
        ids = ids_cpu.unsqueeze(0).to("cuda:0")
        mask = mask_cpu.unsqueeze(0).to("cuda:0")
        attention = torch.ones_like(ids)
        model.eval()
        for module in modules.values():
            module.quant_enabled = False
        with torch.no_grad():
            teacher_cpu = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float().cpu()
        for module in modules.values():
            module.quant_enabled = True
        model.train()
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
        loss, kl, ce = region_loss(logits, teacher_cpu, ids, mask, response=response)
        first_hash = digest(logits) if len(progress["updates"]) == 0 else None
        return loss, float(kl.item()), float(ce.item()), first_hash

    end = min(planned_updates, cursor + args.max_this_call)
    for index in range(cursor, end):
        if datetime.now(UTC) >= deadline:
            raise TimeoutError("registered cumulative repair deadline")
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        step_started = time.monotonic()
        if objective == "R0":
            cache_index = arm_schedule["cache_indices"][index]
            entry = cache_manifest["entries"]["train"][cache_index]
            ids_cpu, mask_cpu = load_shard(args.cache, entry)
            loss, kl, ce, first_hash = forward_region(ids_cpu, mask_cpu, response=False)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite R0 loss")
            loss.backward()
            tokens, answer_positions, complete = len(ids_cpu), 0, 0
            replay_kl, replay_ce = kl, ce
            response_kl = response_ce = None
        else:
            pair = arm_schedule["pairs"][index]
            response_index = pair["response_index"]
            row = split["train"][response_index]
            record = json.loads((args.responses / f"reply-{response_index:04d}.json").read_text(encoding="utf-8"))
            if record["id"] != row["id"] or record["empty_excluded"]:
                raise ValueError("response record mismatch")
            seq = row["prompt_input_ids"] + record["teacher_generated_token_ids"]
            response_ids = torch.tensor(seq, dtype=torch.long)
            response_loss_mask = response_mask(len(row["prompt_input_ids"]), len(seq))
            response_loss, response_kl, response_ce, first_hash = forward_region(
                response_ids, response_loss_mask, response=True
            )
            if not torch.isfinite(response_loss):
                raise ValueError("nonfinite response loss")
            (0.5 * response_loss).backward()
            del response_loss
            replay_entry = cache_manifest["entries"]["train"][pair["replay_index"]]
            replay_ids, replay_mask = load_shard(args.cache, replay_entry)
            replay_loss, replay_kl, replay_ce, _ = forward_region(replay_ids, replay_mask, response=False)
            if not torch.isfinite(replay_loss):
                raise ValueError("nonfinite replay loss")
            (0.5 * replay_loss).backward()
            loss = 0.5 * (response_ce + 0.5 * response_kl) + 0.5 * (replay_kl + 0.1 * replay_ce)
            tokens = len(response_ids) + len(replay_ids)
            answer_positions = int(response_loss_mask.sum())
            complete = int(record["emitted_stop"])
            kl, ce = None, None
        if any(p.grad is None or not torch.isfinite(p.grad).all() for _, p in params):
            raise ValueError("missing or nonfinite factor/adapter gradient")
        adapter_nonzero = sum(int(bool(p.grad.abs().sum())) for _, p in adapters)
        grad_norm = sum(float(p.grad.float().norm()) for _, p in params)
        optimizer.step()
        progress["processed_nonpad_tokens"] += tokens
        progress["response_loss_active_tokens"] += answer_positions
        progress["complete_teacher_answers"] += complete
        row_out = {
            "update": index + 1, "nonpad_tokens": tokens, "response_loss_active_tokens": answer_positions,
            "complete_teacher_answer": complete, "loss": float(loss if isinstance(loss, float) else loss.item()),
            "response_kl": response_kl, "response_ce": response_ce,
            "replay_kl": replay_kl, "replay_ce": replay_ce,
            "adapter_nonzero_gradient_tensors": adapter_nonzero,
            "gradient_norm_sum": grad_norm,
            "initial_logits_sha256": first_hash,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "update_seconds": time.monotonic() - step_started,
        }
        progress["updates"].append(row_out)
        if progress["processed_nonpad_tokens"] > identity["max_nonpad_tokens"]:
            raise ValueError("arm token budget exceeded")
        atomic_json(root / "progress.json", progress)
        if (index + 1) % 8 == 0 or index + 1 == end:
            checkpoint_at(index + 1)
            print(json.dumps({"arm": args.arm, **row_out}), flush=True)
    if end == planned_updates:
        progress["status"] = "SCREEN_ENDPOINT_COMPLETE"
        atomic_json(root / "progress.json", progress)
        saved_final = {name: p.detach().cpu().contiguous() for name, p in params}
        # A/B remain part of the export input even when frozen.
        if not unlocked:
            for name, module in modules.items():
                assert module.adapter_a is not None and module.adapter_b is not None
                saved_final[f"{name}.adapter_a"] = module.adapter_a.detach().cpu().contiguous()
                saved_final[f"{name}.adapter_b"] = module.adapter_b.detach().cpu().contiguous()
        temporary = root / "trainables.tmp"
        save_file(saved_final, str(temporary))
        temporary.replace(root / "trainables.safetensors")
        progress["trainables_sha256"] = sha256_file(root / "trainables.safetensors")
        atomic_json(root / "progress.json", progress)
    print(json.dumps({"arm": args.arm, "status": progress["status"], "cursor": end,
                      "nonpad_tokens": progress["processed_nonpad_tokens"],
                      "response_loss_active_tokens": progress["response_loss_active_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
