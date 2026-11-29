"""Versioned follow-up factor training with registered order and bounded rolling state."""

from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import UTC
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_checked import install_checked_targets as install_catq_targets
from openternary.research.catq_no_rotation import trainable_registry
from openternary.research.full_kl import full_kl_chunked
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def run_followup_joint(
    *,
    source: Path,
    manifest: Path,
    teacher_cache: Path,
    initial_trainables: Path,
    root: Path,
    updates: int,
    stop_after: int,
    loss_mode: str,
    resume: bool,
    trace_hashes: bool,
    seed: int,
    row_order: list[int],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Use full-model non-reentrant checkpointing and commit state every eight updates."""
    if not 1 <= stop_after <= updates <= 4096 or loss_mode not in ("coarse", "full"):
        raise ValueError("invalid bounded joint run")
    if trace_hashes and updates > 10:
        raise ValueError("full replay traces are limited to ten updates")
    source, manifest, cache, initial, root = (
        path.resolve() for path in (source, manifest, teacher_cache, initial_trainables, root)
    )
    names = canonical_target_names(manifest, source)
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    source_id = snapshot_identity(source)
    if (
        cache_manifest.get("status") != "COMPLETE"
        or cache_manifest.get("source_identity") != source_id
        or cache_manifest.get("temperature") != 2.0
        or cache_manifest.get("top_k") != 64
        or cache_manifest.get("attention") != "eager"
    ):
        raise ValueError("teacher cache mismatch")
    rows = cache_manifest["entries"]["train"]
    if len(row_order) != updates or any(index < 0 or index >= len(rows) for index in row_order):
        raise ValueError("registered training order does not cover requested updates")
    identity: dict[str, Any] = {
        "recipe": "catq-inspired-no-rotation-g128-v1+registered-order-factor-joint-v3",
        "source_identity": source_id,
        "canonical_manifest_sha256": sha256_file(manifest),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "initial_trainables_sha256": sha256_file(initial),
        "target_count": len(names),
        "seed": seed,
        "hard": True,
        "sharpness": 2.0,
        "stable_lowrank_outer": True,
        "checkpointing": "non-reentrant",
        "trainables": "mu_factor,log_scale_factor,log_threshold_factor; A/B frozen",
        "loss_mode": loss_mode,
        "temperature": 2.0,
        "ce_coefficient": 0.1,
        "learning_rate": 1e-4,
        "max_updates": updates,
        "checkpoint_every": 128,
        "checkpoint_slots": 2,
        "row_order": row_order,
        "followup_spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
        "max_nonpad_tokens": 2**20,
        "max_gpu_seconds": 0.8 * 24 * 3600,
        "gpu_memory_fraction_cap": 0.8,
        "trace_hashes": trace_hashes,
        "runner_sha256": sha256_file(Path(__file__)),
        "full_kl_sha256": sha256_file(Path(__file__).with_name("full_kl.py")),
        "quantizer_sha256": sha256_file(Path(__file__).with_name("catq_no_rotation.py")),
        "finite_guard_sha256": sha256_file(Path(__file__).with_name("catq_checked.py")),
    }
    if resume:
        if json.loads((root / "identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("resume identity mismatch")
    else:
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=False)
        atomic_json(root / "identity.json", identity)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": seed},
    )
    started = time.monotonic()
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_catq_targets(model, names, rank=8, seed=seed, stable_lowrank_outer=True)
    saved = load_file(str(initial), device="cpu")
    all_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(saved) != all_names:
        raise ValueError("initial parameter set mismatch")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved:
                parameter.copy_(saved[name].to(parameter.device))
    del saved
    for module in modules.values():
        module.hard = True
        module.sharpness = 2.0
        assert module.adapter_a is not None and module.adapter_b is not None
        module.adapter_a.requires_grad_(False)
        module.adapter_b.requires_grad_(False)
    params = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    registry = trainable_registry(modules)
    for entry in registry:
        entry.update(requires_grad=True, optimizer_group=0, adam_state_bytes=2 * int(str(entry["bytes"])))
    if {entry["name"] for entry in registry} != {name for name, _ in params}:
        raise ValueError("trainable registry mismatch")
    if not resume:
        atomic_json(root / "trainable_registry.json", {"parameters": registry})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW((parameter for _, parameter in params), lr=1e-4, weight_decay=0)
    progress: dict[str, Any] = {"status": "IN_PROGRESS", "updates": [], "processed_nonpad_tokens": 0}
    cursor, prior_seconds = 0, 0.0
    if resume:
        pointer = json.loads((root / "checkpoint_latest.json").read_text(encoding="utf-8"))
        checkpoint = root / pointer["file"]
        if checkpoint.resolve().parent != root or sha256_file(checkpoint) != pointer["sha256"]:
            raise ValueError("checkpoint path/hash mismatch")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity or not 0 < state["cursor"] <= stop_after:
            raise ValueError("checkpoint identity/cursor mismatch")
        if set(state["parameters"]) != {name for name, _ in params}:
            raise ValueError("checkpoint trainables mismatch")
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
        prior_progress = (root / "progress.json").read_bytes()
        if len(json.loads(prior_progress)["updates"]) > cursor:
            (root / f"interrupted_progress_after_{cursor:06d}.json").write_bytes(prior_progress)
        del state

    def checkpoint_at(step: int) -> None:
        pointer_path = root / "checkpoint_latest.json"
        current_file = json.loads(pointer_path.read_text(encoding="utf-8"))["file"] if pointer_path.exists() else None
        filename = "checkpoint_b.pt" if current_file == "checkpoint_a.pt" else "checkpoint_a.pt"
        destination = root / filename
        state = {
            "identity": identity,
            "cursor": step,
            "parameters": {name: p.detach().cpu().clone() for name, p in params},
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(),
            "progress": progress,
            "elapsed_seconds": prior_seconds + time.monotonic() - started,
        }
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(destination)
        atomic_json(
            root / "checkpoint_latest.json", {"file": filename, "sha256": sha256_file(destination), "cursor": step}
        )

    for index in range(cursor, stop_after):
        from datetime import datetime

        if datetime.now(UTC) >= datetime.fromisoformat(spec["limits"]["hard_deadline_utc"]):
            raise TimeoutError("cumulative campaign deadline")
        entry = rows[row_order[index]]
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
        if prior_seconds + time.monotonic() - started > identity["max_gpu_seconds"]:
            raise TimeoutError("GPU phase budget stop")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        step_started = time.monotonic()
        teacher_seconds = 0.0
        teacher_started = time.monotonic()
        teacher_logits_cpu = None
        if loss_mode == "full":
            model.eval()
            for module in modules.values():
                module.quant_enabled = False
            with torch.no_grad():
                teacher_logits_cpu = (
                    model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float().cpu()
                )
            for module in modules.values():
                module.quant_enabled = True
            model.train()
            torch.cuda.synchronize()
            teacher_seconds = time.monotonic() - teacher_started
        student_started = time.monotonic()
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
        if teacher_logits_cpu is not None:
            kl = full_kl_chunked(logits, teacher_logits_cpu, mask)
        else:
            kl = coarse_kl(
                logits,
                tensors["teacher_top_ids"].long().unsqueeze(0).to("cuda:0"),
                tensors["teacher_top_probs"].unsqueeze(0).to("cuda:0"),
                tensors["teacher_tail_prob"].unsqueeze(0).to("cuda:0"),
                temperature=2,
                mask=mask,
            )
        ce_items = functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
        )
        ce = (ce_items * mask[:, :-1].reshape(-1)).sum() / mask.sum()
        loss = kl + 0.1 * ce
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        row: dict[str, Any] = {"update": index + 1, "row_id": entry["row_id"], "shard_sha256": entry["sha256"]}
        if trace_hashes:
            row["logits_sha256"] = digest(logits)
        torch.cuda.synchronize()
        student_forward_seconds = time.monotonic() - student_started
        backward_started = time.monotonic()
        loss.backward()
        torch.cuda.synchronize()
        backward_seconds = time.monotonic() - backward_started
        if any(p.grad is None or not torch.isfinite(p.grad).all() for _, p in params):
            raise ValueError("missing or nonfinite gradient")
        if index < 8:
            row["shared_producer_gradient_l2"] = {
                name: float(p.grad.detach().float().norm())
                for name, p in params
                if any(
                    f"layers.{layer}.self_attn.{projection}." in name
                    for layer in (13, 14)
                    for projection in ("k_proj", "v_proj")
                )
            }
        if trace_hashes:
            row["gradient_sha256"] = {name: digest(p.grad) for name, p in params}
        optimizer.step()
        if trace_hashes:
            row["post_step_sha256"] = {name: digest(p) for name, p in params}
        row.update(
            nonpad_tokens=tokens,
            teacher_forward_seconds=teacher_seconds,
            student_forward_loss_seconds=student_forward_seconds,
            backward_including_checkpoint_recompute_seconds=backward_seconds,
            kl=float(kl.item()),
            ce=float(ce.item()),
            loss=float(loss.item()),
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            process_rss_bytes=psutil.Process().memory_info().rss,
            update_seconds=time.monotonic() - step_started,
        )
        progress["updates"].append(row)
        progress["processed_nonpad_tokens"] += tokens
        atomic_json(root / "progress.json", progress)
        print(
            json.dumps({k: v for k, v in row.items() if k not in {"gradient_sha256", "post_step_sha256"}}), flush=True
        )
        del logits, ce_items, loss, kl, ce, teacher_logits_cpu
        if (index + 1) % 128 == 0 or index + 1 == stop_after:
            checkpoint_at(index + 1)
            if (root / "STOP_AT_CHECKPOINT").exists():
                stop_after = index + 1
                break
    progress.update(
        status="TRAINING_COMPLETE_EXPORT_PENDING" if stop_after == updates else "PAUSED_AT_CHECKPOINT",
        hard_only_nonpad_tokens=progress["processed_nonpad_tokens"],
        elapsed_seconds=prior_seconds + time.monotonic() - started,
    )
    if stop_after == updates:
        final_parameters = {
            name: parameter.detach().cpu().contiguous()
            for name, parameter in model.named_parameters()
            if name in all_names
        }
        temporary = root / "trainables.tmp"
        save_file(final_parameters, str(temporary))
        temporary.replace(root / "trainables.safetensors")
        progress["trainables_sha256"] = sha256_file(root / "trainables.safetensors")
    atomic_json(root / "progress.json", progress)
    return {key: value for key, value in progress.items() if key != "updates"}
