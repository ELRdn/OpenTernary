"""Bounded 4/2 overlapping-window no-rotation B recipe through all 205 targets."""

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
from openternary.research.catq_no_rotation import RECIPE_VERSION, CatQTernaryLinear
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--window-teacher", type=Path, required=True)
    parser.add_argument("--canary-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-windows", type=int, default=18)
    args = parser.parse_args()
    if not 2 <= args.max_windows <= 18:
        raise ValueError("max-windows must be 2..18")
    source, manifest, cache, teacher_root, canary, root = (
        args.source.resolve(),
        args.manifest.resolve(),
        args.teacher_cache.resolve(),
        args.window_teacher.resolve(),
        args.canary_run.resolve(),
        args.run_dir.resolve(),
    )
    names = canonical_target_names(manifest, source)
    teacher = json.loads((teacher_root / "manifest.json").read_text(encoding="utf-8"))
    expected_schedule = [[start, min(start + 3, 34)] for start in range(0, 35, 2)]
    if (
        teacher.get("status") != "COMPLETE"
        or teacher.get("source_identity") != snapshot_identity(source)
        or teacher.get("teacher_cache_manifest_sha256") != sha256_file(cache / "manifest.json")
        or teacher.get("window_schedule") != expected_schedule
        or len(teacher.get("rows", [])) != 12
    ):
        raise ValueError("window teacher contract mismatch")
    canary_report = json.loads((canary / "report.json").read_text(encoding="utf-8"))
    if (
        canary_report.get("arm") != "B_catq_rank8"
        or canary_report.get("status") != "CANARY_COMPLETE_NOT_ALL205_ACCEPTED"
    ):
        raise ValueError("expected completed B canary")
    first = tuple(
        name for name in names if name.startswith(tuple(f"model.language_model.layers.{i}." for i in range(4)))
    )
    if len(first) != 28:
        raise ValueError("first window target count mismatch")
    original_teacher = canary_report["canary_teacher_manifest_sha256"]
    # The all-window teacher must reproduce every layer-3 value used for the first window.
    canary_teacher = canary.parent / "canary_teacher_layer3"
    if sha256_file(canary_teacher / "manifest.json") != original_teacher:
        raise ValueError("first-window teacher identity changed")
    for index in range(12):
        left = load_file(str(canary_teacher / f"row-{index:02d}.safetensors"), device="cpu")["output"]
        right = load_file(str(teacher_root / f"row-{index:02d}.safetensors"), device="cpu")["layer_3"]
        if not torch.equal(left, right):
            raise ValueError("first-window teacher output mismatch")
    identity = {
        "recipe": RECIPE_VERSION + "+outer-lowrank-window4-slide2-v1",
        "source_identity": snapshot_identity(source),
        "manifest_sha256": sha256_file(manifest),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "window_teacher_manifest_sha256": sha256_file(teacher_root / "manifest.json"),
        "canary_B_report_sha256": sha256_file(canary / "report.json"),
        "canary_B_trainables_sha256": sha256_file(canary / "trainables.safetensors"),
        "canonical_target_count": len(names),
        "seed": 42,
        "window_schedule": expected_schedule,
        "updates_per_window": 8,
        "soft_updates_per_window": 6,
        "hard_updates_per_window": 2,
        "learning_rate": 1e-4,
        "loss": "normalized_smooth_l1_layer_output",
        "teacher_target": "original BF16 layer output on original input",
        "student_input": "full model with current quantized upstream; no teacher-state injection",
        "max_nonpad_tokens": 2**20,
        "phase_gpu_hours_max": 24,
    }
    if args.resume:
        if json.loads((root / "identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("window run identity mismatch")
        progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
        start_index = progress["completed_window_count"]
        if not 1 <= start_index <= len(expected_schedule):
            raise ValueError("invalid completed window cursor")
        if progress.get("checkpoint_sha256") != sha256_file(root / "checkpoint_latest.safetensors"):
            raise ValueError("window checkpoint hash mismatch")
    else:
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=False)
        atomic_json(root / "identity.json", identity)
        progress = {
            "status": "IN_PROGRESS",
            "completed_window_count": 1,
            "processed_nonpad_tokens": canary_report["processed_nonpad_tokens"],
            "hard_only_nonpad_tokens": canary_report["hard_only_nonpad_tokens"],
            "completed_target_count": 28,
            "first_window_source": "canary_B",
        }
        atomic_json(root / "progress.json", progress)
        start_index = 1
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    for param in model.parameters():
        param.requires_grad_(False)
    modules: dict[str, CatQTernaryLinear] = {}

    def wrap(name: str) -> None:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        source_linear = getattr(parent, child)
        if not isinstance(source_linear, torch.nn.Linear):
            raise TypeError(f"expected Linear: {name}")
        replacement = CatQTernaryLinear(source_linear, name=name, rank=8, seed=42, stable_lowrank_outer=True)
        replacement.hard = True
        replacement.sharpness = 2
        setattr(parent, child, replacement)
        modules[name] = replacement

    loaded_to = expected_schedule[start_index - 1][1]
    for name in names:
        layer = int(name.split(".layers.")[1].split(".")[0])
        if layer <= loaded_to:
            wrap(name)
    parameters = load_file(
        str(root / "checkpoint_latest.safetensors") if args.resume else str(canary / "trainables.safetensors"),
        device="cpu",
    )
    expected_params = {name for name, param in model.named_parameters() if param.requires_grad}
    if set(parameters) != expected_params:
        raise ValueError("window checkpoint parameter set mismatch")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in parameters:
                param.copy_(parameters[name].to(param.device))
    for param in model.parameters():
        param.requires_grad_(False)
    model.train()
    rows = teacher["rows"]

    def batch(index: int, end: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        row = rows[index]
        shard = cache / row["source_shard"]
        if sha256_file(shard) != row["source_shard_sha256"]:
            raise ValueError("teacher cache shard changed")
        target_path = teacher_root / row["file"]
        if sha256_file(target_path) != row["sha256"]:
            raise ValueError("window teacher shard changed")
        tensors = load_file(str(shard), device="cpu")
        target = load_file(str(target_path), device="cpu")[f"layer_{end}"].to("cuda:0").float()
        return tensors, target

    def run_row(
        index: int, end: int, captured: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        tensors, target = batch(index, end)
        captured.clear()
        logits = model(
            input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
            attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
            use_cache=False,
        ).logits.float()
        if set(captured) != {"output"} or captured["output"].shape != target.shape:
            raise ValueError("window output missing or shape mismatch")
        return logits, captured["output"].float(), tensors

    started = time.monotonic()
    for window_index in range(start_index, args.max_windows):
        begin, end = expected_schedule[window_index]
        current_names = tuple(
            name
            for name in names
            if any(name.startswith(f"model.language_model.layers.{layer}.") for layer in range(begin, end + 1))
        )
        for name in current_names:
            if name not in modules:
                wrap(name)
        for param in model.parameters():
            param.requires_grad_(False)
        for name in current_names:
            for param in modules[name].parameters():
                param.requires_grad_(True)
        params = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
        captured: dict[str, torch.Tensor] = {}

        def capture(
            _module: torch.nn.Module,
            _input: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            *,
            state: dict[str, torch.Tensor] = captured,
        ) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError("window end must return tensor")
            state["output"] = output

        hook = model.get_submodule(f"model.language_model.layers.{end}").register_forward_hook(capture)
        updates = []
        try:
            for update in range(8):
                for name, module in modules.items():
                    if name in current_names:
                        module.hard = update >= 6
                        module.sharpness = 1 + 29 * update / 5 if update < 6 else 2
                    else:
                        module.hard = True
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                begun = time.monotonic()
                _, student, tensors = run_row(update, end, captured)
                _, target = batch(update, end)
                loss = functional.smooth_l1_loss(student, target) / target.square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite window loss")
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                    raise ValueError("missing or nonfinite window gradient")
                optimizer.step()
                row = {
                    "window": window_index,
                    "update": update + 1,
                    "row_id": rows[update]["row_id"],
                    "hard": update >= 6,
                    "nonpad_tokens": int(tensors["attention_mask"].sum().item()),
                    "normalized_huber": float(loss.item()),
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    "update_seconds": time.monotonic() - begun,
                }
                updates.append(row)
                print(json.dumps(row), flush=True)
                if progress["processed_nonpad_tokens"] + sum(item["nonpad_tokens"] for item in updates) > 2**20:
                    raise ValueError("pilot token budget exceeded")
                if time.monotonic() - started > 0.8 * 24 * 3600:
                    raise TimeoutError("phase GPU-time stop")
            for module in modules.values():
                module.hard = True
            model.eval()
            held = []
            with torch.no_grad():
                for index in range(8, 12):
                    _, student, _ = run_row(index, end, captured)
                    _, target = batch(index, end)
                    held.append(float(((student - target).square().mean() / target.square().mean()).item()))
                logits, _, tensors = run_row(8, end, captured)
                mask = tensors["loss_mask"].float().unsqueeze(0).to("cuda:0")
                ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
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
            model.train()
        finally:
            hook.remove()
        for param in model.parameters():
            param.requires_grad_(False)
        checkpoint_values = {
            name: param.detach().cpu().contiguous()
            for name, param in model.named_parameters()
            if any(name.startswith(module + ".") for module in modules) and name.rsplit(".", 1)[-1] != "bias"
        }
        checkpoint = root / "checkpoint_latest.safetensors"
        temporary = root / "checkpoint_latest.tmp"
        save_file(checkpoint_values, str(temporary))
        temporary.replace(checkpoint)
        window_report = {
            "status": "WINDOW_COMPLETE",
            "window_index": window_index,
            "start_layer": begin,
            "end_layer": end,
            "target_count_so_far": len(modules),
            "updates": updates,
            "held_output_relative_mse": sum(held) / len(held),
            "hard_full_model_probe": {"coarse_kl": float(kl.item()), "next_token_ce": float(ce.item())},
            "checkpoint_sha256": sha256_file(checkpoint),
        }
        atomic_json(root / f"window_{begin:02d}_{end:02d}.json", window_report)
        progress["completed_window_count"] = window_index + 1
        progress["completed_target_count"] = len(modules)
        progress["processed_nonpad_tokens"] += sum(row["nonpad_tokens"] for row in updates)
        progress["hard_only_nonpad_tokens"] += sum(row["nonpad_tokens"] for row in updates if row["hard"])
        progress["checkpoint_sha256"] = sha256_file(checkpoint)
        atomic_json(root / "progress.json", progress)
        print(
            json.dumps(
                {
                    "window_complete": window_index,
                    "targets": len(modules),
                    "held_relative_mse": window_report["held_output_relative_mse"],
                    "hard_probe": window_report["hard_full_model_probe"],
                }
            ),
            flush=True,
        )
    if progress["completed_window_count"] < len(expected_schedule):
        progress["status"] = "PAUSED_WINDOW_BOUNDARY"
        atomic_json(root / "progress.json", progress)
        return
    if set(modules) != set(names):
        raise ValueError("incomplete 205-target window coverage")
    for module in modules.values():
        module.hard = True
    bundle = root / "global_hard_bundle_B_smoke"
    manifest_path = export_bundle(bundle, modules, source=source, rotation_manifest=manifest)
    verify_bundle(bundle, source=source, rotation_manifest=manifest)
    progress["status"] = "ALL205_HARD_BUNDLE_EXPORTED_NOT_QUALITY_ACCEPTED"
    progress["bundle_manifest_sha256"] = sha256_file(manifest_path)
    progress["elapsed_seconds_this_process"] = time.monotonic() - started
    atomic_json(root / "progress.json", progress)
    print(
        json.dumps(
            {
                "status": progress["status"],
                "targets": len(modules),
                "bundle_manifest_sha256": progress["bundle_manifest_sha256"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
