"""Bounded A/B/C four-layer reconstruction canary on train-only BF16 outputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_no_rotation import (
    AbsMeanNoRotationLinear,
    CatQTernaryLinear,
    install_catq_targets,
    trainable_registry,
)
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--canary-teacher", type=Path, required=True)
    parser.add_argument("--arm", choices=("A_absmean_rank8", "B_catq_rank8", "C_catq_rank64"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, manifest, cache, teacher_root, root = (
        args.source.resolve(),
        args.manifest.resolve(),
        args.teacher_cache.resolve(),
        args.canary_teacher.resolve(),
        args.output_dir.resolve(),
    )
    if root.exists():
        raise FileExistsError(root)
    names = canonical_target_names(manifest, source)
    selected = tuple(
        name for name in names if any(name.startswith(f"model.language_model.layers.{i}.") for i in range(4))
    )
    if len(selected) != 28:
        raise ValueError("first four layers must have 28 canonical targets")
    teacher_manifest = json.loads((teacher_root / "manifest.json").read_text(encoding="utf-8"))
    if (
        teacher_manifest.get("status") != "COMPLETE"
        or teacher_manifest.get("source_identity") != snapshot_identity(source)
        or teacher_manifest.get("teacher_cache_manifest_sha256") != sha256_file(cache / "manifest.json")
        or teacher_manifest.get("window_layers") != [0, 1, 2, 3]
        or len(teacher_manifest.get("rows", [])) != 12
    ):
        raise ValueError("canary teacher contract mismatch")
    rows = teacher_manifest["rows"]
    for row in rows:
        if sha256_file(teacher_root / row["file"]) != row["sha256"]:
            raise ValueError("canary teacher shard mismatch")
        if sha256_file(cache / row["source_shard"]) != row["source_shard_sha256"]:
            raise ValueError("source teacher shard mismatch")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    if args.arm == "A_absmean_rank8":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules: dict[str, CatQTernaryLinear] = {}
        for name in selected:
            parent_name, child = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            source_linear = getattr(parent, child)
            if not isinstance(source_linear, torch.nn.Linear):
                raise TypeError(f"not a Linear: {name}")
            replacement = AbsMeanNoRotationLinear(source_linear, name=name, seed=42)
            setattr(parent, child, replacement)
            modules[name] = replacement
    else:
        rank = 8 if args.arm == "B_catq_rank8" else 64
        modules = install_catq_targets(model, selected, rank=rank, seed=42, stable_lowrank_outer=True)
    model.train()
    registry = trainable_registry(modules)
    params = [param for param in model.parameters() if param.requires_grad]
    if len(params) != len(registry):
        raise ValueError("unexpected trainable parameter set")
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    captured: dict[str, torch.Tensor] = {}

    def capture(_module: torch.nn.Module, _input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("layer 3 must return tensor")
        captured["output"] = output

    hook = model.get_submodule("model.language_model.layers.3").register_forward_hook(capture)

    def batch(index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        row = rows[index]
        tensors = load_file(str(cache / row["source_shard"]), device="cpu")
        target = load_file(str(teacher_root / row["file"]), device="cpu")["output"].to("cuda:0").float()
        return tensors, target

    def forward(index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        tensors, target = batch(index)
        captured.clear()
        output = model(
            input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
            attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
            use_cache=False,
        ).logits.float()
        if set(captured) != {"output"} or captured["output"].shape != target.shape:
            raise ValueError("student layer-3 output missing or shape changed")
        return output, captured["output"].float(), tensors

    def held_mse() -> float:
        for module in modules.values():
            module.hard = True
        model.eval()
        values = []
        with torch.no_grad():
            for index in range(8, 12):
                _, student, _ = forward(index)
                _, target = batch(index)
                values.append(float(((student - target).square().mean() / target.square().mean()).item()))
        model.train()
        return sum(values) / len(values)

    def hard_probe() -> dict[str, float]:
        for module in modules.values():
            module.hard = True
        model.eval()
        with torch.no_grad():
            logits, _, tensors = forward(8)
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
        return {"coarse_kl": float(kl.item()), "next_token_ce": float(ce.item())}

    root.mkdir(parents=False)
    initial_codes = {name: module.hard_snapshot()[0] for name, module in modules.items()}
    initial_held = held_mse()
    initial_probe = hard_probe()
    metrics = []
    started = time.monotonic()
    try:
        for index in range(8):
            if args.arm != "A_absmean_rank8":
                for module in modules.values():
                    module.hard = index >= 6
                    module.sharpness = 1 + 29 * index / 5 if index < 6 else 2
            tensors, target = batch(index)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            begun = time.monotonic()
            _, student, _ = forward(index)
            loss = functional.smooth_l1_loss(student, target) / target.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite canary loss")
            loss.backward()
            if any(param.grad is None or not torch.isfinite(param.grad).all() for param in params):
                raise ValueError("missing or nonfinite canary gradient")
            optimizer.step()
            metric = {
                "update": index + 1,
                "row_id": rows[index]["row_id"],
                "nonpad_tokens": int(tensors["attention_mask"].sum().item()),
                "hard": args.arm == "A_absmean_rank8" or index >= 6,
                "sharpness": None if args.arm == "A_absmean_rank8" else modules[selected[0]].sharpness,
                "window_huber_normalized": float(loss.item()),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "update_seconds": time.monotonic() - begun,
            }
            metrics.append(metric)
            print(json.dumps(metric), flush=True)
            if time.monotonic() - started > 0.8 * 24 * 3600:
                raise TimeoutError("canary phase resource stop")
        final_held = held_mse()
        final_probe = hard_probe()
        hard_payload: dict[str, torch.Tensor] = {}
        changed = 0
        total = 0
        zeros = 0
        for name, module in modules.items():
            codes, scales = module.hard_snapshot()
            hard_payload[name + ".codes"] = codes
            hard_payload[name + ".scales"] = scales
            changed += int((codes != initial_codes[name]).sum().item())
            total += codes.numel()
            zeros += int((codes == 0).sum().item())
        save_file(hard_payload, str(root / "canary_hard_28.safetensors"))
        trainables = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}
        save_file(trainables, str(root / "trainables.safetensors"))
        report = {
            "status": "CANARY_COMPLETE_NOT_ALL205_ACCEPTED",
            "arm": args.arm,
            "window_layers": [0, 1, 2, 3],
            "target_count": len(selected),
            "source_identity": snapshot_identity(source),
            "canonical_manifest_sha256": sha256_file(manifest),
            "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
            "canary_teacher_manifest_sha256": sha256_file(teacher_root / "manifest.json"),
            "trainable_registry": registry,
            "updates": metrics,
            "train_unique_rows": 8,
            "held_unique_rows": 4,
            "processed_nonpad_tokens": sum(row["nonpad_tokens"] for row in metrics),
            "hard_only_nonpad_tokens": sum(row["nonpad_tokens"] for row in metrics if row["hard"]),
            "initial_held_output_relative_mse": initial_held,
            "final_held_output_relative_mse": final_held,
            "initial_hard_full_model_probe": initial_probe,
            "final_hard_full_model_probe": final_probe,
            "hard_code_changed_fraction": changed / total,
            "hard_zero_fraction": zeros / total,
            "hard_28_sha256": sha256_file(root / "canary_hard_28.safetensors"),
            "trainables_sha256": sha256_file(root / "trainables.safetensors"),
            "elapsed_seconds": time.monotonic() - started,
        }
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "arm": args.arm,
                    "initial_held": initial_held,
                    "final_held": final_held,
                    "initial_probe": initial_probe,
                    "final_probe": final_probe,
                }
            ),
            flush=True,
        )
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
