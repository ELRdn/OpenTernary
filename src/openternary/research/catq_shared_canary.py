"""Registered shared-K/V canary using the genuine Gemma forward and cached teacher outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import psutil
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


def run_canary(*, spec: dict[str, Any], arm: str, output: Path) -> None:
    settings = spec["experiments"]["shared_kv_canary"]
    if arm not in settings["arms"]:
        raise ValueError("unregistered canary arm")
    layers = settings["layers"]
    args = SimpleNamespace(
        source=Path(spec["source"]),
        manifest=Path(spec["canonical_manifest"]),
        teacher_cache=Path(spec["teacher_cache"]),
        canary_teacher=Path(spec["teacher_windows"]),
        arm=arm,
        output_dir=output,
    )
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
        name for name in names if any(name.startswith(f"model.language_model.layers.{i}.") for i in layers)
    )
    expected_count = sum(7 if index < 15 else 5 for index in layers)
    if len(selected) != expected_count:
        raise ValueError("shared-K/V window target count mismatch")
    teacher_manifest = json.loads((teacher_root / "manifest.json").read_text(encoding="utf-8"))
    if (
        teacher_manifest.get("status") != "COMPLETE"
        or teacher_manifest.get("source_identity") != snapshot_identity(source)
        or teacher_manifest.get("teacher_cache_manifest_sha256") != sha256_file(cache / "manifest.json")
        or layers[-1] not in teacher_manifest.get("captured_layer_ends", [])
        or len(teacher_manifest.get("rows", [])) != 12
    ):
        raise ValueError("canary teacher contract mismatch")
    rows = teacher_manifest["rows"]
    for row in rows:
        if sha256_file(teacher_root / row["file"]) != row["sha256"]:
            raise ValueError("canary teacher shard mismatch")
        if sha256_file(cache / row["source_shard"]) != row["source_shard_sha256"]:
            raise ValueError("source teacher shard mismatch")
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    config = model.get_submodule("model.language_model").config
    boundary = config.num_hidden_layers - config.num_kv_shared_layers
    producers = {
        kind: max(i for i in range(boundary) if config.layer_types[i] == kind) for kind in set(config.layer_types)
    }
    if boundary != 15 or producers != {"sliding_attention": 13, "full_attention": 14}:
        raise ValueError("registered shared K/V dependencies changed")
    kv_observations: list[dict[str, Any]] = []
    live_kv: dict[str, Any] = {}

    def producer_hook(_module: Any, _inputs: Any, kwargs: Any, _output: Any) -> None:
        live_kv[_module.layer_type] = kwargs["shared_kv_states"][_module.layer_type]

    def consumer_hook(_module: Any, _inputs: Any, kwargs: Any) -> None:
        received = kwargs["shared_kv_states"][_module.layer_type]
        sent = live_kv[_module.layer_type]
        if any(a is not b for a, b in zip(received, sent, strict=True)):
            raise ValueError("consumer did not use this forward's student producer state")
        producer_trainable = producers[_module.layer_type] in layers
        if torch.is_grad_enabled() and producer_trainable and not all(x.requires_grad for x in received):
            raise ValueError("shared K/V lost producer autograd dependencies")
        kv_observations.append(
            {
                "same_student_objects": True,
                "consumer_layer": _module.layer_idx,
                "producer_layer": producers[_module.layer_type],
                "producer_inside_window": producer_trainable,
                "grad_enabled": torch.is_grad_enabled(),
                "key_requires_grad": received[0].requires_grad,
                "value_requires_grad": received[1].requires_grad,
            }
        )

    kv_hooks = [
        model.get_submodule(f"model.language_model.layers.{index}.self_attn").register_forward_hook(
            producer_hook, with_kwargs=True
        )
        for index in producers.values()
    ]
    for index in layers:
        if index >= boundary:
            kv_hooks.append(
                model.get_submodule(f"model.language_model.layers.{index}.self_attn").register_forward_pre_hook(
                    consumer_hook, with_kwargs=True
                )
            )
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
    for entry in registry:
        entry.update(requires_grad=True, optimizer_group=0, adam_state_bytes=2 * int(str(entry["bytes"])))
    params = [param for param in model.parameters() if param.requires_grad]
    if len(params) != len(registry):
        raise ValueError("unexpected trainable parameter set")
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    captured: dict[str, torch.Tensor] = {}
    stop_at_window = False

    class WindowComplete(Exception):
        """Exit the genuine model forward after the required local output is captured."""

    def capture(_module: torch.nn.Module, _input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("layer 15 must return tensor")
        captured["output"] = output
        if stop_at_window:
            raise WindowComplete

    hook = model.get_submodule(f"model.language_model.layers.{layers[-1]}").register_forward_hook(capture)
    tail_layers = [model.get_submodule(f"model.language_model.layers.{index}") for index in range(layers[-1] + 1, 35)]

    def tail_to(device: str) -> None:
        for layer in tail_layers:
            layer.to(device)
        torch.cuda.empty_cache()

    def batch(index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        row = rows[index]
        tensors = load_file(str(cache / row["source_shard"]), device="cpu")
        target = load_file(str(teacher_root / row["file"]), device="cpu")[f"layer_{layers[-1]}"].to("cuda:0").float()
        return tensors, target

    def forward(index: int, *, local_only: bool = False) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        nonlocal stop_at_window
        tensors, target = batch(index)
        captured.clear()
        live_kv.clear()
        stop_at_window = local_only
        try:
            output = model(
                input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
                attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
                use_cache=False,
            ).logits.float()
        except WindowComplete:
            output = torch.empty(0)
        finally:
            stop_at_window = False
        if set(captured) != {"output"} or captured["output"].shape != target.shape:
            raise ValueError("student layer-15 output missing or shape changed")
        return output, captured["output"].float(), tensors

    def held_mse(indices: range = range(8, 12)) -> float:
        for module in modules.values():
            module.hard = True
        model.eval()
        values = []
        with torch.no_grad():
            for index in indices:
                _, student, _ = forward(index, local_only=True)
                _, target = batch(index)
                values.append(float(((student - target).square().mean() / target.square().mean()).item()))
        model.train()
        return sum(values) / len(values)

    def hard_probe() -> dict[str, float]:
        tail_to("cuda:0")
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
        tail_to("cpu")
        model.train()
        return {"coarse_kl": float(kl.item()), "next_token_ce": float(ce.item())}

    root.mkdir(parents=False)
    initial_codes = {name: module.hard_snapshot()[0] for name, module in modules.items()}
    for module in modules.values():
        module.hard = True
    model.eval()
    with torch.no_grad():
        _, full_prefix, _ = forward(8)
        expected_prefix = full_prefix.cpu()
        del full_prefix
        tail_to("cpu")
        _, local_prefix, _ = forward(8, local_only=True)
        if not torch.equal(local_prefix.cpu(), expected_prefix):
            raise ValueError("local prefix differs from full-model forward")
        del local_prefix, expected_prefix
    initial_held = held_mse()
    initial_train = held_mse(range(8))
    initial_probe = hard_probe()
    metrics = []
    started = time.monotonic()
    try:
        for index in range(settings["updates"]):
            if args.arm != "A_absmean_rank8":
                for module in modules.values():
                    module.hard = index >= 6
                    module.sharpness = 1 + 29 * index / 5 if index < 6 else 2
            tensors, target = batch(index)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            begun = time.monotonic()
            _, student, _ = forward(index, local_only=True)
            loss = functional.smooth_l1_loss(student, target) / target.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite canary loss")
            loss.backward()
            if any(param.grad is None or not torch.isfinite(param.grad).all() for param in params):
                raise ValueError("missing or nonfinite canary gradient")
            norm_groups: dict[str, dict[str, float]] = {}
            before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
            for name, p in model.named_parameters():
                if p.requires_grad:
                    group = norm_groups.setdefault(name.rsplit(".", 1)[1], {"grad_squared": 0.0, "update_squared": 0.0})
                    group["grad_squared"] += float(p.grad.float().square().sum())
            optimizer.step()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    norm_groups[name.rsplit(".", 1)[1]]["update_squared"] += float(
                        (p.detach() - before[name]).square().sum()
                    )
            del before
            metric = {
                "update": index + 1,
                "row_id": rows[index]["row_id"],
                "nonpad_tokens": int(tensors["attention_mask"].sum().item()),
                "hard": args.arm == "A_absmean_rank8" or index >= 6,
                "sharpness": None if args.arm == "A_absmean_rank8" else modules[selected[0]].sharpness,
                "window_huber_normalized": float(loss.item()),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "process_rss_bytes": psutil.Process().memory_info().rss,
                "variable_norms": {
                    part: {"gradient_l2": item["grad_squared"] ** 0.5, "update_l2": item["update_squared"] ** 0.5}
                    for part, item in norm_groups.items()
                },
                "update_seconds": time.monotonic() - begun,
            }
            metrics.append(metric)
            print(json.dumps(metric), flush=True)
            if time.monotonic() - started > 0.8 * 24 * 3600:
                raise TimeoutError("canary phase resource stop")
        final_held = held_mse()
        final_train = held_mse(range(8))
        final_probe = hard_probe()
        hard_payload: dict[str, torch.Tensor] = {}
        changed = 0
        total = 0
        zeros = 0
        margin_summary = {}
        for name, module in modules.items():
            codes, scales = module.hard_snapshot()
            with torch.no_grad():
                # Register a fixed sample of groups; do not claim full-tensor quantiles.
                if isinstance(module, AbsMeanNoRotationLinear):
                    normal = module._weight_cpu.to(module.mu_factor.device) / cast(
                        torch.Tensor, module.initial_absmean
                    ).repeat_interleave(128, -1)
                    for rank_index in range(module.rank):
                        normal = normal + module.adapter_b[:, rank_index, None] * module.adapter_a[rank_index, None, :]
                    margin = (normal.reshape(-1, 128)[:1024].abs() - 0.5).abs()
                else:
                    values = module._values().reshape(module.out_features, -1, 128)
                    mu0 = values.mean(-1)
                    alpha0 = (values - mu0.unsqueeze(-1)).abs().mean(-1) + 1e-6
                    mu = mu0 + module.mu_factor.tanh() * alpha0
                    normal = (values - mu.unsqueeze(-1)) / (module.log_scale_factor.exp() * alpha0).unsqueeze(-1)
                    margin = (
                        (normal.abs() - (0.5 * module.log_threshold_factor.exp()).unsqueeze(-1))
                        .abs()
                        .reshape(-1, 128)[:1024]
                    )
                margin_summary[name] = {
                    "groups_sampled": margin.shape[0],
                    "min": float(margin.min()),
                    "mean": float(margin.mean()),
                    "within_0_01_fraction": float((margin < 0.01).float().mean()),
                }
            hard_payload[name + ".codes"] = codes
            hard_payload[name + ".scales"] = scales
            changed += int((codes != initial_codes[name]).sum().item())
            total += codes.numel()
            zeros += int((codes == 0).sum().item())
        hard_path = root / f"canary_hard_{len(selected)}.safetensors"
        if settings.get("save_subset_payload", True):
            save_file(hard_payload, str(hard_path))
        trainables = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}
        save_file(trainables, str(root / "trainables.safetensors"))
        report = {
            "status": "CANARY_COMPLETE_NOT_ALL205_ACCEPTED",
            "arm": args.arm,
            "window_layers": layers,
            "local_forward_scope": f"genuine Gemma prefix through layer{layers[-1]}; full model for hard probes",
            "tail_offload": f"frozen layers{layers[-1] + 1}-34 on CPU for local loss; GPU for full probes",
            "prefix_vs_full_exact_equal": True,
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
            "initial_train_output_relative_mse": initial_train,
            "final_train_output_relative_mse": final_train,
            "train_held_gap": final_held - final_train,
            "threshold_margin_first_1024_groups_per_target": margin_summary,
            "shared_kv_producers": producers,
            "shared_kv_observations": kv_observations,
            "initial_hard_full_model_probe": initial_probe,
            "final_hard_full_model_probe": final_probe,
            "hard_code_changed_fraction": changed / total,
            "hard_zero_fraction": zeros / total,
            "hard_subset_sha256": sha256_file(hard_path) if hard_path.exists() else None,
            "hard_subset_retention": "saved"
            if hard_path.exists()
            else "diagnostic subset not retained; no deployment candidate claim",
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
        for item in kv_hooks:
            item.remove()
