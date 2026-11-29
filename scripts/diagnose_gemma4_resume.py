"""Read-only, bounded replay of one global-ternary checkpoint update.

All outputs must be placed in a separate diagnosis directory. This script never
writes to the source training run or opens final_test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from safetensors.torch import save_file
from train_gemma4_global_ternary import cache_entries, load_checkpoint, load_example, optimizer_for

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.lrqat_linear import LRQATTernaryLinear, install_global_ternary
from openternary.research.global_ternary.math import coarse_kl, rotate_last_dim, rotate_last_dim_stable


def tensor_record(value: torch.Tensor) -> dict[str, Any]:
    raw = value.detach().cpu().contiguous()
    return {
        "sha256": hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "stride": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "device": str(value.device),
    }


def tree_digest(value: Any) -> str:
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(str((item.shape, item.dtype, item.stride())).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("source", "manifest", "data", "teacher-cache", "training-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rotation", choices=("original", "stable"), default="original")
    parser.add_argument("--trace-q", action="store_true")
    parser.add_argument("--no-module-checkpoint", action="store_true")
    parser.add_argument("--no-model-checkpoint", action="store_true")
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    source = args.source.resolve()
    identity = json.loads((args.training_run / "identity.json").read_text(encoding="utf-8"))
    entries = cache_entries(args.teacher_cache.resolve(), source, args.data.resolve())
    args.output.mkdir(parents=True)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": identity["seed"]},
    )
    rotations, _ = load_rotation_plan(args.manifest.resolve(), source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_global_ternary(
        model,
        rotations,
        rank=identity["rank"],
        seed=identity["seed"],
        stable_rotation=args.rotation == "stable",
    )
    model.train()
    if not args.no_model_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.no_module_checkpoint:
        import openternary.research.global_ternary.lrqat_linear as lrqat_linear

        lrqat_linear.checkpoint = lambda function, values, **kwargs: function(values)
    optimizer = optimizer_for(modules)
    python_rng = random.Random(0)
    checkpoint = args.training_run / "checkpoint_latest.pt"
    state = load_checkpoint(checkpoint, modules, optimizer, python_rng)
    entry = entries[state["order"][state["cursor"]]]
    sample = load_example(args.teacher_cache.resolve(), entry)
    ids = sample["input_ids"].long().unsqueeze(0)
    attention = sample["attention_mask"].long().unsqueeze(0)
    mask = sample["loss_mask"].float().unsqueeze(0)
    lam = min(1.0, state["processed_nonpad_tokens"] / max(1, identity["planned_token_budget"] // 4))
    for module in modules.values():
        module.lambda_mix = lam
    named_parameters = [
        (name + "." + key, parameter)
        for name, module in modules.items()
        for key, parameter in (
            ("adapter_a", module.adapter_a),
            ("adapter_b", module.adapter_b),
            ("log_scale", module.log_scale),
        )
        if parameter is not None
    ]
    param_names = {id(parameter): name for name, parameter in named_parameters}
    groups = [
        {
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "names": [param_names[id(parameter)] for parameter in group["params"]],
        }
        for group in optimizer.param_groups
    ]
    input_audit = {key: tensor_record(value) for key, value in sample.items()}
    state_audit = {
        "checkpoint_update": state["update"],
        "next_row_id": entry["row_id"],
        "cursor": state["cursor"],
        "epoch": state["epoch"],
        "processed_nonpad_tokens": state["processed_nonpad_tokens"],
        "hard_updates": state["hard_updates"],
        "lambda_mix": lam,
        "parameter_sha256": tree_digest(dict(named_parameters)),
        "optimizer_sha256": tree_digest(optimizer.state_dict()),
        "rng_sha256": {
            "python": tree_digest(python_rng.getstate()),
            "torch_cpu": tensor_record(torch.get_rng_state())["sha256"],
            "torch_gpu": tensor_record(torch.cuda.get_rng_state())["sha256"],
        },
        "input": input_audit,
        "param_groups": groups,
        "train": model.training,
        "attention": model.get_submodule("model.language_model").config._attn_implementation,
        "model_checkpoint": not args.no_model_checkpoint,
        "module_checkpoint": not args.no_module_checkpoint,
        "rotation": args.rotation,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "autocast": torch.is_autocast_enabled("cuda"),
    }
    (args.output / "state.json").write_text(json.dumps(state_audit, indent=2) + "\n", encoding="utf-8")
    q_name = "model.language_model.layers.0.self_attn.q_proj"
    q = modules[q_name]
    trace: dict[str, torch.Tensor] = {}
    if args.trace_q:

        def traced_forward(self: LRQATTernaryLinear, values: torch.Tensor) -> torch.Tensor:
            rotated, hard, scales = self._weights()
            effective = (1 - self.lambda_mix) * rotated + self.lambda_mix * hard
            rotate = rotate_last_dim_stable if self.stable_rotation else rotate_last_dim
            mapped = rotate(values, self.cayley).to(values.dtype)
            weights = effective.to(values.dtype)
            result = functional.linear(mapped, weights, self.bias)
            if not trace:
                trace.update(
                    {
                        "input": values.detach(),
                        "rotated": rotated.detach(),
                        "hard": hard.detach(),
                        "scales": scales.detach(),
                        "mapped": mapped.detach(),
                        "effective": effective.detach(),
                        "weights": weights.detach(),
                        "output": result.detach(),
                    }
                )
            return result

        q._forward_impl = types.MethodType(traced_forward, q)
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
    kl = coarse_kl(
        logits,
        sample["teacher_top_ids"].long().unsqueeze(0),
        sample["teacher_top_probs"].unsqueeze(0),
        sample["teacher_tail_prob"].unsqueeze(0),
        temperature=2,
        mask=mask,
    )
    next_ce = functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
    )
    ce = (next_ce * mask[:, :-1].reshape(-1)).sum() / mask.sum()
    result: dict[str, Any] = {
        "forward": {"logits": tensor_record(logits), "kl": float(kl.detach()), "ce": float(ce.detach())}
    }
    if not args.forward_only:
        (kl + 0.1 * ce).backward()
        params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        result["gradient_records_before_clip"] = {
            name: tensor_record(parameter.grad) for name, parameter in named_parameters if parameter.grad is not None
        }
        save_file(
            {
                name: parameter.grad.detach().cpu().contiguous()
                for name, parameter in named_parameters
                if parameter.grad is not None
            },
            str(args.output / "gradients_before_clip.safetensors"),
        )
        result["gradient_sha256_before_clip"] = tree_digest(
            {name: parameter.grad for name, parameter in named_parameters}
        )
        result["gradient_norm_before_clip"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        result["gradient_sha256_after_clip"] = tree_digest(
            {name: parameter.grad for name, parameter in named_parameters}
        )
        optimizer.step()
        result["post_step_parameter_sha256"] = tree_digest(dict(named_parameters))
        result["post_step_optimizer_sha256"] = tree_digest(optimizer.state_dict())
    if trace:
        result["q_trace"] = {key: tensor_record(value) for key, value in trace.items()}
        save_file(
            {key: value.cpu().contiguous() for key, value in trace.items()}, str(args.output / "q_trace.safetensors")
        )
    result["elapsed_seconds"] = time.monotonic() - started
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "kl": result["forward"]["kl"],
                "ce": result["forward"]["ce"],
                "elapsed": result["elapsed_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
