"""Compare checkpointed next-row logits across fresh processes without updating."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import save_file
from train_gemma4_global_ternary import cache_entries, load_checkpoint, load_example, optimizer_for

import openternary.research.global_ternary.lrqat_linear as lrqat_linear
from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.lrqat_linear import install_global_ternary
from openternary.research.global_ternary.math import coarse_kl, rotate_last_dim, rotate_last_dim_stable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--with-grad", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--logits-output", type=Path)
    parser.add_argument("--bf16-control", action="store_true")
    parser.add_argument("--disable-module-checkpoint", action="store_true")
    parser.add_argument("--disable-model-checkpoint", action="store_true")
    parser.add_argument("--trace-projections", action="store_true")
    parser.add_argument("--trace-first-linear", action="store_true")
    parser.add_argument("--first-input-output", type=Path)
    parser.add_argument("--blas", choices=("default", "cublas", "cublaslt"), default="default")
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--stable-rotation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backward and (not args.with_grad or args.bf16_control):
        parser.error("--backward requires --with-grad and the ternary checkpoint")
    if args.backward and args.trace_first_linear:
        parser.error("--trace-first-linear changes model checkpoint recomputation during backward")
    if args.blas != "default":
        torch.backends.cuda.preferred_blas_library(args.blas)
    if args.disable_module_checkpoint:
        lrqat_linear.checkpoint = lambda function, values, **kwargs: function(values)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.logits_output is not None and args.logits_output.exists():
        raise FileExistsError(args.logits_output)
    if args.first_input_output is not None and args.first_input_output.exists():
        raise FileExistsError(args.first_input_output)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    source = args.source.resolve()
    identity = json.loads((args.training_run / "identity.json").read_text(encoding="utf-8"))
    entries = cache_entries(args.teacher_cache.resolve(), source, args.data.resolve())
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": identity["seed"]},
    )
    rotations, _ = load_rotation_plan(args.manifest.resolve(), source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = (
        {}
        if args.bf16_control
        else install_global_ternary(
            model, rotations, rank=identity["rank"], seed=identity["seed"],
            stable_rotation=args.stable_rotation,
        )
    )
    model.train()
    if not args.disable_model_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.bf16_control:
        payload = torch.load(args.training_run / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        state = payload["state"]
        torch.set_rng_state(payload["torch_rng"])
        torch.cuda.set_rng_state(payload["cuda_rng"])
    else:
        optimizer = optimizer_for(modules)
        state = load_checkpoint(args.training_run / "checkpoint_latest.pt", modules, optimizer, random.Random(0))
    entry = entries[state["order"][state["cursor"]]]
    tensors = load_example(args.teacher_cache.resolve(), entry)
    ids = tensors["input_ids"].long().unsqueeze(0)
    attention = tensors["attention_mask"].long().unsqueeze(0)
    mask = tensors["loss_mask"].float().unsqueeze(0)
    progress = state["processed_nonpad_tokens"] / max(1, identity["planned_token_budget"] // 4)
    lambda_mix = 0.0 if args.bf16_control else min(1.0, progress)
    for module in modules.values():
        module.lambda_mix = lambda_mix
    trials = []
    projection_trace: dict[str, dict[str, object]] = {}
    first_linear_trace: dict[str, object] = {}
    handles = []
    if args.trace_projections:
        def record(name: str) -> Callable[[torch.nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
            def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                if name in projection_trace:
                    return
                input_tensor = inputs[0].detach().float().cpu().contiguous()
                output_tensor = output.detach().float().cpu().contiguous()
                projection_trace[name] = {
                    "input_sha256": hashlib.sha256(input_tensor.numpy().tobytes()).hexdigest(),
                    "output_sha256": hashlib.sha256(output_tensor.numpy().tobytes()).hexdigest(),
                    "input_mean": float(input_tensor.mean()),
                    "output_mean": float(output_tensor.mean()),
                    "output_std": float(output_tensor.std()),
                }
                if args.trace_first_linear and name == "model.language_model.layers.0.self_attn.q_proj":
                    module = modules[name]
                    if args.first_input_output is not None:
                        save_file({"input": inputs[0].detach().cpu().contiguous(), "rotation": module.cayley.detach().cpu().contiguous()}, str(args.first_input_output))
                    with torch.no_grad():
                        rotated, hard, scales = module._weights()
                        rotate = rotate_last_dim_stable if module.stable_rotation else rotate_last_dim
                        mapped = rotate(inputs[0], module.cayley).to(inputs[0].dtype)
                        effective = (1 - module.lambda_mix) * rotated + module.lambda_mix * hard
                        weights = effective.to(inputs[0].dtype)
                        repeated = functional.linear(mapped, weights, module.bias)
                    tensors_to_hash = {
                        "rotated_cpu": module._rotated_cpu, "cayley": module.cayley,
                        "rotated": rotated, "hard": hard, "scales": scales,
                        "mapped": mapped, "effective": effective, "weights": weights,
                        "repeated": repeated, "observed": output,
                        "adapter_product": module.adapter_b @ module.adapter_a,
                    }
                    for key, tensor in tensors_to_hash.items():
                        detached = tensor.detach().float().cpu().contiguous()
                        first_linear_trace[key] = {
                            "sha256": hashlib.sha256(detached.numpy().tobytes()).hexdigest(),
                            "shape": list(tensor.shape), "stride": list(tensor.stride()),
                            "dtype": str(tensor.dtype), "mean": float(detached.mean()),
                            "std": float(detached.std()),
                        }
            return hook
        for name, module in modules.items():
            if not args.trace_first_linear or name == "model.language_model.layers.0.self_attn.q_proj":
                handles.append(module.register_forward_hook(record(name)))
    rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state()
    for _ in range(1 if args.backward else 2):
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(cuda_rng)
        with torch.enable_grad() if args.with_grad else torch.no_grad():
            logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
            kl = coarse_kl(
                logits,
                tensors["teacher_top_ids"].long().unsqueeze(0),
                tensors["teacher_top_probs"].unsqueeze(0),
                tensors["teacher_tail_prob"].unsqueeze(0),
                temperature=2,
                mask=mask,
            )
            next_ce = functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
            )
            ce = (next_ce * mask[:, :-1].reshape(-1)).sum() / mask.sum()
        trials.append(
            {
                "logits_sha256": hashlib.sha256(logits.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                "coarse_kl": float(kl.detach()),
                "next_token_ce": float(ce.detach()),
            }
        )
        if args.backward:
            loss = kl + 0.1 * ce
            loss.backward()
            parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            grad_hash = hashlib.sha256()
            for parameter in parameters:
                if parameter.grad is None:
                    raise ValueError("missing gradient in replay probe")
                grad_hash.update(parameter.grad.detach().cpu().contiguous().numpy().tobytes())
            trials[-1]["clipped_gradient_sha256"] = grad_hash.hexdigest()
            trials[-1]["unclipped_gradient_norm"] = float(grad_norm.detach())
            optimizer.step()
            parameter_hash = hashlib.sha256()
            for parameter in parameters:
                parameter_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
            trials[-1]["post_step_parameter_sha256"] = parameter_hash.hexdigest()
        if args.logits_output is not None and len(trials) == 1:
            save_file({"logits": logits.detach().cpu().contiguous()}, str(args.logits_output))
        del logits, kl, next_ce, ce
    for handle in handles:
        handle.remove()
    report = {
        "checkpoint_update": state["update"],
        "next_row_id": entry["row_id"],
        "lambda_mix": lambda_mix,
        "with_grad": args.with_grad,
        "deterministic": args.deterministic,
        "bf16_control": args.bf16_control,
        "backward": args.backward,
        "stable_rotation": args.stable_rotation,
        "module_checkpoint": not args.disable_module_checkpoint,
        "model_checkpoint": not args.disable_model_checkpoint,
        "blas": str(torch.backends.cuda.preferred_blas_library()),
        "projection_trace": projection_trace,
        "first_linear_trace": first_linear_trace,
        "trials": trials,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
