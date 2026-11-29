"""Fit one QAT projection against a replay-verified Q4 layer teacher."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_layer_replay import replay_cached_layer
from openternary.research.q4_ternary_fit import LayerFitLinear
from openternary.research.ternary_convergence import convergence_report, nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def normalized_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (predicted.float() - target.float()).square().mean() / target.float().square().mean().clamp_min(1e-8)


def hard_held_loss(
    layer: torch.nn.Module, wrapper: LayerFitLinear, held: dict[str, torch.Tensor], device: torch.device
) -> dict[str, float]:
    wrapper.hardness = 1.0
    with torch.no_grad():
        output = replay_cached_layer(layer, held, device)
        assert wrapper.last_output is not None
        return {
            "layer": float(normalized_mse(output, held["layer_output"].to(device))),
            "projection": float(normalized_mse(wrapper.last_output, held["output"].to(device))),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--replay-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rotation", choices=("identity", "signed_hadamard_128", "signed_hadamard_1024"), required=True
    )
    parser.add_argument("--steps-per-round", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--proximity-weight", type=float, default=1.0)
    parser.add_argument("--projection-weight", type=float, default=0.1)
    parser.add_argument("--warm-start-report", type=Path)
    args = parser.parse_args()
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    if (
        args.output_dir.exists()
        or args.steps_per_round < 3
        or args.rounds < 1
        or args.learning_rate <= 0
        or args.proximity_weight < 0
        or args.projection_weight < 0
    ):
        raise ValueError("invalid layer fit budget or existing output")
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replay = json.loads(args.replay_report.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE"
        or not manifest.get("layer_replay_cached")
        or manifest.get("source_identity") != snapshot_identity(source)
        or len(manifest.get("rows", [])) < 2
        or replay.get("status") != "PASS_REPLAY"
        or replay.get("cache_manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError("Q4 layer replay not verified")
    device = torch.device("cuda:0")
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as handle:
        qat_weight = handle.get_tensor(manifest["module"] + ".weight").float().to(device)
    rows = []
    for entry in manifest["rows"]:
        path = cache_dir / entry["file"]
        if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
            raise ValueError("Q4 layer cache shard identity mismatch")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            selected_keys = set(handle.keys()) - {"logits_fp16"}
            rows.append({key: handle.get_tensor(key).to(device) for key in selected_keys})
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, args.gguf, expected_sha256=manifest["teacher_gguf_sha256"])
    model.requires_grad_(False)
    layer = model.get_submodule(manifest["layer"])
    target_role = manifest["module"].removeprefix(manifest["layer"] + ".")
    original_target = model.get_submodule(manifest["module"])
    wrapper = LayerFitLinear(qat_weight, name=manifest["module"], rotation=args.rotation).to(device)
    layer.set_submodule(target_role, wrapper)
    wrapper.hardness = 0.0
    with torch.no_grad():
        qat_output = replay_cached_layer(layer, rows[-1], device)
        assert wrapper.last_output is not None
        qat_baseline = {
            "layer": float(normalized_mse(qat_output, rows[-1]["layer_output"])),
            "projection": float(normalized_mse(wrapper.last_output, rows[-1]["output"])),
        }
    initial_hard = hard_held_loss(layer, wrapper, rows[-1], device)
    warm_start = None
    if args.warm_start_report:
        previous_path = args.warm_start_report.resolve(strict=True)
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if (
            previous.get("status") != "LOCAL_LAYER_FIT_ONLY_NO_TERNARY_EXPORT"
            or previous.get("source_identity") != snapshot_identity(source)
            or previous.get("cache_manifest_sha256") != sha256_file(manifest_path)
            or previous.get("rotation") != args.rotation
            or previous.get("module") != manifest["module"]
            or not previous.get("rounds")
        ):
            raise ValueError("warm-start report identity mismatch")
        last = previous["rounds"][-1]
        latent_path = previous_path.parent / last["latent_file"]
        if latent_path.resolve().parent != previous_path.parent or sha256_file(latent_path) != last["latent_sha256"]:
            raise ValueError("warm-start latent hash mismatch")
        with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"latent_fp32"}:
                raise ValueError("unexpected warm-start checkpoint tensors")
            starting = handle.get_tensor("latent_fp32").to(device)
        if starting.shape != wrapper.latent.shape or not torch.isfinite(starting).all():
            raise ValueError("invalid warm-start latent")
        with torch.no_grad():
            wrapper.latent.copy_(starting)
        warm_start = {
            "report_sha256": sha256_file(previous_path),
            "latent_sha256": last["latent_sha256"],
            "initial_held_train_hard_loss": hard_held_loss(layer, wrapper, rows[-1], device),
        }
    root = args.output_dir
    root.mkdir(parents=False)
    rounds = []
    try:
        for round_index in range(args.rounds):
            optimizer = torch.optim.AdamW([wrapper.latent], lr=args.learning_rate, weight_decay=0)
            snapshots: list[torch.Tensor] = []
            first_losses = None
            last_losses = None
            for step in range(args.steps_per_round):
                row = rows[step % (len(rows) - 1)]
                wrapper.hardness = min(1.0, (step + 1) / max(1, args.steps_per_round // 2))
                optimizer.zero_grad(set_to_none=True)
                output = replay_cached_layer(layer, row, device)
                assert wrapper.last_output is not None
                layer_loss = normalized_mse(output, row["layer_output"])
                projection_loss = normalized_mse(wrapper.last_output, row["output"])
                with torch.no_grad():
                    hard, _, _ = nearest_g128_ternary(wrapper.latent.detach())
                proximity = (wrapper.latent - hard).square().mean() / wrapper.latent.detach().square().mean().clamp_min(
                    1e-8
                )
                loss = layer_loss + args.projection_weight * projection_loss + args.proximity_weight * proximity
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite layer fit loss at round {round_index + 1}, step {step + 1}")
                loss.backward()
                optimizer.step()
                losses = {"layer": float(layer_loss.detach()), "projection": float(projection_loss.detach())}
                if first_losses is None:
                    first_losses = losses
                last_losses = losses
                if (step + 1) % 25 == 0 or step + 1 == args.steps_per_round:
                    print(
                        json.dumps({"round": round_index + 1, "step": step + 1, "train_loss": losses}),
                        flush=True,
                    )
                if step >= args.steps_per_round - 3:
                    snapshots.append(wrapper.latent.detach().cpu().clone())
            convergence = convergence_report(tuple(snapshots))
            held = hard_held_loss(layer, wrapper, rows[-1], device)
            checkpoint = root / f"latent-round-{round_index + 1:02d}.safetensors"
            save_file({"latent_fp32": wrapper.latent.detach().cpu().contiguous()}, str(checkpoint))
            round_report = {
                "round": round_index + 1,
                "first_train_loss": first_losses,
                "last_train_loss": last_losses,
                "held_train_hard_loss": held,
                "convergence": convergence,
                "latent_file": checkpoint.name,
                "latent_sha256": sha256_file(checkpoint),
            }
            rounds.append(round_report)
            print(json.dumps(round_report), flush=True)
            if convergence["converged"]:
                break
    finally:
        layer.set_submodule(target_role, original_target)
    report = {
        "status": "LOCAL_LAYER_FIT_ONLY_NO_TERNARY_EXPORT",
        "source_identity": snapshot_identity(source),
        "teacher_bridge": bridge,
        "cache_manifest_sha256": sha256_file(manifest_path),
        "replay_report_sha256": sha256_file(args.replay_report),
        "module": manifest["module"],
        "rotation": args.rotation,
        "proximity_weight": args.proximity_weight,
        "projection_weight": args.projection_weight,
        "qat_held_train_loss": qat_baseline,
        "initial_hard_held_train_loss": initial_hard,
        "warm_start": warm_start,
        "rounds": rounds,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
