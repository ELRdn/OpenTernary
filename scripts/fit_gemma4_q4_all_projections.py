"""Fit verified Q4 projection targets from QAT, storing latent weights only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import FitConfig, fit_projection, pull_latent_toward_g128, rotate_pair
from openternary.research.ternary_convergence import ConvergenceLimits, convergence_report, nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def normalized_mse(predicted: torch.Tensor, target: torch.Tensor) -> float:
    return float(((predicted - target).square().mean() / target.square().mean().clamp_min(1e-8)).item())


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_target_rows(
    cache_dir: Path, manifest: dict[str, object], target_index: int, device: torch.device
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    inputs = []
    outputs = []
    name = manifest["targets"][target_index]
    for row in manifest["rows"]:
        entry = row["projections"][target_index]
        path = cache_dir / entry["file"]
        if (
            entry["module"] != name
            or path.resolve().parent != cache_dir
            or sha256_file(path) != entry["sha256"]
        ):
            raise ValueError(f"projection cache provenance mismatch: {name}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"input", "output"}:
                raise ValueError("unexpected projection cache tensors")
            inputs.append(handle.get_tensor("input").to(device))
            outputs.append(handle.get_tensor("output").to(device))
    return inputs, outputs


def read_target_rows(
    cache_dir: Path, manifest: dict[str, object], target_index: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs, outputs = load_target_rows(cache_dir, manifest, target_index, device)
    held_count = manifest.get("held_row_count", 1)
    if not isinstance(held_count, int) or not 1 <= held_count < len(inputs):
        raise ValueError("invalid held training row count")
    return (
        torch.cat(inputs[:-held_count]),
        torch.cat(outputs[:-held_count]),
        torch.cat(inputs[-held_count:]),
        torch.cat(outputs[-held_count:]),
    )


def read_target_splits(
    cache_dir: Path, manifest: dict[str, object], target_index: int, device: torch.device, audit_rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs, outputs = load_target_rows(cache_dir, manifest, target_index, device)
    selection_rows = manifest.get("held_row_count", 1)
    if (
        not isinstance(selection_rows, int)
        or not 1 <= audit_rows < len(inputs)
        or selection_rows + audit_rows >= len(inputs)
    ):
        raise ValueError("invalid selection or audit training row count")
    train_end = -selection_rows - audit_rows
    selection_end = -audit_rows
    return (
        torch.cat(inputs[:train_end]),
        torch.cat(outputs[:train_end]),
        torch.cat(inputs[train_end:selection_end]),
        torch.cat(outputs[train_end:selection_end]),
        torch.cat(inputs[selection_end:]),
        torch.cat(outputs[selection_end:]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=205)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--proximity-weight", type=float, default=100.0)
    parser.add_argument("--rotations", nargs="+", default=["identity", "signed_hadamard_128", "signed_hadamard_1024"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--warm-start-run-dir", type=Path)
    parser.add_argument("--audit-rows", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    rotations = ("identity", "signed_hadamard_128", "signed_hadamard_1024")
    if (
        args.output_dir.exists() != args.resume
        or not 0 <= args.start_index < args.end_index <= 205
        or args.steps < 3
        or args.learning_rate <= 0
        or args.proximity_weight < 0
        or args.audit_rows < 0
        or args.seed < 0
        or (args.device == "cuda" and not torch.cuda.is_available())
        or not args.rotations
        or len(set(args.rotations)) != len(args.rotations)
        or not set(args.rotations) <= set(rotations)
    ):
        raise ValueError("invalid all-projection fit budget")
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("target_count") != 205
        or len(manifest.get("targets", [])) != 205
        or len(manifest.get("rows", [])) < 4
        or not isinstance(manifest.get("held_row_count", 1), int)
        or not 1 <= manifest.get("held_row_count", 1) < len(manifest["rows"])
        or manifest.get("held_row_count", 1) + args.audit_rows >= len(manifest["rows"])
        or any(len(row.get("projections", [])) != 205 for row in manifest["rows"])
    ):
        raise ValueError("complete verified 205 Q4 projection cache required")
    warm_start = None
    warm_targets = {}
    if args.warm_start_run_dir:
        warm_root = args.warm_start_run_dir.resolve(strict=True)
        warm_progress_path = warm_root / "progress.json"
        warm_start = json.loads(warm_progress_path.read_text(encoding="utf-8"))
        if (
            warm_start.get("status") != "COMPLETE_LATENT_ONLY"
            or warm_start.get("source_identity") != snapshot_identity(source)
            or warm_start.get("cache_manifest_sha256") != sha256_file(manifest_path)
            or warm_start.get("rotation_seed", 42) != args.seed
        ):
            raise ValueError("warm-start candidate provenance mismatch")
        warm_targets = {target["module"]: target for target in warm_start["targets"]}
    root = args.output_dir.resolve() if args.resume else args.output_dir
    if not args.resume:
        root.mkdir(parents=False)
    expected_progress: dict[str, object] = {
        "status": "IN_PROGRESS_LATENT_ONLY",
        "source_identity": snapshot_identity(source),
        "cache_manifest_sha256": sha256_file(manifest_path),
        "start_index": args.start_index,
        "end_index": args.end_index,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "proximity_weight": args.proximity_weight,
        "audit_rows": args.audit_rows,
        "rotations": args.rotations,
        "warm_start_progress_sha256": sha256_file(warm_progress_path) if warm_start else None,
        "targets": [],
    }
    if args.seed != 42:
        expected_progress["rotation_seed"] = args.seed
    if args.device != "auto":
        expected_progress["device"] = args.device
    if args.resume:
        progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
        if (
            progress.get("status") not in {"IN_PROGRESS_LATENT_ONLY", "FAILED"}
            or progress.get("rotation_seed", 42) != args.seed
            or progress.get("device", "auto") != args.device
            or any(
            progress.get(key) != value for key, value in expected_progress.items() if key not in {"status", "targets"}
            )
        ):
            raise ValueError("resume run configuration/provenance mismatch")
        completed = progress.get("targets")
        if not isinstance(completed, list) or len(completed) >= args.end_index - args.start_index:
            raise ValueError("invalid completed target sequence for resume")
        for offset, target in enumerate(completed):
            index = args.start_index + offset
            if target.get("index") != index or target.get("module") != manifest["targets"][index]:
                raise ValueError("resume target order mismatch")
            if target.get("status") == "STRICT_CONVERGED_LATENT_ONLY":
                path = root / target["selected_latent_file"]
                if path.resolve().parent != root or sha256_file(path) != target["selected_latent_sha256"]:
                    raise ValueError("resume latent hash mismatch")
            elif target.get("status") != "NOT_CONVERGED" or target.get("selected_latent_file") is not None:
                raise ValueError("invalid resume target status")
        progress["status"] = "IN_PROGRESS_LATENT_ONLY"
        progress.pop("error", None)
        start_index = args.start_index + len(completed)
    else:
        progress = expected_progress
        start_index = args.start_index
        atomic_json(root / "progress.json", progress)
    device = torch.device(
        "cpu" if args.device == "cpu" else "cuda:0" if args.device == "cuda" or torch.cuda.is_available() else "cpu"
    )
    limits = ConvergenceLimits(relative_rms=1e-4, code_flip_fraction=0)
    try:
        with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
            available_weights = set(weights.keys())
            for target_index in range(start_index, args.end_index):
                name = manifest["targets"][target_index]
                key = name + ".weight"
                if key not in available_weights:
                    raise ValueError(f"missing QAT weight: {key}")
                qat = weights.get_tensor(key).float().to(device)
                if args.audit_rows:
                    train_input, train_output, held_input, held_output, audit_input, audit_output = read_target_splits(
                        cache_dir, manifest, target_index, device, args.audit_rows
                    )
                else:
                    train_input, train_output, held_input, held_output = read_target_rows(
                        cache_dir, manifest, target_index, device
                    )
                    audit_input = audit_output = None
                if qat.ndim != 2 or qat.shape[1] != train_input.shape[1] or qat.shape[0] != train_output.shape[1]:
                    raise ValueError(f"QAT and Q4 cache shape mismatch: {name}")
                baseline = normalized_mse(torch.nn.functional.linear(held_input, qat), held_output)
                arms = []
                initial_latent = None
                warm_info = None
                prior = warm_targets.get(name)
                if prior is not None:
                    if prior.get("status") != "STRICT_CONVERGED_LATENT_ONLY":
                        raise ValueError(f"warm-start target is not converged: {name}")
                    prior_file = warm_root / prior["selected_latent_file"]
                    if (
                        prior_file.resolve().parent != warm_root
                        or sha256_file(prior_file) != prior["selected_latent_sha256"]
                    ):
                        raise ValueError(f"warm-start latent hash mismatch: {name}")
                    with safe_open(str(prior_file), framework="pt", device="cpu") as prior_handle:
                        if set(prior_handle.keys()) != {"latent_fp32"}:
                            raise ValueError("unexpected warm-start contents")
                        initial_latent = prior_handle.get_tensor("latent_fp32").to(device)
                    if initial_latent.shape != qat.shape or not torch.isfinite(initial_latent).all():
                        raise ValueError(f"warm-start latent shape/value mismatch: {name}")
                    warm_info = {
                        "rotation": prior["selected_rotation"],
                        "latent_sha256": prior["selected_latent_sha256"],
                    }
                for rotation in args.rotations:
                    latent, fit = fit_projection(
                        qat,
                        train_input,
                        train_output,
                        name=name,
                        config=FitConfig(
                            steps=args.steps,
                            learning_rate=args.learning_rate,
                            proximity_weight=args.proximity_weight,
                            rotation=rotation,
                            seed=args.seed,
                        ),
                        initial_latent=initial_latent if warm_info and warm_info["rotation"] == rotation else None,
                    )
                    snapshots = []
                    for _ in range(8):
                        pull_latent_toward_g128(latent, 0.75)
                        snapshots.append(latent.detach().cpu().clone())
                    convergence = convergence_report(tuple(snapshots[-3:]), limits)
                    hard, _, _ = nearest_g128_ternary(latent)
                    rotated_held, _ = rotate_pair(held_input, qat, method=rotation, name=name, seed=args.seed)
                    hard_loss = normalized_mse(torch.nn.functional.linear(rotated_held, hard), held_output)
                    audit_loss = None
                    if audit_input is not None and audit_output is not None:
                        rotated_audit, _ = rotate_pair(audit_input, qat, method=rotation, name=name, seed=args.seed)
                        audit_loss = normalized_mse(torch.nn.functional.linear(rotated_audit, hard), audit_output)
                    arms.append(
                        {
                            "rotation": rotation,
                            "fit_convergence": fit["convergence"],
                            "train_hard_mse": fit["hard_output_loss"],
                            "strict_convergence": convergence,
                            "held_train_hard_mse": hard_loss,
                            "audit_train_hard_mse": audit_loss,
                            "latent": latent.detach().cpu().contiguous(),
                        }
                    )
                eligible = [arm for arm in arms if arm["strict_convergence"]["converged"]]
                best = min(eligible, key=lambda arm: arm["held_train_hard_mse"]) if eligible else None
                saved = None
                if best is not None:
                    saved = f"latent-{target_index:03d}.safetensors"
                    save_file({"latent_fp32": best["latent"]}, str(root / saved))
                report = {
                    "index": target_index,
                    "module": name,
                    "qat_held_train_mse": baseline,
                    "warm_start": warm_info,
                    "arms": [
                        {key: value for key, value in arm.items() if key != "latent"} for arm in arms
                    ],
                    "selected_rotation": best["rotation"] if best else None,
                    "selected_latent_file": saved,
                    "selected_latent_sha256": sha256_file(root / saved) if saved else None,
                    "status": "STRICT_CONVERGED_LATENT_ONLY" if best else "NOT_CONVERGED",
                }
                progress["targets"].append(report)  # type: ignore[union-attr]
                atomic_json(root / "progress.json", progress)
                print(json.dumps({"index": target_index, "module": name, "status": report["status"]}), flush=True)
        progress["status"] = "COMPLETE_LATENT_ONLY"
    except Exception as exc:
        progress["status"] = "FAILED"
        progress["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        atomic_json(root / "progress.json", progress)


if __name__ == "__main__":
    main()
