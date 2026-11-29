"""Diagnose Q4 activation-aware scale refits without saving ternary weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fit_gemma4_q4_all_projections import normalized_mse, read_target_rows
from safetensors import safe_open

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import refit_g128_scales, rotate_pair
from openternary.research.ternary_convergence import nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fit-run-dir", type=Path, required=True)
    parser.add_argument("--target-indices", type=int, nargs="+", required=True)
    parser.add_argument("--ridge-strengths", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or len(set(args.target_indices)) != len(args.target_indices)
        or len(set(args.ridge_strengths)) != len(args.ridge_strengths)
        or any(index < 0 or index >= 205 for index in args.target_indices)
        or any(not 0 < strength < float("inf") for strength in args.ridge_strengths)
    ):
        raise ValueError("invalid scale refit diagnostic configuration")
    source = args.source.resolve(strict=True)
    cache_dir = args.cache_dir.resolve(strict=True)
    run_dir = args.fit_run_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    progress_path = run_dir / "progress.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("target_count") != 205
        or progress.get("status") != "COMPLETE_LATENT_ONLY"
        or progress.get("source_identity") != manifest["source_identity"]
        or progress.get("cache_manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError("Q4 teacher or latent provenance mismatch")
    by_index = {target["index"]: target for target in progress["targets"]}
    if len(by_index) != len(progress["targets"]) or not set(args.target_indices) <= set(by_index):
        raise ValueError("selected target outside completed fit")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    reports = []
    with torch.inference_mode():
        for index in args.target_indices:
            target = by_index[index]
            name = manifest["targets"][index]
            filename = target.get("selected_latent_file")
            if not isinstance(filename, str):
                raise ValueError(f"missing selected latent: {index}")
            latent_path = run_dir / filename
            if (
                target.get("module") != name
                or target.get("status") != "STRICT_CONVERGED_LATENT_ONLY"
                or latent_path.resolve().parent != run_dir
                or sha256_file(latent_path) != target["selected_latent_sha256"]
            ):
                raise ValueError(f"invalid selected latent: {index}")
            with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
                if set(handle.keys()) != {"latent_fp32"}:
                    raise ValueError("unexpected latent contents")
                latent = handle.get_tensor("latent_fp32").to(device)
            train_x, train_y, held_x, held_y = read_target_rows(cache_dir, manifest, index, device)
            rotation = target["selected_rotation"]
            train_rotated, _ = rotate_pair(train_x, latent, method=rotation, name=name, seed=42)
            held_rotated, _ = rotate_pair(held_x, latent, method=rotation, name=name, seed=42)
            hard, codes, scales = nearest_g128_ternary(latent)
            original_train = normalized_mse(torch.nn.functional.linear(train_rotated, hard), train_y)
            original_held = normalized_mse(torch.nn.functional.linear(held_rotated, hard), held_y)
            arms = []
            for strength in args.ridge_strengths:
                fitted = refit_g128_scales(codes, scales, train_rotated, train_y, ridge_strength=strength)
                candidate = (codes.reshape(codes.shape[0], -1, 128).float() * fitted[:, :, None]).reshape_as(latent)
                arms.append(
                    {
                        "ridge_strength": strength,
                        "train_mse": normalized_mse(torch.nn.functional.linear(train_rotated, candidate), train_y),
                        "held_train_mse": normalized_mse(torch.nn.functional.linear(held_rotated, candidate), held_y),
                        "nonpositive_scale_fraction": float((fitted <= 0).float().mean()),
                    }
                )
            row = {
                "index": index,
                "module": name,
                "rotation": rotation,
                "latent_sha256": target["selected_latent_sha256"],
                "original_train_mse": original_train,
                "original_held_train_mse": original_held,
                "arms": arms,
            }
            reports.append(row)
            print(json.dumps(row), flush=True)
    payload = {
        "status": "TRAIN_ONLY_SCALE_REFIT_DIAGNOSTIC_NO_WEIGHTS_SAVED",
        "cache_manifest_sha256": sha256_file(manifest_path),
        "fit_progress_sha256": sha256_file(progress_path),
        "ridge_strengths": args.ridge_strengths,
        "targets": reports,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
