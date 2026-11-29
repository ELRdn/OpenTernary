"""Measure train-only coordinate trit search on a Q4 projection slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fit_gemma4_q4_all_projections import normalized_mse, read_target_splits
from safetensors import safe_open

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import improve_g128_codes, rotate_pair
from openternary.research.ternary_convergence import nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fit-run-dir", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--output-rows", type=int, required=True)
    parser.add_argument("--sweeps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output_rows < 1 or args.sweeps < 1 or not 0 <= args.target_index < 205:
        raise ValueError("invalid code search diagnostic configuration")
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
        or manifest.get("target_count") != 205
        or manifest.get("source_identity") != snapshot_identity(source)
        or progress.get("status") != "COMPLETE_LATENT_ONLY"
        or progress.get("source_identity") != manifest["source_identity"]
        or progress.get("cache_manifest_sha256") != sha256_file(manifest_path)
        or not isinstance(progress.get("audit_rows"), int)
        or progress["audit_rows"] < 1
    ):
        raise ValueError("Q4 code search provenance mismatch")
    targets = [target for target in progress["targets"] if target["index"] == args.target_index]
    if len(targets) != 1:
        raise ValueError("selected target absent or duplicated")
    target = targets[0]
    name = manifest["targets"][args.target_index]
    filename = target.get("selected_latent_file")
    if target.get("module") != name or target.get("status") != "STRICT_CONVERGED_LATENT_ONLY" or not isinstance(filename, str):
        raise ValueError("selected latent is not converged")
    latent_path = run_dir / filename
    if latent_path.resolve().parent != run_dir or sha256_file(latent_path) != target["selected_latent_sha256"]:
        raise ValueError("selected latent hash mismatch")
    with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"latent_fp32"}:
            raise ValueError("unexpected latent contents")
        latent = handle.get_tensor("latent_fp32")[: args.output_rows].float().contiguous()
    if latent.shape[0] != args.output_rows:
        raise ValueError("requested output rows exceed projection width")
    train_x, train_y, selection_x, selection_y, audit_x, audit_y = read_target_splits(
        cache_dir, manifest, args.target_index, torch.device("cpu"), progress["audit_rows"]
    )
    train_y = train_y[:, : args.output_rows]
    selection_y = selection_y[:, : args.output_rows]
    audit_y = audit_y[:, : args.output_rows]
    rotation = target["selected_rotation"]
    train_x, _ = rotate_pair(train_x, latent, method=rotation, name=name, seed=42)
    selection_x, _ = rotate_pair(selection_x, latent, method=rotation, name=name, seed=42)
    audit_x, _ = rotate_pair(audit_x, latent, method=rotation, name=name, seed=42)
    with torch.inference_mode():
        _, codes, scales = nearest_g128_ternary(latent)
        fitted, raw_losses = improve_g128_codes(codes, scales, train_x, train_y, sweeps=args.sweeps)
        before = (codes.reshape(args.output_rows, -1, 128).float() * scales[:, :, None]).reshape_as(latent)
        after = (fitted.reshape(args.output_rows, -1, 128).float() * scales[:, :, None]).reshape_as(latent)
        metrics = {}
        for label, features, output in (
            ("train", train_x, train_y),
            ("selection", selection_x, selection_y),
            ("audit", audit_x, audit_y),
        ):
            metrics[label] = {
                "before": normalized_mse(torch.nn.functional.linear(features, before), output),
                "after": normalized_mse(torch.nn.functional.linear(features, after), output),
            }
    report = {
        "status": "IN_MEMORY_CODE_SEARCH_DIAGNOSTIC_NO_WEIGHTS_SAVED",
        "cache_manifest_sha256": sha256_file(manifest_path),
        "fit_progress_sha256": sha256_file(progress_path),
        "latent_sha256": target["selected_latent_sha256"],
        "target_index": args.target_index,
        "module": name,
        "rotation": rotation,
        "output_rows": args.output_rows,
        "sweeps": args.sweeps,
        "changed_trit_fraction": float((codes != fitted).float().mean()),
        "raw_train_losses": raw_losses,
        "normalized_mse": metrics,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
