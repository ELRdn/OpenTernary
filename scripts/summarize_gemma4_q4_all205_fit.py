"""Audit every Q4-trained latent against the untouched training audit rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import torch
from fit_gemma4_q4_all_projections import normalized_mse, read_target_splits
from safetensors import safe_open

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import rotate_pair
from openternary.research.ternary_convergence import nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fit-run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true", help="audit a snapshot of completed targets in an active fit")
    mode.add_argument("--slice", action="store_true", help="audit a completed contiguous target subset")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("summary output already exists")
    source = args.source.resolve(strict=True)
    cache_dir = args.cache_dir.resolve(strict=True)
    run_dir = args.fit_run_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    progress_path = run_dir / "progress.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    progress_bytes = progress_path.read_bytes()
    progress = json.loads(progress_bytes)
    audit_rows = progress.get("audit_rows")
    seed = progress.get("rotation_seed", 42)
    targets = progress.get("targets", [])
    start = progress.get("start_index")
    end = progress.get("end_index")
    expected_status = "IN_PROGRESS_LATENT_ONLY" if args.partial else "COMPLETE_LATENT_ONLY"
    if args.partial:
        valid_range = start == 0 and end == 205 and 1 <= len(targets) < 205
    elif args.slice:
        valid_range = (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= 205
            and len(targets) == end - start
        )
    else:
        valid_range = start == 0 and end == 205 and len(targets) == 205
    if (
        manifest.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("target_count") != 205
        or progress.get("status") != expected_status
        or progress.get("source_identity") != manifest["source_identity"]
        or progress.get("cache_manifest_sha256") != sha256_file(manifest_path)
        or not isinstance(audit_rows, int)
        or audit_rows < 1
        or not isinstance(seed, int)
        or seed < 0
        or not isinstance(targets, list)
        or not valid_range
    ):
        raise ValueError("provenance-checked fit snapshot required")
    rows = []
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        for offset, target in enumerate(targets):
            index = start + offset
            name = manifest["targets"][index]
            if target.get("index") != index or target.get("module") != name:
                raise ValueError(f"target order mismatch: {index}")
            filename = target.get("selected_latent_file")
            if target.get("status") != "STRICT_CONVERGED_LATENT_ONLY" or not isinstance(filename, str):
                raise ValueError(f"unconverged target in all-205 audit: {index}")
            latent_path = run_dir / filename
            if latent_path.resolve().parent != run_dir or sha256_file(latent_path) != target["selected_latent_sha256"]:
                raise ValueError(f"latent hash mismatch: {index}")
            _, _, _, _, audit_x, audit_y = read_target_splits(
                cache_dir, manifest, index, torch.device("cpu"), audit_rows
            )
            qat = weights.get_tensor(name + ".weight").float()
            with safe_open(str(latent_path), framework="pt", device="cpu") as saved:
                if set(saved.keys()) != {"latent_fp32"}:
                    raise ValueError(f"unexpected latent contents: {index}")
                latent = saved.get_tensor("latent_fp32")
            if latent.dtype != torch.float32 or latent.shape != qat.shape or not bool(torch.isfinite(latent).all()):
                raise ValueError(f"invalid saved latent: {index}")
            qat_mse = normalized_mse(torch.nn.functional.linear(audit_x, qat), audit_y)
            arm = next((arm for arm in target["arms"] if arm["rotation"] == target["selected_rotation"]), None)
            if arm is None or arm.get("strict_convergence", {}).get("converged") is not True:
                raise ValueError(f"selected rotation did not converge: {index}")
            hard_mse = arm.get("audit_train_hard_mse")
            if not isinstance(hard_mse, (float, int)) or hard_mse < 0 or qat_mse <= 0:
                raise ValueError(f"invalid training audit metric: {index}")
            rotated_x, _ = rotate_pair(audit_x, qat[:1], method=target["selected_rotation"], name=name, seed=seed)
            hard, codes, _ = nearest_g128_ternary(latent)
            distance = float(torch.linalg.vector_norm(latent - hard) / torch.linalg.vector_norm(latent))
            nonzero_fraction = float((codes != 0).float().mean())
            logged_convergence = arm["strict_convergence"]
            if (
                not 0 < nonzero_fraction <= 1
                or distance > 1e-4
                or abs(distance - logged_convergence["relative_rms"]) > 1e-6
                or abs(nonzero_fraction - logged_convergence["nonzero_fraction"]) > 1e-6
            ):
                raise ValueError(f"saved latent does not reproduce convergence: {index}")
            verified_mse = normalized_mse(torch.nn.functional.linear(rotated_x, hard), audit_y)
            if abs(verified_mse - hard_mse) > 1e-5 + 1e-3 * hard_mse:
                raise ValueError(f"saved latent does not reproduce audit metric: {index}")
            rows.append(
                {
                    "index": index,
                    "module": name,
                    "rotation": target["selected_rotation"],
                    "qat_audit_mse": qat_mse,
                    "hard_audit_mse": verified_mse,
                    "hard_over_qat_ratio": verified_mse / qat_mse,
                    "relative_rms": distance,
                    "nonzero_fraction": nonzero_fraction,
                }
            )
            if offset % 10 == 9 or offset == len(targets) - 1:
                print(json.dumps({"audited": offset + 1, "of": len(targets)}), flush=True)
    ratios = [row["hard_over_qat_ratio"] for row in rows]
    report = {
        "status": (
            "PARTIAL_GEOMETRIC_AUDIT_ONLY_NO_TERNARY_EXPORT"
            if args.partial else (
                "TARGET_SLICE_GEOMETRIC_AUDIT_ONLY_NO_TERNARY_EXPORT"
                if args.slice else "COMPLETE_GEOMETRIC_AUDIT_ONLY_NO_TERNARY_EXPORT"
            )
        ),
        "cache_manifest_sha256": sha256_file(manifest_path),
        "fit_progress_sha256": hashlib.sha256(progress_bytes).hexdigest(),
        "train_rows": len(manifest["rows"]) - manifest["held_row_count"] - audit_rows,
        "selection_rows": manifest["held_row_count"],
        "audit_rows": audit_rows,
        "target_count": len(rows),
        "rotation_seed": seed,
        "start_index": start,
        "end_index": end,
        "rotation_counts": dict(Counter(row["rotation"] for row in rows)),
        "median_hard_over_qat_ratio": statistics.median(ratios),
        "min_hard_over_qat_ratio": min(ratios),
        "max_hard_over_qat_ratio": max(ratios),
        "max_relative_rms": max(row["relative_rms"] for row in rows),
        "targets": rows,
        "quality_accepted": False,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "targets"}), flush=True)


if __name__ == "__main__":
    main()
