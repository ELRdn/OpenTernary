"""Screen signed Hadamard seeds against Q4 teacher outputs before fitting.

The selection rows choose a seed; audit rows are reported only after selection.
No latent, codes, or ternary model is saved.
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--target-indices", nargs="+", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output-rows", type=int, default=128)
    parser.add_argument("--audit-rows", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or not args.target_indices
        or len(set(args.target_indices)) != len(args.target_indices)
        or any(index < 0 or index >= 205 for index in args.target_indices)
        or not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
        or any(seed < 0 for seed in args.seeds)
        or args.output_rows < 1
        or args.audit_rows < 1
    ):
        raise ValueError("invalid seed screen configuration")
    source = args.source.resolve(strict=True)
    cache_dir = args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("target_count") != 205
        or manifest.get("held_row_count") != 4
        or len(manifest.get("rows", [])) != 20
        or args.audit_rows != 4
    ):
        raise ValueError("expected frozen balanced 20-row Q4 projection cache")
    targets = []
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        for index in args.target_indices:
            name = manifest["targets"][index]
            _, _, selection_x, selection_y, audit_x, audit_y = read_target_splits(
                cache_dir, manifest, index, torch.device("cpu"), args.audit_rows
            )
            qat = weights.get_tensor(name + ".weight").float()[: args.output_rows].contiguous()
            selection_y = selection_y[:, : qat.shape[0]]
            audit_y = audit_y[:, : qat.shape[0]]
            if qat.shape[0] != args.output_rows:
                raise ValueError("target has fewer output rows than requested")
            qat_selection = normalized_mse(torch.nn.functional.linear(selection_x, qat), selection_y)
            qat_audit = normalized_mse(torch.nn.functional.linear(audit_x, qat), audit_y)
            arms = []
            for method in ("identity", "signed_hadamard_128", "signed_hadamard_1024"):
                for seed in ([42] if method == "identity" else args.seeds):
                    selected_x, rotated_qat = rotate_pair(selection_x, qat, method=method, name=name, seed=seed)
                    audited_x, _ = rotate_pair(audit_x, qat[:1], method=method, name=name, seed=seed)
                    hard, _, _ = nearest_g128_ternary(rotated_qat)
                    arms.append(
                        {
                            "method": method,
                            "seed": seed,
                            "selection_mse": normalized_mse(torch.nn.functional.linear(selected_x, hard), selection_y),
                            "audit_mse": normalized_mse(torch.nn.functional.linear(audited_x, hard), audit_y),
                        }
                    )
            chosen = min(arms, key=lambda arm: arm["selection_mse"])
            default = next(arm for arm in arms if arm["method"] == "signed_hadamard_1024" and arm["seed"] == 42)
            row = {
                "index": index,
                "module": name,
                "qat_selection_mse": qat_selection,
                "qat_audit_mse": qat_audit,
                "selected_by_selection": {"method": chosen["method"], "seed": chosen["seed"]},
                "selected_audit_over_default_h1024_seed42": chosen["audit_mse"] / default["audit_mse"],
                "arms": arms,
            }
            targets.append(row)
            print(json.dumps({key: value for key, value in row.items() if key != "arms"}), flush=True)
    report = {
        "status": "ROTATION_SEED_SCREEN_ONLY_NO_TERNARY_EXPORT",
        "cache_manifest_sha256": sha256_file(manifest_path),
        "source_identity": snapshot_identity(source),
        "target_indices": args.target_indices,
        "seeds": args.seeds,
        "output_rows": args.output_rows,
        "train_rows_unused": 12,
        "selection_rows": 4,
        "audit_rows": 4,
        "targets": targets,
        "quality_accepted": False,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
