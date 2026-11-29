"""Screen one to three in-memory trit planes against verified Q4 projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fit_gemma4_q4_all_projections import normalized_mse, read_target_rows
from safetensors import safe_open

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import greedy_g128_planes, rotate_pair
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.indices or len(set(args.indices)) != len(args.indices):
        raise ValueError("invalid probe indices or existing output")
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("target_count") != 205
        or any(not 0 <= index < 205 for index in args.indices)
    ):
        raise ValueError("verified 205 Q4 projection cache required")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report: dict[str, object] = {
        "status": "IN_MEMORY_MULTIPLANE_TRAIN_SCREEN_ONLY_NO_EXPORT",
        "source_identity": snapshot_identity(source),
        "cache_manifest_sha256": sha256_file(manifest_path),
        "held_row": 3,
        "targets": [],
    }
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        for index in args.indices:
            name = manifest["targets"][index]
            qat = weights.get_tensor(name + ".weight").float().to(device)
            train_input, train_output, held_input, held_output = read_target_rows(cache_dir, manifest, index, device)
            qat_held = normalized_mse(torch.nn.functional.linear(held_input, qat), held_output)
            trials = []
            for rotation in ("identity", "signed_hadamard_128", "signed_hadamard_1024"):
                rotated_train, rotated_weight = rotate_pair(train_input, qat, method=rotation, name=name, seed=42)
                rotated_held, _ = rotate_pair(held_input, qat, method=rotation, name=name, seed=42)
                planes = greedy_g128_planes(rotated_weight, 3)
                reconstruction = torch.zeros_like(rotated_weight)
                for plane_index, plane in enumerate(planes, start=1):
                    reconstruction = reconstruction + plane
                    trials.append(
                        {
                            "rotation": rotation,
                            "planes": plane_index,
                            "weight_relative_rms": float(
                                (rotated_weight - reconstruction).norm() / rotated_weight.norm()
                            ),
                            "train_projection_mse": normalized_mse(
                                torch.nn.functional.linear(rotated_train, reconstruction), train_output
                            ),
                            "held_projection_mse": normalized_mse(
                                torch.nn.functional.linear(rotated_held, reconstruction), held_output
                            ),
                        }
                    )
            row = {"index": index, "module": name, "qat_held_projection_mse": qat_held, "trials": trials}
            report["targets"].append(row)  # type: ignore[union-attr]
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
