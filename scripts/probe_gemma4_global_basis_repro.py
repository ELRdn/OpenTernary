"""Hash frozen rotated weights and initial G128 codes across fresh GPU processes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.quant.grouping import quantize_groupwise
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import rotate_last_dim


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.trials < 2:
        raise ValueError("output must be new and trials must be at least two")
    source = args.source.resolve()
    manifest = args.manifest.resolve()
    names = canonical_target_names(manifest, source)
    if not set(args.target) <= set(names):
        raise ValueError("probe targets must belong to the canonical 205")
    rotations, _ = load_rotation_plan(manifest, source)
    rows = []
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
        for name in args.target:
            source_weight = weights.get_tensor(name + ".weight").to("cuda:0", dtype=torch.bfloat16)
            cayley = rotations[name].to("cuda:0")
            trials = []
            with torch.no_grad():
                for _ in range(args.trials):
                    rotated = rotate_last_dim(source_weight, cayley)
                    quantized = quantize_groupwise(rotated, 128)
                    trials.append(
                        {
                            "rotated_sha256": tensor_sha256(rotated),
                            "codes_sha256": tensor_sha256(quantized.codes),
                            "scales_sha256": tensor_sha256(quantized.scales),
                        }
                    )
            rows.append({"name": name, "weight_shape": list(source_weight.shape), "trials": trials})
    report = {
        "status": "PROBED",
        "source": str(source),
        "manifest_sha256": sha256_file(manifest),
        "device": torch.cuda.get_device_name(0),
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "targets": len(rows), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
