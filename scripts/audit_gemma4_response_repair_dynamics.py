"""Audit saved parameter updates and hard ternary changes without model inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-bundle", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--initial-trainables", type=Path, required=True)
    parser.add_argument("--final-trainables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    parent = json.loads((args.parent_bundle / "manifest.json").read_text(encoding="utf-8"))
    candidate = json.loads((args.candidate_bundle / "manifest.json").read_text(encoding="utf-8"))
    if (parent["target_count"] != 205 or candidate["target_count"] != 205
            or set(parent["entries"]) != set(candidate["entries"])):
        raise ValueError("target set mismatch")
    total_codes = changed_codes = 0
    total_scale_abs_delta = total_scale_elements = 0
    per_target = []
    for name in sorted(parent["entries"]):
        old = load_file(str(args.parent_bundle / parent["entries"][name]["file"]), device="cpu")
        new = load_file(str(args.candidate_bundle / candidate["entries"][name]["file"]), device="cpu")
        if set(old) != set(new) or old["codes"].shape != new["codes"].shape:
            raise ValueError(f"target artifact mismatch: {name}")
        flips = int((old["codes"] != new["codes"]).sum())
        scale_delta = float((old["scales"] - new["scales"]).abs().sum())
        total_codes += old["codes"].numel()
        changed_codes += flips
        total_scale_abs_delta += scale_delta
        total_scale_elements += old["scales"].numel()
        per_target.append({"name": name, "hard_code_flips": flips,
                           "hard_code_count": old["codes"].numel(),
                           "mean_abs_scale_delta": scale_delta / old["scales"].numel()})
    update = {"factors": {"tensors": 0, "changed_tensors": 0, "l2_sum": 0.0},
              "adapters": {"tensors": 0, "changed_tensors": 0, "l2_sum": 0.0}}
    with (safe_open(str(args.initial_trainables), framework="pt", device="cpu") as initial,
          safe_open(str(args.final_trainables), framework="pt", device="cpu") as final):
        if set(initial.keys()) != set(final.keys()):
            raise ValueError("trainable parameter set changed")
        for name in initial.keys():  # noqa: SIM118 - safe_open is not iterable
            old, new = initial.get_tensor(name), final.get_tensor(name)
            if old.shape != new.shape or not torch.isfinite(new).all():
                raise ValueError(f"invalid trainable: {name}")
            family = "adapters" if name.endswith(("adapter_a", "adapter_b")) else "factors"
            delta = new - old
            update[family]["tensors"] += 1
            update[family]["changed_tensors"] += int(bool(delta.abs().max()))
            update[family]["l2_sum"] += float(delta.float().norm())
    report = {
        "status": "MEASURED_NOT_QUALITY_PASS",
        "target_count": 205, "hard_code_count": total_codes,
        "hard_code_flips": changed_codes,
        "hard_code_flip_fraction": changed_codes / total_codes,
        "mean_abs_group_scale_delta": total_scale_abs_delta / total_scale_elements,
        "trainable_update": update,
        "per_target": per_target,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_target"}))


if __name__ == "__main__":
    main()
