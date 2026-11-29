"""Summarize teacher top-64 probability coverage on scored positions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from openternary.research.global_ternary.contracts import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = args.teacher_cache.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("temperature") != 2.0 or manifest.get("top_k") != 64:
        raise ValueError("teacher cache contract mismatch")
    values: dict[str, list[torch.Tensor]] = defaultdict(list)
    for split in ("train", "dev"):
        for row in manifest["entries"][split]:
            path = cache / row["file"]
            if path.resolve().parent != cache or sha256_file(path) != row["sha256"]:
                raise ValueError(f"teacher cache shard mismatch: {row['file']}")
            tensors = load_file(str(path), device="cpu")
            mask = tensors["loss_mask"].bool()
            if mask.shape != tensors["teacher_tail_prob"].shape or int(mask.sum()) != row["scored_tokens"]:
                raise ValueError(f"scored mask mismatch: {row['file']}")
            mass = 1.0 - tensors["teacher_tail_prob"][mask].float()
            if not torch.isfinite(mass).all() or (mass < 0).any() or (mass > 1).any():
                raise ValueError(f"invalid top-64 mass: {row['file']}")
            values[f"{split}:{row['language']}:{row['kind']}"].append(mass)
    groups: dict[str, dict[str, float | int]] = {}
    for name, parts in sorted(values.items()):
        mass = torch.cat(parts)
        groups[name] = {
            "scored_tokens": mass.numel(),
            "mean_top64_mass": float(mass.mean()),
            "p10_top64_mass": float(torch.quantile(mass, 0.10)),
            "median_top64_mass": float(torch.median(mass)),
            "minimum_top64_mass": float(mass.min()),
        }
    report = {
        "status": "PASS",
        "teacher_cache_manifest_sha256": sha256_file(manifest_path),
        "temperature": 2.0,
        "groups": groups,
        "scope": "top-64 probability mass only; full-vocabulary KL gap not measured",
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
