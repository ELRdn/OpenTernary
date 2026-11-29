"""Audit frozen teacher distributions and next-token loss masks without a GPU."""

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
    cache_dir = args.teacher_cache.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETE" or manifest["temperature"] != 2.0 or manifest["top_k"] != 64:
        raise ValueError("teacher cache contract mismatch")
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"shards": 0, "input_tokens": 0, "scored_tokens": 0})
    max_mass_error = 0.0
    min_tail = 1.0
    max_tail = 0.0
    for split in ("train", "dev"):
        for entry in manifest["entries"][split]:
            path = cache_dir / entry["file"]
            if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
                raise ValueError(f"cache hash/path mismatch: {entry['file']}")
            tensors = load_file(str(path), device="cpu")
            ids = tensors["input_ids"]
            mask = tensors["loss_mask"].bool()
            top = tensors["teacher_top_probs"]
            tail = tensors["teacher_tail_prob"]
            if (
                mask.shape != ids.shape
                or bool(mask[-1])
                or int(mask.sum()) != entry["scored_tokens"]
                or not torch.equal(tensors["position_ids"], torch.arange(ids.numel(), dtype=torch.int32))
                or not torch.all(tensors["attention_mask"] == 1)
                or top.shape != (ids.numel(), 64)
                or tail.shape != ids.shape
                or tensors["teacher_top_ids"].shape != top.shape
                or not torch.isfinite(top).all()
                or not torch.isfinite(tail).all()
                or (top < 0).any()
                or (tail < 0).any()
            ):
                raise ValueError(f"objective input mismatch: {entry['file']}")
            error = float((top.sum(-1) + tail - 1).abs().max())
            if error > 2e-5:
                raise ValueError(f"full-vocabulary probability mass mismatch: {entry['file']}")
            max_mass_error = max(max_mass_error, error)
            min_tail = min(min_tail, float(tail.min()))
            max_tail = max(max_tail, float(tail.max()))
            group = groups[f"{split}:{entry['language']}:{entry['kind']}"]
            group["shards"] += 1
            group["input_tokens"] += ids.numel()
            group["scored_tokens"] += int(mask.sum())
    report = {
        "status": "PASS",
        "teacher_cache_manifest_sha256": sha256_file(manifest_path),
        "objective": "T^2 * KL_coarse(top64_plus_tail, T=2) + 0.1 * next_token_CE",
        "mask_semantics": "loss_mask[t] scores logits[t] against input_ids[t+1]",
        "groups": dict(sorted(groups.items())),
        "max_probability_mass_error": max_mass_error,
        "tail_probability_range": [min_tail, max_tail],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
