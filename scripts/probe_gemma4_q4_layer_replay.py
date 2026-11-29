"""Fail closed unless cached Q4 layer replay matches the original capture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_layer_replay import replay_cached_layer
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rms", type=float, default=1e-4)
    parser.add_argument("--max-abs", type=float, default=1e-3)
    args = parser.parse_args()
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        args.output.exists()
        or manifest.get("status") != "COMPLETE"
        or not manifest.get("layer_replay_cached")
        or manifest.get("source_identity") != snapshot_identity(source)
        or not manifest.get("rows")
        or args.max_rms <= 0
        or args.max_abs <= 0
    ):
        raise ValueError("invalid Q4 layer replay contract")
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, args.gguf, expected_sha256=manifest["teacher_gguf_sha256"])
    layer = model.get_submodule(manifest["layer"])
    rows = []
    with torch.no_grad():
        for entry in manifest["rows"]:
            path = cache_dir / entry["file"]
            if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
                raise ValueError("cache shard identity mismatch")
            shard = load_file(str(path), device="cpu")
            prediction = replay_cached_layer(layer, shard, torch.device("cuda:0"))
            target = shard["layer_output"].to(prediction.device)
            if prediction.shape != target.shape:
                raise ValueError("layer replay shape mismatch")
            difference = (prediction.float() - target.float()).abs()
            rms = float(difference.square().mean().sqrt())
            maximum = float(difference.max())
            rows.append({"file": entry["file"], "rms": rms, "max_abs": maximum})
            print(json.dumps(rows[-1]), flush=True)
    status = (
        "PASS_REPLAY"
        if all(row["rms"] <= args.max_rms and row["max_abs"] <= args.max_abs for row in rows)
        else "FAIL_REPLAY"
    )
    result = {
        "status": status,
        "teacher_bridge": bridge,
        "cache_manifest_sha256": sha256_file(manifest_path),
        "max_rms_limit": args.max_rms,
        "max_abs_limit": args.max_abs,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if status != "PASS_REPLAY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
