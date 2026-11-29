"""Verify all 205 no-rotation wrappers preserve BF16 Gemma logits exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from probe_gemma4_catq_runtime import digest
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_no_rotation import install_catq_targets
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source, manifest, cache = args.source.resolve(), args.manifest.resolve(), args.teacher_cache.resolve()
    names = canonical_target_names(manifest, source)
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if cache_manifest["source_identity"] != snapshot_identity(source):
        raise ValueError("teacher cache identity mismatch")
    entry = cache_manifest["entries"]["train"][0]
    shard = cache / entry["file"]
    if sha256_file(shard) != entry["sha256"]:
        raise ValueError("teacher shard hash mismatch")
    tensors = load_file(str(shard), device="cpu")
    ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
    attention = tensors["attention_mask"].long().unsqueeze(0).to("cuda:0")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    with torch.no_grad():
        baseline = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    modules = install_catq_targets(model, names, rank=0, seed=42)
    for module in modules.values():
        module.quant_enabled = False
    model.eval()
    with torch.no_grad():
        wrapped = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    exact = torch.equal(baseline, wrapped)
    report = {
        "status": "PASS_NOQUANT_EXACT" if exact else "FAIL_NOQUANT_IDENTITY",
        "target_count": len(modules),
        "source_identity": snapshot_identity(source),
        "canonical_manifest_sha256": sha256_file(manifest),
        "baseline_logits_sha256": digest(baseline),
        "wrapped_logits_sha256": digest(wrapped),
        "different_elements": int((baseline != wrapped).sum().item()),
        "max_abs_delta": float((baseline.float() - wrapped.float()).abs().max().item()),
        "row_id": entry["row_id"],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    if not exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
