"""Raise protected tensors to Q6_K by train-only activation-weighted gain per byte."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from openternary.research.qwen_budget import choose_upgrades
from openternary.research.qwen_ternary import copy_gguf, export_snapshots, projection_names
from openternary.research.qwen_training import calibration_key, source_weights, write
from openternary.services.artifacts import file_hash


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--q6", type=Path, required=True)
    parser.add_argument("--hessians", type=Path, required=True)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.root.exists():
        raise ValueError("fresh protection directory required")
    args.root.mkdir(parents=True)
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    import gguf

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((args.allocation / "allocation.json").read_text())
    if file_hash(args.base) != plan["base_sha256"]:
        raise ValueError("source base changed")
    original = {t.name: t for t in gguf.GGUFReader(args.base).tensors}
    higher = {t.name: t for t in gguf.GGUFReader(args.q6).tensors}
    shards = source_weights(args.source)
    candidates = []
    config = json.loads((args.source / "config.json").read_text())
    with safe_open(args.hessians, framework="pt", device="cpu") as statistics:
        for module, name in projection_names(config["num_hidden_layers"]).items():
            if name in plan["selected"] or original[name].tensor_type == gguf.GGMLQuantizationType.Q6_K:
                continue
            if (
                higher[name].tensor_type != gguf.GGMLQuantizationType.Q6_K
                or original[name].shape.tolist() != higher[name].shape.tolist()
            ):
                raise ValueError("Q6 type/shape mismatch")
            cost = higher[name].data.nbytes - original[name].data.nbytes
            if cost <= 0:
                continue
            with safe_open(shards[module + ".weight"], framework="pt", device="cpu") as source:
                weight = source.get_tensor(module + ".weight").float().cuda()
            h = statistics.get_tensor(calibration_key(module)).cuda()
            before = (
                weight
                - torch.from_numpy(gguf.dequantize(original[name].data, original[name].tensor_type).copy()).cuda()
            )
            after = (
                weight - torch.from_numpy(gguf.dequantize(higher[name].data, higher[name].tensor_type).copy()).cuda()
            )
            energy = float(((weight @ h) * weight).sum())
            gain = float(((before @ h) * before).sum() - ((after @ h) * after).sum()) / max(energy, 1e-30)
            candidates.append({"name": name, "bytes": cost, "gain": max(0.0, gain)})
    initial = args.allocation / "initial.gguf"
    selected = choose_upgrades(candidates, plan["max_bytes"] - initial.stat().st_size - 131072)
    base = args.root / "protected-base.gguf"
    audit = copy_gguf(args.base, base, {name: (higher[name].data, higher[name].tensor_type) for name in selected})
    snapshots = {name: load_file(str(args.allocation / (name + ".safetensors"))) for name in plan["selected"]}
    result = export_snapshots(base, args.root / "initial.gguf", snapshots)
    if result["file_bytes"] > plan["max_bytes"]:
        raise ValueError("protection upgrade exceeded actual byte budget")
    updated = {
        **plan,
        "base_sha256": file_hash(base),
        "protected_upgrades": selected,
        "protection_scores": candidates,
        "parent_allocation_sha256": file_hash(args.allocation / "allocation.json"),
        "q6_sha256": file_hash(args.q6),
        "fitted_artifact_directory": str(args.allocation.resolve()),
    }
    write(args.root / "allocation.json", updated)
    write(args.root / "protection-audit.json", {"base": audit, "candidate": result})
    print(json.dumps({"upgrades": len(selected), "bytes": result["file_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
