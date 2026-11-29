"""Export no-quant rotation identity and packed single-projection runtime canaries."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.quant.rotation import fixed_signs_for_module, signed_hadamard_last_dim
from openternary.research.qwen_ternary import copy_gguf, export_snapshots, signs_hex, weighted_fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    import gguf

    torch.set_num_threads(4)
    name, hf = "blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"
    weight = None
    for shard in sorted(args.source.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            names = tensors.keys()
            if hf in names:
                weight = tensors.get_tensor(hf).float()
                break
    if weight is None:
        raise ValueError("source projection not found")
    signs = fixed_signs_for_module(hf, weight.shape[-1], 42, torch.device("cpu"))
    rotated = signed_hadamard_last_dim(weight, 128, signs)
    reports = {}
    for label, values, metadata in (
        ("noquant-unrotated", weight, {}),
        ("noquant-rotated", rotated, {f"openternary.rotation.{name}": signs_hex(signs)}),
    ):
        reports[label] = copy_gguf(
            args.base,
            args.root / f"{label}.gguf",
            {name: (values.numpy(), gguf.GGMLQuantizationType.F32)},
            metadata=metadata,
        )
    codes, scales = weighted_fit(rotated, torch.ones(weight.shape[-1]))
    reports["packed-canary"] = export_snapshots(
        args.base, args.root / "packed-canary.gguf", {name: {"codes": codes, "scales": scales.half(), "signs": signs}}
    )
    (args.root / "canary-export-audit.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
