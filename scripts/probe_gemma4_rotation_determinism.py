"""Compare small rotation kernels on a captured canonical projection input."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from openternary.quant.rotation import hadamard_last_dim


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grad", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tensors = load_file(str(args.fixture), device="cpu")
    values = tensors["input"].to("cuda:0").float()
    if args.grad:
        values.requires_grad_(True)
    rotation = tensors["rotation"].to("cuda:0").float()
    hadamard = hadamard_last_dim(values, 128)
    blocks = hadamard.reshape(-1, 128)
    fp32 = (blocks @ rotation).reshape(values.shape)
    fp64 = (blocks.double() @ rotation.double()).float().reshape(values.shape)
    sums = []
    for chunk in blocks.split(256):
        sums.append((chunk.unsqueeze(-1) * rotation.unsqueeze(0)).sum(dim=-2))
    reduced = torch.cat(sums, dim=0).reshape(values.shape)
    result = {
        "grad": args.grad,
        "input_requires_grad": values.requires_grad,
        "input_sha256": digest(values),
        "rotation_sha256": digest(rotation),
        "hadamard_sha256": digest(hadamard),
        "fp32_sha256": digest(fp32),
        "fp64_sha256": digest(fp64),
        "broadcast_sum_sha256": digest(reduced),
        "fp32_vs_fp64_max_abs": float((fp32 - fp64).detach().abs().max()),
        "broadcast_vs_fp64_max_abs": float((reduced - fp64).detach().abs().max()),
    }
    if args.grad:
        for name, output in (("fp32", fp32), ("fp64", fp64), ("broadcast_sum", reduced)):
            gradient = torch.autograd.grad(output.square().mean(), values, retain_graph=True)[0]
            result[name + "_input_grad_sha256"] = digest(gradient)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
