"""Check actual >=50%-projection QAT, CPU optimizer, hard export and exact resume."""

import argparse
import json
import os
import sys
from pathlib import Path

# Keep the runtime gate on the same deterministic GEMM path as long QAT.
os.environ["TORCH_BLAS_PREFER_CUBLASLT"] = "0"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"

import torch
import yaml
from safetensors.torch import load_file

from openternary.research.global_ternary.math import coarse_kl
from openternary.services.artifacts import file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("fresh preflight output required")
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    from openternary.research.qwen_training import CpuAdamW, build_student, student_logits

    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path("configs/qwen3-iq3-ternary.yaml").read_text())["qat"]
    plan = json.loads((args.allocation / "allocation.json").read_text())
    model, layers = build_student(args.source, args.base, args.allocation, seed=plan["seed"])
    artifacts = Path(plan.get("fitted_artifact_directory", args.allocation))
    for name, layer in layers.items():
        expected = load_file(str(artifacts / (name + ".safetensors")))
        actual = layer.hard_snapshot()
        if not torch.equal(actual["codes"], expected["codes"]) or not torch.equal(actual["scales"], expected["scales"]):
            raise ValueError("QAT initialization changed fitted hard codes/scales")
    optimizer = CpuAdamW(layers, cfg["weight_lr"], cfg["scale_lr"])
    sample = load_file(str(args.sample), device="cuda")
    ids = sample["ids"]

    def update() -> float:
        logits = student_logits(model, ids, cfg["sequence_length"])
        kl = coarse_kl(
            logits, sample["indices"].long(), sample["probabilities"], sample["tail"], temperature=cfg["temperature"]
        )
        nll = torch.nn.functional.cross_entropy(logits, ids[1:])
        loss = kl + cfg["causal_nll_weight"] * nll
        loss.backward()
        optimizer.step(cfg["grad_clip"])
        return float(loss.detach())

    losses = [update()]
    checkpoint = args.output.with_suffix(".checkpoint.pt")
    torch.save(
        {"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state()},
        checkpoint,
    )
    losses.append(update())
    expected_masters = [p.detach().clone() for p in optimizer.cpu]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["gpu_rng"])
    replay = update()
    exact = losses[1] == replay and all(torch.equal(a, b) for a, b in zip(expected_masters, optimizer.cpu, strict=True))
    report = {
        "status": "PASS" if exact else "FAIL_RESUME",
        "losses": losses,
        "replay_loss": replay,
        "trainable_projections": len(layers),
        "trainable_parameters": sum(p.numel() for p in optimizer.gpu),
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
        "resume_exact": exact,
        "sample_sha256": file_hash(args.sample),
        "allocation_sha256": file_hash(args.allocation / "allocation.json"),
        "scope": "runtime and optimizer test only; not QAT quality acceptance",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not exact:
        raise RuntimeError("full selected-projection checkpoint replay failed")


if __name__ == "__main__":
    main()
