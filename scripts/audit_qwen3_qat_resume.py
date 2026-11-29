"""Compare uninterrupted QAT with a genuine fresh-process checkpoint continuation."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from openternary.research.qwen_training import qat_resume_inputs, write
from openternary.services.artifacts import file_hash
from openternary.services.process import run_process

REPO = Path(__file__).resolve().parents[1]


def equal(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left, right)
        )
    if isinstance(left, dict):
        return (
            isinstance(right, dict) and left.keys() == right.keys() and all(equal(v, right[k]) for k, v in left.items())
        )
    if isinstance(left, (list, tuple)):
        return (
            isinstance(right, (list, tuple))
            and len(left) == len(right)
            and all(equal(a, b) for a, b in zip(left, right, strict=True))
        )
    return bool(left == right)


def seal_inputs(root: Path, inputs: dict) -> None:
    seal = root / "inputs.json"
    if seal.exists():
        if json.loads(seal.read_text()) != inputs:
            raise ValueError("resume audit inputs/code changed; use a fresh audit directory")
    elif any(root.iterdir()):
        raise ValueError("unsealed prior audit cannot be reused")
    else:
        write(seal, inputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "base",
        "allocation",
        "teacher",
        "data",
        "reference",
        "reference-model",
        "readiness",
        "llama-source",
        "root",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((REPO / "configs/qwen3-iq3-ternary.yaml").read_text())
    execution = yaml.safe_load((REPO / "configs/qwen3-iq3-ternary-execution.yaml").read_text())
    inputs = qat_resume_inputs(
        args.source,
        args.base,
        args.allocation,
        args.teacher,
        args.data,
        args.reference,
        args.readiness,
        args.reference_model,
        config,
        execution,
    )
    seal_inputs(args.root, inputs)
    seed = json.loads((args.allocation / "allocation.json").read_text())["seed"]
    common = [
        str(REPO / ".venv-rocm/Scripts/python.exe"),
        str(REPO / "scripts/run_qwen3_iq3_ternary.py"),
        "train",
        "--source",
        str(args.source),
        "--base",
        str(args.base),
        "--allocation",
        str(args.allocation),
        "--teacher",
        str(args.teacher),
        "--data",
        str(args.data),
        "--reference",
        str(args.reference),
        "--reference-model",
        str(args.reference_model),
        "--readiness",
        str(args.readiness),
        "--llama-source",
        str(args.llama_source),
        "--seed",
        str(seed),
    ]
    for label, updates in (("continuous", 2), ("split", 1), ("split", 2)):
        folder = args.root / label
        pointer = folder / "checkpoint.json"
        if label == "split" and updates == 1 and pointer.exists() and json.loads(pointer.read_text())["step"] > 1:
            continue
        with (args.root / f"{label}-{updates}.log").open("a", encoding="utf-8") as log:
            run_process([*common, "--root", str(folder), "--updates", str(updates)], timeout=3600, stdout=log, cwd=REPO)
    states = []
    for label in ("continuous", "split"):
        folder = args.root / label
        receipt = json.loads((folder / "checkpoint.json").read_text())
        checkpoint = folder / receipt["file"]
        if file_hash(checkpoint) != receipt["sha256"]:
            raise ValueError("resume audit checkpoint changed")
        states.append(torch.load(checkpoint, map_location="cpu", weights_only=True))
    identical = equal(*states)
    models_equal = file_hash(args.root / "continuous/hard-2.gguf") == file_hash(args.root / "split/hard-2.gguf")
    report = {
        "status": "PASS" if identical and models_equal else "FAIL_FRESH_PROCESS_RESUME",
        "checkpoint_state_exact": identical,
        "gguf_bytes_exact": models_equal,
        "inputs": inputs,
        "source_config_sha256": file_hash(args.source / "config.json"),
        "harness_sha256": file_hash(REPO / "src/openternary/research/qwen_training.py"),
        "scope": "two updates, accumulation 8, block 512, original frozen data schedule; runtime only",
    }
    if inputs != qat_resume_inputs(
        args.source,
        args.base,
        args.allocation,
        args.teacher,
        args.data,
        args.reference,
        args.readiness,
        args.reference_model,
        config,
        execution,
    ):
        raise ValueError("QAT audit inputs changed during replay")
    (args.root / "RESULT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if report["status"] != "PASS":
        raise RuntimeError("fresh-process QAT resume diverged")


if __name__ == "__main__":
    main()
