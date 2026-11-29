"""Compare independent ten-update and fresh-process five-plus-five states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openternary.research.global_ternary.contracts import sha256_file


def state_at(root: Path) -> dict:
    pointer = json.loads((root / "checkpoint_latest.json").read_text(encoding="utf-8"))
    path = root / pointer["file"]
    if sha256_file(path) != pointer["sha256"] or pointer["cursor"] != 10:
        raise ValueError("replay checkpoint invalid")
    return torch.load(path, map_location="cpu", weights_only=True)


def tensors_equal(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return bool(torch.equal(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(tensors_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(tensors_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    left, right = state_at(args.continuous), state_at(args.split)
    if left["identity"] != right["identity"] or left["cursor"] != right["cursor"]:
        raise ValueError("replay identity mismatch")
    progress_left, progress_right = left["progress"], right["progress"]
    compared = ("nonpad_tokens", "response_loss_active_tokens", "complete_teacher_answer",
                "loss", "response_kl", "response_ce", "replay_kl", "replay_ce",
                "adapter_nonzero_gradient_tensors", "gradient_norm_sum", "initial_logits_sha256")
    rows_equal = len(progress_left["updates"]) == len(progress_right["updates"]) == 10 and all(
        all(a[key] == b[key] for key in compared)
        for a, b in zip(progress_left["updates"], progress_right["updates"], strict=True)
    )
    result = {
        "status": "PASS_EXACT_REPLAY" if all((
            rows_equal,
            tensors_equal(left["parameters"], right["parameters"]),
            tensors_equal(left["optimizer"], right["optimizer"]),
            tensors_equal(left["torch_rng"], right["torch_rng"]),
            tensors_equal(left["cuda_rng"], right["cuda_rng"]),
            tensors_equal(left["python_rng"], right["python_rng"]),
        )) else "FAIL_REPLAY",
        "arm": left["identity"]["arm"], "cursor": 10,
        "rows_equal": rows_equal,
        "parameters_equal": tensors_equal(left["parameters"], right["parameters"]),
        "optimizer_equal": tensors_equal(left["optimizer"], right["optimizer"]),
        "rng_equal": all((tensors_equal(left[key], right[key]) for key in ("torch_rng", "cuda_rng", "python_rng"))),
        "time_and_allocator_samples_excluded": True,
        "continuous_checkpoint_sha256": json.loads((args.continuous / "checkpoint_latest.json").read_text())["sha256"],
        "split_checkpoint_sha256": json.loads((args.split / "checkpoint_latest.json").read_text())["sha256"],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if result["status"] != "PASS_EXACT_REPLAY":
        raise ValueError("runtime replay mismatch")


if __name__ == "__main__":
    main()
