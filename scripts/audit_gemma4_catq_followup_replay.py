"""Fail closed before bounded follow-up training unless all replay traces agree."""
import argparse
import json
from pathlib import Path

from openternary.research.catq_joint_runner import atomic_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    left = json.loads((args.root / "order_replay_continuous/progress.json").read_text())
    right = json.loads((args.root / "order_replay_split/progress.json").read_text())
    mismatches = []
    if len(left["updates"]) != 10 or len(right["updates"]) != 10:
        raise ValueError("both replay paths must finish ten updates")
    keys = ("row_id", "shard_sha256", "logits_sha256", "gradient_sha256", "post_step_sha256", "loss", "kl", "ce")
    for index, (a, b) in enumerate(zip(left["updates"], right["updates"], strict=True), 1):
        for key in keys:
            if a[key] != b[key]:
                mismatches.append({"update": index, "key": key})
    if left["trainables_sha256"] != right["trainables_sha256"]:
        mismatches.append({"key": "final_trainables"})
    report = {"status": "PASS_EXACT_REPLAY" if not mismatches else "BLOCKED_RUNTIME_EQUIVALENCE",
              "mismatches": mismatches, "updates": 10, "trained_tensor_count": len(left["updates"][0]["gradient_sha256"]),
              "training_seed": 43, "scope": "new finite-checked hard factor joint runner, shuffled data, non-reentrant checkpointing",
              "final_trainables_sha256": left["trainables_sha256"]}
    atomic_json(args.root / "FOLLOWUP_RUNTIME_REPORT.json", report)
    print(json.dumps(report), flush=True)
    if mismatches:
        raise ValueError("new runtime replay mismatch; longer training is blocked")


if __name__ == "__main__":
    main()
