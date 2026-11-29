"""Summarize exact fresh-process and interrupted replay evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_equal": a.get("row_id", a.get("input_row")) == b.get("row_id", b.get("input_row")),
        "logits_equal": a["logits_sha256"] == b["logits_sha256"],
        "kl_equal": a["kl"] == b["kl"],
        "ce_equal": a["ce"] == b["ce"],
        "gradient_differences": sum(a["gradient_sha256"][k] != b["gradient_sha256"][k] for k in a["gradient_sha256"]),
        "post_step_differences": sum(
            a["post_step_sha256"][k] != b["post_step_sha256"][k] for k in a["post_step_sha256"]
        ),
    }


def exact(result: dict[str, Any]) -> bool:
    return bool(
        result["row_equal"]
        and result["logits_equal"]
        and result["kl_equal"]
        and result["ce_equal"]
        and result["gradient_differences"] == 0
        and result["post_step_differences"] == 0
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    one = compare(read(root / "one_step_1.json"), read(root / "one_step_2.json"))
    original = compare(read(root / "all205_step_1.json"), read(root / "all205_step_2.json"))
    soft = compare(read(root / "all205_soft_outer_1.json"), read(root / "all205_soft_outer_2.json"))
    outer = [compare(read(root / "all205_outer_1.json"), read(root / f"all205_outer_{n}.json")) for n in (2, 3)]
    continuous = [
        json.loads(line)
        for line in (root / "replay_continuous_10" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    resumed = [
        json.loads(line)
        for line in (root / "replay_split_10" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(continuous) != 10 or len(resumed) != 10:
        raise ValueError("incomplete 10-vs-5+5 replay")
    replay = [compare(a, b) for a, b in zip(continuous, resumed, strict=True)]
    if not all(a["update"] == b["update"] == i + 1 for i, (a, b) in enumerate(zip(continuous, resumed, strict=True))):
        raise ValueError("replay cursor mismatch")
    payload = {
        "status": "PASS_RUNTIME_OUTER_HARD_AND_SOFT"
        if exact(one) and exact(soft) and all(map(exact, outer + replay))
        else "BLOCKED_RUNTIME_EQUIVALENCE",
        "original_gpu_matmul": original,
        "one_target_hard": one,
        "all205_outer_hard_repeats": outer,
        "all205_outer_soft": soft,
        "ten_vs_five_plus_five": replay,
        "hard_replay_nonpad_tokens": sum(row["nonpad_tokens"] for row in continuous),
        "hard_replay_max_vram_bytes": max(row["peak_vram_bytes"] for row in continuous + resumed),
        "hard_replay_update_seconds": [row["update_seconds"] for row in continuous],
        "limits": "This verifies the fixed outer-product recipe only; quality and all-205 artifact are separate gates.",
    }
    output = root / "RUNTIME_CONTRACT_REPORT.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "original_gpu_matmul": original,
                "hard_replay_nonpad_tokens": payload["hard_replay_nonpad_tokens"],
            }
        )
    )


if __name__ == "__main__":
    main()
