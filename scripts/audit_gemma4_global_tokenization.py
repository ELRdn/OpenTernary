"""Check every frozen train/dev record before expensive teacher caching."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from openternary.adapters.runtime import load_processor
from openternary.config.loader import load_config
from openternary.research.global_ternary.data import token_windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(args.source.resolve()), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(cfg, args.source.resolve())
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failures = []
    for split in ("train", "dev"):
        for row in data[split]:
            key = f"{split}:{row['language']}:{row['kind']}"
            try:
                windows = token_windows(
                    row,
                    processor,
                    length=args.seq_len,
                    max_windows=1 if row["language"] == "en" and row["kind"] == "text" else 2,
                )
                if not windows:
                    raise ValueError("no token window")
                counts[key]["documents"] += 1
                counts[key]["windows"] += len(windows)
                counts[key]["input_tokens"] += sum(window["input_ids"].numel() for window in windows)
                counts[key]["scored_tokens"] += sum(int(window["loss_mask"].sum()) for window in windows)
            except ValueError as exc:
                failures.append({"id": row.get("id", row["document_id"]), "reason": str(exc)})
    report = {
        "status": "PASS" if not failures else "FAIL",
        "seq_len": args.seq_len,
        "groups": {key: dict(value) for key, value in counts.items()},
        "failures": failures,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": report["status"], "failure_count": len(failures), "groups": report["groups"]}), flush=True
    )
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
