"""Run bounded CAT-Q factor training with VRAM cap and atomic checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openternary.research.catq_joint_runner import run_joint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--initial-trainables", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--stop-after", type=int, required=True)
    parser.add_argument("--loss-mode", choices=("coarse", "full"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace-hashes", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_joint(
                source=args.source,
                manifest=args.manifest,
                teacher_cache=args.teacher_cache,
                initial_trainables=args.initial_trainables,
                root=args.run_dir,
                updates=args.updates,
                stop_after=args.stop_after,
                loss_mode=args.loss_mode,
                resume=args.resume,
                trace_hashes=args.trace_hashes,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
