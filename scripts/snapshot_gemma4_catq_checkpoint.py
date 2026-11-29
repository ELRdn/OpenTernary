"""Make a hard-export input from a committed intermediate joint checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openternary.research.catq_recovery import snapshot_joint_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--initial-trainables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            snapshot_joint_checkpoint(run=args.run_dir, initial_trainables=args.initial_trainables, output=args.output)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
