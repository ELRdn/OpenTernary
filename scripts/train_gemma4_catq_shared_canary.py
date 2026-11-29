"""Run one registered shared K/V ablation arm."""

import argparse
import json
from pathlib import Path

from openternary.research.catq_shared_canary import run_canary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_canary(spec=json.loads(args.spec.read_text(encoding="utf-8")), arm=args.arm, output=args.output)
