"""Evaluate only the registered, already-opened follow-up splits."""

import argparse
import json
from pathlib import Path

from openternary.research.catq_followup_eval import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--dataset", choices=("dev", "v4", "v5"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    evaluate(
        spec=json.loads(args.spec.read_text(encoding="utf-8")),
        dataset=args.dataset,
        output=args.output,
        bundle=args.bundle,
        baseline=args.baseline,
    )
