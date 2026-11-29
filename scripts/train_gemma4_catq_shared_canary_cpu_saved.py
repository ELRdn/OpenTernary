"""Run the separately registered CPU saved-activation canary recipe."""

import argparse
import json
from pathlib import Path

from openternary.research.catq_saved_activation_offload import run_with_cpu_saved

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    run_with_cpu_saved(
        spec=json.loads(args.spec.read_text(encoding="utf-8")),
        arm=args.arm,
        output=args.output,
        reference=args.reference,
    )
