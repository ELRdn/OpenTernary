"""Build the registered train-only paired context ablation cache."""

import argparse
import json
from pathlib import Path

from openternary.research.catq_completion_data import build_completion_pair

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_completion_pair(spec=json.loads(args.spec.read_text(encoding="utf-8")), root=args.output)))
