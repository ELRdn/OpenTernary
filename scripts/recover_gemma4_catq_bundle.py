"""Recover a completed CAT-Q checkpoint without retaining a full GPU model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openternary.research.catq_recovery import recover_hard_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--completed-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    report = recover_hard_bundle(
        source=args.source, canonical_manifest=args.manifest, completed_run=args.completed_run, output=args.output
    )
    temporary = args.report.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps({key: value for key, value in report.items() if key != "prior_partial_exact_matches"}), flush=True)


if __name__ == "__main__":
    main()
