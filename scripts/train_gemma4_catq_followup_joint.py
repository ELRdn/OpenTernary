"""Run a hash-registered follow-up training job."""

import argparse
import json
from pathlib import Path

from openternary.research.catq_followup_joint import run_followup_joint

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    job = json.loads(args.job.read_text(encoding="utf-8"))
    run_followup_joint(
        source=Path(spec["source"]),
        manifest=Path(spec["canonical_manifest"]),
        teacher_cache=Path(job["teacher_cache"]),
        initial_trainables=Path(job["initial"]),
        root=Path(job["root"]),
        updates=len(job["row_order"]),
        stop_after=args.stop_after or len(job["row_order"]),
        loss_mode="full",
        resume=args.resume,
        trace_hashes=job.get("trace_hashes", False),
        seed=job["seed"],
        row_order=job["row_order"],
        spec=spec,
    )
