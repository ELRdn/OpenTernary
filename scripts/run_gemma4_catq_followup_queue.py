"""Sequential bounded local jobs; never manage another application's processes."""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    root = args.spec.parent
    state_path = args.jobs.with_suffix(".status.json")
    if state_path.exists():
        raise FileExistsError(state_path)
    statuses = []
    for job in jobs:
        active = sum(
            p.stat().st_size for base in (root, Path(spec["parent_run"])) for p in base.rglob("*") if p.is_file()
        )
        if active + job.get("reserve_bytes", 2 * 2**30) > spec["limits"]["stop_active_bytes"]:
            raise RuntimeError("cumulative disk stop; preserve all existing artifacts")
        deadline = datetime.datetime.fromisoformat(spec["limits"]["hard_deadline_utc"]).timestamp()
        if time.time() > deadline:
            raise TimeoutError("cumulative phase deadline")
        log_path = root / (job["name"] + ".log")
        if log_path.exists():
            raise FileExistsError(log_path)
        row = {
            "name": job["name"],
            "status": "RUNNING",
            "command": job["args"],
            "started": datetime.datetime.now(datetime.UTC).isoformat(),
            "active_bytes": active,
        }
        statuses.append(row)
        state_path.write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")
        with log_path.open("w", encoding="utf-8") as log:
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "PYTHONUNBUFFERED": "1",
            }
            process = subprocess.Popen([sys.executable, *job["args"]], stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                code = process.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=30)
                raise
        row.update(
            status="COMPLETE" if code == 0 else "FAILED",
            returncode=code,
            finished=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        state_path.write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(row), flush=True)
        if code:
            raise RuntimeError(f"follow-up job failed: {job['name']}; see {log_path}")


if __name__ == "__main__":
    main()
