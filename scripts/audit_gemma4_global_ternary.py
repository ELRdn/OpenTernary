"""Create a new, immutable-input preflight for one local Gemma 4 campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import psutil
import torch
import transformers

from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def write_new_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    source, manifest, run_dir = args.source.resolve(), args.manifest.resolve(), args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(run_dir)
    names = canonical_target_names(manifest, source)
    entries = json.loads(manifest.read_text(encoding="utf-8"))["rotations"]
    missing = [name for name in names if not Path(entries[name]["file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing rotation files: {len(missing)}")
    active = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            command = " ".join(process.info["cmdline"] or [])
            if "audit_gemma4_global_ternary.py" in command:
                continue  # Windows venv launcher may retain a second Python process.
            if (
                process.pid != psutil.Process().pid
                and process.info["name"] == "python.exe"
                and ("OpenTernary" in command or "gemma4" in command)
            ):
                active.append(process.pid)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    if active:
        raise RuntimeError(f"another OpenTernary Python worker is active: {active}")
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is unavailable")
    free_vram, total_vram = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(run_dir.parent)
    if disk.free < 120 * 1024**3:
        raise RuntimeError("run drive has less than the 120-GiB active-artifact envelope")
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"])
    status = git("status", "--porcelain=v1").splitlines()
    preflight = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "PASS",
        "source": str(source),
        "source_identity": snapshot_identity(source),
        "canonical_manifest": str(manifest),
        "canonical_manifest_sha256": sha256_file(manifest),
        "canonical_target_count": len(names),
        "canonical_target_names": names,
        "rotation_files_present": len(names) - len(missing),
        "git_head": git("rev-parse", "HEAD"),
        "git_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "git_status": status,
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_bytes": total_vram,
        "gpu_free_bytes": free_vram,
        "run_drive_free_bytes": disk.free,
        "active_python_worker_pids": active,
    }
    plan = {
        "contract_version": "R1-GLOBAL-T3-v1",
        "source": str(source),
        "manifest_sha256": preflight["canonical_manifest_sha256"],
        "git_head": preflight["git_head"],
        "rotation_seed": 42,
        "training_seeds": [42, 43, 44],
        "group_size": 128,
        "attention": "eager",
        "dtype": "bfloat16",
        "arms": ["scale_only_global_control", "ternary_lrqat_rank8", "ternary_lrqat_rank16_conditional"],
        "smoke_update_limit": 8,
        "pilot_nonpad_token_budget": 2**20,
        "campaign_nonpad_token_budget": 2**23,
        "gpu_hours_per_phase": 24,
        "active_artifact_bytes_limit": 120 * 1024**3,
        "stop_fraction_without_intermediate_gate": 0.8,
        "final_test_status": "SEALED",
    }
    run_dir.mkdir(parents=False)
    write_new_json(run_dir / "preflight.json", preflight)
    write_new_json(run_dir / "frozen_plan.json", plan)
    print(json.dumps({"status": "PASS", "run_dir": str(run_dir), "targets": len(names)}), flush=True)


if __name__ == "__main__":
    main()
