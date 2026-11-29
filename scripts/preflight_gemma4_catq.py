"""Create a bounded, immutable-identity run record without opening final test."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch

from openternary.research.catq_no_rotation import RECIPE_VERSION
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--old-run", type=Path, required=True)
    args = parser.parse_args()
    run_dir, source, manifest, old = (
        args.run_dir.resolve(),
        args.source.resolve(),
        args.manifest.resolve(),
        args.old_run.resolve(),
    )
    if run_dir.exists():
        raise FileExistsError(run_dir)
    names = canonical_target_names(manifest, source)
    status = json.loads((old / "final_test_status.json").read_text(encoding="utf-8"))
    if status["status"] != "SEALED_NOT_OPENED" or status["access_count"] != 0:
        raise ValueError("final test seal changed")
    marker = old / "rank8_pilot_42_offload_resume" / "STOP_AT_CHECKPOINT"
    if not marker.is_file():
        raise ValueError("old training stop marker missing")
    data = old / "data_v2" / "global_data.json"
    teacher = old / "teacher_cache_v2_full" / "manifest.json"
    needed = (
        "src/openternary/research/catq_no_rotation.py",
        "src/openternary/research/catq_artifacts.py",
        "scripts/preflight_gemma4_catq.py",
        "scripts/probe_gemma4_catq_runtime.py",
        "tests/test_catq_no_rotation.py",
    )
    files = {path: sha256_file(Path(path)) for path in needed}
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"])
    gpu_free, gpu_total = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage(run_dir.parent)
    payload: dict[str, Any] = {
        "status": "PREFLIGHT_COMPLETE_NOT_RUNTIME_VERIFIED",
        "created_utc": datetime.now(UTC).isoformat(),
        "recipe": RECIPE_VERSION,
        "recipe_source": "independent CAT-Q-inspired Gemma adaptation",
        "source_identity": snapshot_identity(source),
        "canonical_target_count": len(names),
        "canonical_target_names": names,
        "canonical_manifest_sha256": sha256_file(manifest),
        "rotation_applied": False,
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "implementation_sha256": files,
        "data_sha256": sha256_file(data),
        "teacher_cache_manifest_sha256": sha256_file(teacher),
        "data_status": "existing audited train/dev only; sealed final test not read",
        "old_run_status": "BLOCKED_RUNTIME_EQUIVALENCE",
        "old_stop_marker_sha256": sha256_file(marker),
        "final_test_status_sha256": sha256_file(old / "final_test_status.json"),
        "final_test_access_count": 0,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_free_bytes": gpu_free,
            "gpu_total_bytes": gpu_total,
            "ram_available_bytes": psutil.virtual_memory().available,
            "disk_free_bytes": disk.free,
        },
        "software": {"torch": torch.__version__, "hip": torch.version.hip},
        "limits": {
            "gpu_hours_per_phase": 24,
            "active_artifact_gib": 120,
            "pilot_nonpad_tokens": 2**20,
            "campaign_nonpad_tokens": 2**23,
            "initial_canary_updates_per_arm": 8,
            "stop_fraction_without_gate": 0.8,
        },
        "acceptance": {
            "english_ppl_ratio_max": 1.02,
            "japanese_ppl_ratio_max": 1.02,
            "instruction_drop_points_max": 2,
            "collapse_count": 0,
            "composite_strictly_positive": True,
        },
    }
    run_dir.mkdir(parents=False)
    (run_dir / "RUN_MANIFEST.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"run_dir": str(run_dir), "status": payload["status"], "targets": len(names), "gpu_free_bytes": gpu_free}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
