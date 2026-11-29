"""Single-worker, resumable response-repair v2 campaign through fixed dev."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def occupied_bytes(roots: list[Path]) -> int:
    return sum(item.stat().st_size for root in roots for item in root.rglob("*") if item.is_file())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    root, repo = Path(cfg["run"]), Path(cfg["repo"])
    python = Path(cfg["python"])
    ledger = read_json(root / "RESOURCE_LEDGER.json")
    amendment = read_json(root / "PLAN_AMENDMENT.json")
    schedule = read_json(root / "SCHEDULE.json")
    if (not amendment["explicit_user_approval_recorded"] or schedule["r1"]["updates"] != 512
            or amendment["max_student_nonpad_per_arm"] < schedule["r1"]["student_nonpad_tokens"]
            or ledger["gpu_workers"] != 1 or ledger["final_test_access_count"] != 0):
        raise ValueError("v2 campaign contract changed")
    old_roots = [Path(p) for p in cfg["old_active_runs"]]
    deadline = datetime.fromisoformat(ledger["quality_stop_deadline_utc"].replace("Z", "+00:00"))
    logs = root / "logs"
    logs.mkdir(exist_ok=True)

    def guard(reserve_seconds: float = 0) -> None:
        if datetime.now(UTC).timestamp() + reserve_seconds >= deadline.timestamp():
            raise TimeoutError("new phase 80% quality stop with evaluation reserve")
        if occupied_bytes([*old_roots, root]) >= 160 * 1024**3:
            raise RuntimeError("artifact 160 GiB quality stop")
        if shutil.disk_usage(root).free < 16 * 1024**3:
            raise RuntimeError("E: free space safety floor")

    def invoke(label: str, script: str, arguments: list[str], *, reserve_seconds: float = 0) -> None:
        guard(reserve_seconds)
        command = [str(python), "-u", str(repo / "scripts" / script), *arguments]
        print(json.dumps({"stage": label, "started_utc": datetime.now(UTC).isoformat()}), flush=True)
        started = time.monotonic()
        with (logs / f"{label}.log").open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT,
                                       check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"{label} exited {completed.returncode}; inspect {logs / (label + '.log')}")
        print(json.dumps({"stage": label, "elapsed_seconds": time.monotonic() - started}), flush=True)

    train_common = [
        "--source", cfg["source"], "--manifest", cfg["manifest"],
        "--initial-trainables", cfg["initial_trainables"],
        "--initial-bundle-manifest", cfg["initial_bundle_manifest"],
        "--cache", cfg["cache"], "--split", cfg["split"],
        "--responses", cfg["responses"], "--schedule", str(root / "SCHEDULE.json"),
    ]
    source_common = ["--source", cfg["source"], "--manifest", cfg["manifest"]]
    try:
        for milestone in (128, 256, 512):
            for arm in ("R1-F", "R1-U"):
                arm_root = root / arm
                pointer = arm_root / "checkpoint_latest.json"
                cursor = read_json(pointer)["cursor"] if pointer.exists() else 0
                if cursor > milestone:
                    continue
                if cursor < milestone:
                    # Endpoint reserve covers recovery, held, the two fresh dev reads, and I/O.
                    per_update = cfg["measured_seconds_per_update"][arm]
                    guard((milestone - cursor) * per_update * 1.2 + 3600)
                    invoke(
                        f"{arm}-train-to-{milestone}", "train_gemma4_response_repair_v2.py",
                        [*train_common, "--root", str(arm_root), "--arm", arm,
                         "--max-this-call", str(milestone - cursor),
                         "--deadline-utc", ledger["quality_stop_deadline_utc"]],
                    )
                progress = read_json(arm_root / "progress.json")
                if len(progress["updates"]) != milestone:
                    raise ValueError(f"{arm} did not reach milestone {milestone}")
                if milestone < 512:
                    snapshot = root / f"{arm}-snapshot-{milestone}"
                    if not snapshot.exists():
                        invoke(f"{arm}-snapshot-{milestone}", "snapshot_gemma4_catq_checkpoint.py", [
                            "--run-dir", str(arm_root), "--initial-trainables", cfg["initial_trainables"],
                            "--output", str(snapshot),
                        ])
                    export_input = snapshot
                else:
                    export_input = arm_root
                bundle = root / f"{arm}-bundle-{milestone}"
                if not bundle.exists():
                    invoke(f"{arm}-export-{milestone}", "recover_gemma4_catq_bundle.py", [
                        *source_common, "--completed-run", str(export_input),
                        "--output", str(bundle),
                        "--report", str(root / f"{arm}-export-{milestone}.json"),
                    ])
                held = root / f"{arm}-HELD-{milestone}.json"
                if not held.exists():
                    invoke(f"{arm}-held-{milestone}", "evaluate_gemma4_response_repair_held.py", [
                        *source_common, "--split", cfg["split"], "--responses", cfg["responses"],
                        "--bundle", str(bundle), "--output", str(held),
                        "--limit", "128" if milestone == 512 else "32",
                    ])
            write_json(root / f"MILESTONE_{milestone}.json", {
                "status": "COMPLETE", "milestone": milestone,
                "utc": datetime.now(UTC).isoformat(),
                "artifact_bytes": occupied_bytes([*old_roots, root]),
            })

        held = {arm: read_json(root / f"{arm}-HELD-512.json") for arm in ("R1-F", "R1-U")}
        def rank(arm: str) -> tuple[int, int, int, str]:
            item = held[arm]
            return (item["student_human_raw_exact"], item["teacher_token_agreement"],
                    -item["student_cap_reached"], arm)
        winner = max(held, key=rank)
        selection = root / "PAIRED_ARM_RESULTS.json"
        write_json(selection, {
            "status": "HELD_SELECTION_FROZEN_BEFORE_FORMAL_DEV",
            "rule": "max human raw exact, then teacher token agreement, then fewer 64-token caps, then arm name",
            "winner": winner,
            "parent_held": {k: v for k, v in read_json(root / "HELD_PARENT_CORRECTED.json").items()
                            if k != "cases"},
            "held": {arm: {k: v for k, v in item.items() if k != "cases"} for arm, item in held.items()},
            "final_test_access_count": 0,
        })
        selected = root / f"{winner}-bundle-512"
        independent = root / f"{winner}-bundle-512-independent"
        if not independent.exists():
            invoke("selected-independent-export", "recover_gemma4_catq_bundle.py", [
                *source_common, "--completed-run", str(root / winner),
                "--output", str(independent), "--report", str(root / "INDEPENDENT_EXPORT.json"),
            ])
        from openternary.research.global_ternary.contracts import sha256_file
        if sha256_file(selected / "manifest.json") != sha256_file(independent / "manifest.json"):
            raise ValueError("independent export manifest hash mismatch")
        for repeat in (1, 2):
            output = root / f"SELECTED_DEV_FRESH_{repeat}.json"
            if not output.exists():
                invoke(f"selected-dev-fresh-{repeat}", "evaluate_gemma4_catq_bundle.py", [
                    "--source", cfg["source"], "--canonical-manifest", cfg["manifest"],
                    "--bundle", str(selected), "--data", cfg["dev_data"],
                    "--baseline-report", cfg["dev_baseline"], "--output", str(output),
                ])
        first, second = (read_json(root / f"SELECTED_DEV_FRESH_{i}.json") for i in (1, 2))
        if first["quality"]["summary"] != second["quality"]["summary"]:
            raise ValueError("fresh dev summaries differ")
        write_json(root / "ARTIFACT_AND_QUALITY.json", {
            "status": first["status"], "selected_arm": winner,
            "bundle_manifest_sha256": sha256_file(selected / "manifest.json"),
            "independent_export_same_manifest": True,
            "fresh_summaries_equal": True, "quality_summary": first["quality"]["summary"],
            "quality_gate": first["quality_gate"], "final_test_access_count": 0,
        })
        print(json.dumps({"status": "CAMPAIGN_ENDPOINT_COMPLETE", "winner": winner,
                          "quality": first["status"]}), flush=True)
    except Exception as error:
        write_json(root / "WORKER_FAILURE.json", {
            "status": "STOPPED", "error_type": type(error).__name__,
            "error": str(error), "traceback": traceback.format_exc(),
            "utc": datetime.now(UTC).isoformat(), "final_test_access_count": 0,
        })
        raise


if __name__ == "__main__":
    main()
