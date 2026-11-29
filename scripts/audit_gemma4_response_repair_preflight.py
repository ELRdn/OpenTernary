"""Read-only evidence audit for the bounded Gemma 4 response repair campaign.

This script never opens the sealed final data or loads model weights on GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stop_reason(ids: list[int], stops: set[int], cap: int = 64) -> tuple[str, int | None]:
    if not ids:
        return "empty", None
    if ids[-1] in stops:
        return "actual_stop_token", ids[-1]
    if len(ids) >= cap:
        return "max_token_cap", None
    return "other", None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--followup", type=Path, required=True)
    parser.add_argument("--global-run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    now = datetime.now(timezone.utc).isoformat()
    pilot = args.parent / "fullkl_factor_pilot_42"
    pointer = read_json(pilot / "checkpoint_latest.json")
    checkpoint = pilot / pointer["file"]
    bundle = pilot / "hard_bundle_001024" / "manifest.json"
    candidate = read_json(args.parent / "pilot1024_new_dev_fresh_1.json")
    baseline = read_json(args.followup / "bf16_dev_fresh.json")
    if candidate["data_sha256"] != baseline["data_sha256"]:
        raise ValueError("candidate/BF16 dev data mismatch")
    if candidate["bundle_manifest_sha256"] != sha256(bundle):
        raise ValueError("candidate bundle hash mismatch")
    if sha256(checkpoint) != pointer["sha256"] or pointer["cursor"] != 1024:
        raise ValueError("parent checkpoint pointer/hash/cursor mismatch")
    final_status = read_json(args.parent / "FINAL_TEST_STATUS.json")
    if final_status["access_count"] != 0:
        raise ValueError("final test is no longer sealed")
    generation = read_json(args.source / "generation_config.json")
    stops = set(generation["eos_token_id"])
    teacher_cases = {case["id"]: case for case in baseline["quality"]["instructions"]["results"]}
    student_cases = {case["id"]: case for case in candidate["quality"]["instructions"]["results"]}
    teacher_traces = {case["id"]: case for case in baseline["instruction_token_trace"]}
    student_traces = {case["id"]: case for case in candidate["instruction_token_trace"]}
    ids = set(teacher_cases)
    if len(ids) != 64 or any(
        len(group) != 64 or set(group) != ids
        for group in (teacher_cases, student_cases, teacher_traces, student_traces)
    ):
        raise ValueError("missing/duplicate instruction cases or traces")
    cases = []
    stop_counts = Counter()
    for case_id in sorted(ids):
        teacher, student = teacher_cases[case_id], student_cases[case_id]
        teacher_ids = teacher_traces[case_id]["generated_token_ids"]
        student_ids = student_traces[case_id]["generated_token_ids"]
        teacher_stop, teacher_stop_id = stop_reason(teacher_ids, stops)
        student_stop, student_stop_id = stop_reason(student_ids, stops)
        stop_counts[student_stop] += 1
        categories = []
        if student_stop == "max_token_cap":
            categories.append("nontermination")
        if teacher["response_text"] != student["response_text"] and teacher["exact_match"]:
            categories.append("factual_or_extraction_error_possible")
        if not categories:
            categories.append("unknown")
        cases.append({
            "case_id": case_id,
            "language": "unknown_from_saved_report",
            "teacher_correct": teacher["exact_match"],
            "student_correct": student["exact_match"],
            "teacher_generated_token_ids": teacher_ids,
            "student_generated_token_ids": student_ids,
            "teacher_raw_decoded_text": None,
            "student_raw_decoded_text": None,
            "raw_text_note": "saved reports contain hashes, not raw decoded strings",
            "teacher_official_parsed_text": teacher["response_text"],
            "student_official_parsed_text": student["response_text"],
            "teacher_stop_reason": teacher_stop,
            "student_stop_reason": student_stop,
            "teacher_actual_stop_token_id": teacher_stop_id,
            "student_actual_stop_token_id": student_stop_id,
            "teacher_generated_length": len(teacher_ids),
            "student_generated_length": len(student_ids),
            "teacher_official_collapse_flags": teacher["diagnostics"]["flags"],
            "student_official_collapse_flags": student["diagnostics"]["flags"],
            "diagnostic_categories": categories,
        })
    write_json(args.output / "GENERATION_DIAGNOSIS.json", {
        "status": "PARTIAL_SAVED_EVIDENCE_AUDIT",
        "created_utc": now,
        "candidate_data_sha256": candidate["data_sha256"],
        "stop_ids_from_generation_config": sorted(stops),
        "student_stop_counts": dict(stop_counts),
        "limits": "No raw decoded text in prior reports; tentative error labels are not official scoring or proof of cause.",
        "cases": cases,
    })
    cache = read_json(args.global_run / "teacher_cache_v2_full" / "manifest.json")
    rows = cache["entries"]["train"]
    by_kind = Counter((row["language"], row["kind"]) for row in rows)
    write_json(args.output / "DATA_AND_MASK_AUDIT.json", {
        "status": "MANIFEST_AND_SOURCE_AUDIT_ONLY",
        "created_utc": now,
        "train_sequences": len(rows),
        "train_nonpad_input_tokens": sum(row["input_tokens"] for row in rows),
        "train_loss_active_positions": sum(row["scored_tokens"] for row in rows),
        "by_language_and_kind": {f"{language}:{kind}": count for (language, kind), count in sorted(by_kind.items())},
        "loss_mask_source": "src/openternary/research/global_ternary/data.py",
        "qa_mask_rule": "prompt_length-1 through complete_length-2 inclusive; predicts first answer and actual template stop when present",
        "text_mask_rule": "all positions except last in each window",
        "teacher_generated_completion_tokens_in_parent": 0,
        "unmeasured": ["assistant_stop_token_positions", "human_answer_tokens", "zero_answer_loss_count", "truncated_response_count", "position_level_tensor_validation"],
    })
    parent_bytes = sum(p.stat().st_size for p in args.parent.rglob("*") if p.is_file())
    followup_bytes = sum(p.stat().st_size for p in args.followup.rglob("*") if p.is_file())
    active_bytes = parent_bytes + followup_bytes
    stop_bytes = int(120 * (2**30) * 0.8)
    remaining = stop_bytes - active_bytes
    checkpoint_bytes = checkpoint.stat().st_size
    bundle_bytes = sum(p.stat().st_size for p in (pilot / "hard_bundle_001024").rglob("*") if p.is_file())
    # Even the smallest two-slot F arm and one independent hard export exceed the fixed stop line.
    minimum_new_bytes = 2 * checkpoint_bytes + bundle_bytes
    preflight = {
        "status": "BLOCKED_RESOURCE_BUDGET",
        "created_utc": now,
        "parent_checkpoint": str(checkpoint),
        "parent_checkpoint_sha256": pointer["sha256"],
        "checkpoint_bytes": checkpoint_bytes,
        "parent_trainables_sha256": sha256(pilot / "trainables.safetensors"),
        "bundle_manifest_sha256": sha256(bundle),
        "bundle_bytes": bundle_bytes,
        "parent_bundle_matches_report": True,
        "checkpoint_to_bundle_reexport": "NOT_EXECUTED_RESOURCE_GATE",
        "active_bytes": active_bytes,
        "artifact_stop_bytes": stop_bytes,
        "remaining_bytes_before_stop": remaining,
        "minimum_two_checkpoints_plus_one_bundle_bytes": minimum_new_bytes,
        "shortfall_bytes": max(0, minimum_new_bytes - remaining),
        "note": "Minimum excludes teacher cache, four-arm state, source archive and atomic temporary export; no old artifacts were deleted.",
        "final_test_status": final_status["status"],
        "final_test_access_count": 0,
        "disk_free_bytes": shutil.disk_usage(args.output).free,
    }
    write_json(args.output / "PREFLIGHT.json", preflight)
    print(json.dumps({"status": preflight["status"], "remaining_bytes": remaining, "minimum_new_bytes": minimum_new_bytes}))


if __name__ == "__main__":
    main()
