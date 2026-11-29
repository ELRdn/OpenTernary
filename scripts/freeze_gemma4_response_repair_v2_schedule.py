"""Freeze the approved one-pass R1 F/U response-repair schedule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    preflight = json.loads(args.preflight.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    if not amendment["explicit_user_approval_recorded"]:
        raise ValueError("resource amendment not approved")
    schedule = preflight["schedule"]
    if (schedule["updates_per_arm"] != 512
            or schedule["student_nonpad_per_arm"] > amendment["max_student_nonpad_per_arm"]
            or schedule["student_nonpad_two_arm_total"] > amendment["max_student_nonpad_two_arm_total"]
            or len(schedule["pairs"]) != 512
            or schedule["train_held_parent_overlap"] != 0):
        raise ValueError("preflight schedule exceeds frozen contract")
    result = {
        "status": "FROZEN_BEFORE_TRAINING",
        "recipe": "gemma4-t3-response-repair-v2-one-pass",
        "source_split_sha256": preflight["source_hashes"]["split"],
        "teacher_identity_sha256": preflight["source_hashes"]["teacher_identity"],
        "replay_cache_manifest_sha256": preflight["source_hashes"]["replay_cache"],
        "student_nonpad_budget_per_arm": amendment["max_student_nonpad_per_arm"],
        "r1": {
            "pairs": schedule["pairs"],
            "updates": schedule["updates_per_arm"],
            "student_nonpad_tokens": schedule["student_nonpad_per_arm"],
            "response_loss_active_tokens": schedule["response_positions_per_arm"],
            "unique_complete_teacher_answers": 512,
            "censored_answers": 0,
        },
        "minimum_response_exposure": None,
        "response_exposure_status": "MEASURE_NOT_PERMISSION_GATE",
        "same_initial_trainables_for_all_arms": True,
        "new_optimizer_state_for_all_arms": True,
        "final_test_access_count": 0,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "updates": 512,
                      "student_nonpad_tokens": schedule["student_nonpad_per_arm"]}))


if __name__ == "__main__":
    main()
