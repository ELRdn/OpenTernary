"""Freeze matched F/U row orders and complete-sequence input-token budgets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from openternary.research.global_ternary.contracts import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    cache = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    entries = cache["entries"]["train"]
    budget = 2**16
    r0 = []
    r0_tokens = 0
    for index in range(1024, len(entries)):
        length = entries[index]["input_tokens"]
        if r0_tokens >= budget:
            break
        r0.append(index)
        r0_tokens += length
    if r0_tokens < budget or r0_tokens > budget + 256:
        raise ValueError("R0 cannot reach bounded token endpoint")
    # Use same-language text replay, with fixed cache order and whole windows.
    text_by_language = {
        language: [i for i, entry in enumerate(entries) if entry["kind"] == "text" and entry["language"] == language]
        for language in ("en", "ja")
    }
    cursor = Counter()
    r1 = []
    r1_tokens = 0
    answer_positions = 0
    complete = 0
    censored = 0
    for response_index, row in enumerate(split["train"]):
        record_path = args.responses / f"reply-{response_index:04d}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["set"] != "train" or record["id"] != row["id"]:
            raise ValueError("teacher response/split mismatch")
        if record["empty_excluded"]:
            continue
        lang = row["language"]
        replay_list = text_by_language[lang]
        replay_index = replay_list[cursor[lang] % len(replay_list)]
        cursor[lang] += 1
        pair_tokens = record["input_tokens"] + entries[replay_index]["input_tokens"]
        if r1_tokens >= budget:
            break
        r1.append({"response_index": response_index, "replay_index": replay_index})
        r1_tokens += pair_tokens
        answer_positions += record["response_loss_positions"]
        complete += int(record["emitted_stop"])
        censored += int(record["censored_by_cap"])
    if r1_tokens < budget or r1_tokens > budget + 1024:
        raise ValueError("R1 cannot reach bounded token endpoint")
    result = {
        "status": "FROZEN_BEFORE_TRAINING",
        "source_split_sha256": sha256_file(args.split),
        "teacher_identity_sha256": sha256_file(args.responses / "identity.json"),
        "replay_cache_manifest_sha256": sha256_file(args.cache / "manifest.json"),
        "student_nonpad_budget_per_arm": budget,
        "r0": {"cache_indices": r0, "updates": len(r0), "student_nonpad_tokens": r0_tokens},
        "r1": {"pairs": r1, "updates": len(r1), "student_nonpad_tokens": r1_tokens,
               "response_loss_active_tokens": answer_positions, "unique_complete_teacher_answers": complete,
               "censored_answers": censored},
        "minimum_response_exposure": {"active_positions": 8192, "complete_answers": 128},
        "response_exposure_status": "SUFFICIENT" if answer_positions >= 8192 and complete >= 128 else "INSUFFICIENT_RESPONSE_EXPOSURE",
        "same_initial_trainables_for_all_arms": True,
        "new_optimizer_state_for_all_arms": True,
        "note": "F/U of each R condition use identical rows and loss; complete sequences can exceed the nominal endpoint.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "r0": {k: v for k, v in result["r0"].items() if k != "cache_indices"}, "r1": {k: v for k, v in result["r1"].items() if k != "pairs"}, "exposure": result["response_exposure_status"]}))


if __name__ == "__main__":
    main()
