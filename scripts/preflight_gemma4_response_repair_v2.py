"""Read-only feasibility audit for the frozen response-repair v2 pair."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_report(run: Path, cache: Path) -> dict:
    split_path = run / "REPAIR_SPLIT.json"
    schedule_path = run / "SCREEN_SCHEDULE.json"
    identity_path = run / "teacher_responses" / "identity.json"
    cache_path = cache / "manifest.json"
    split, old, manifest = map(read_json, (split_path, schedule_path, cache_path))
    assert old["source_split_sha256"] == sha256(split_path)
    assert old["teacher_identity_sha256"] == sha256(identity_path)
    assert old["replay_cache_manifest_sha256"] == sha256(cache_path)
    assert split["final_test_access_count"] == 0
    assert len(split["train"]) == 512 and len(split["held"]) == 128
    train_parents = [row["document_id"] for row in split["train"]]
    held_parents = [row["document_id"] for row in split["held"]]
    assert len(set(train_parents + held_parents)) == 640

    entries = manifest["entries"]["train"]
    replay_by_language = {
        language: [i for i, entry in enumerate(entries)
                   if entry["kind"] == "text" and entry["language"] == language]
        for language in ("en", "ja")
    }
    cursor: Counter[str] = Counter()
    pairs = []
    exposure = []
    total_tokens = total_answer_positions = total_replay_positions = 0
    for index, row in enumerate(split["train"]):
        record = read_json(run / "teacher_responses" / f"reply-{index:04d}.json")
        assert record["id"] == row["id"] and record["set"] == "train"
        assert record["document_id"] == row["document_id"]
        assert not record["empty_excluded"] and record["emitted_stop"]
        assert not record["censored_by_cap"]
        assert record["actual_stop_token_id"] == record["teacher_generated_token_ids"][-1]
        prompt = len(row["prompt_input_ids"])
        assert record["input_tokens"] == prompt + record["generated_tokens"] <= 512
        assert record["response_loss_positions"] == record["generated_tokens"]
        language = row["language"]
        replay_list = replay_by_language[language]
        replay_index = replay_list[cursor[language] % len(replay_list)]
        cursor[language] += 1
        replay = entries[replay_index]
        tokens = record["input_tokens"] + replay["input_tokens"]
        total_tokens += tokens
        total_answer_positions += record["response_loss_positions"]
        total_replay_positions += replay["scored_tokens"]
        pairs.append({"response_index": index, "replay_index": replay_index})
        exposure.append({
            "example_id": row["id"], "parent_id": row["document_id"],
            "language": language, "task_type": row["kind"],
            "prompt_length": prompt,
            "response_content_positions": record["generated_tokens"] - 1,
            "actual_stop_positions": 1, "trailing_template_positions": 0,
            "input_nonpad_positions": tokens,
            "response_loss_positions": record["response_loss_positions"],
            "replay_example_id": replay["row_id"],
            "replay_loss_positions": replay["scored_tokens"],
            "teacher_truncated": False,
            "teacher_empty": False,
            "teacher_stop_observed": True,
        })
    assert pairs[:len(old["r1"]["pairs"])] == old["r1"]["pairs"]
    assert total_tokens == sum(row["input_nonpad_positions"] for row in exposure)
    assert total_answer_positions == sum(row["response_loss_positions"] for row in exposure)

    timings = {}
    for arm in ("R1-F", "R1-U"):
        progress = read_json(run / arm / "progress.json")
        seconds = [row["update_seconds"] for row in progress["updates"]]
        assert len(seconds) == 8
        timings[arm] = {
            "sample_updates": len(seconds), "mean_seconds": statistics.mean(seconds),
            "p90_seconds": sorted(seconds)[7], "max_seconds": max(seconds),
            "projected_512_mean_seconds": statistics.mean(seconds) * 512,
            "projected_512_p90_seconds": max(seconds) * 512,
            "checkpoint_cursor": read_json(run / arm / "checkpoint_latest.json")["cursor"],
            "checkpoint_hash_matches": sha256(run / arm / "checkpoint_a.pt")
            == read_json(run / arm / "checkpoint_latest.json")["sha256"],
        }
    optimization_mean = sum(item["projected_512_mean_seconds"] for item in timings.values())
    optimization_p90 = sum(item["projected_512_p90_seconds"] for item in timings.values())
    return {
        "source_hashes": {"split": sha256(split_path), "old_schedule": sha256(schedule_path),
                          "teacher_identity": sha256(identity_path), "replay_cache": sha256(cache_path)},
        "schedule": {"updates_per_arm": len(pairs), "same_pairs_for_F_U": True,
                     "old_203_pair_prefix_matches": True, "pairs": pairs,
                     "student_nonpad_per_arm": total_tokens,
                     "student_nonpad_two_arm_total": 2 * total_tokens,
                     "response_positions_per_arm": total_answer_positions,
                     "response_content_positions_per_arm": total_answer_positions - 512,
                     "real_stop_positions_per_arm": 512,
                     "replay_loss_positions_per_arm": total_replay_positions,
                     "unique_train_parents": len(set(train_parents)),
                     "unique_held_parents": len(set(held_parents)),
                     "train_held_parent_overlap": 0},
        "data_exposure": exposure,
        "timings": timings,
        "projection": {"pair_optimization_mean_seconds": optimization_mean,
                       "pair_optimization_sample_max_seconds": optimization_p90,
                       "mean_plus_20pct_plus_3600_seconds": optimization_mean * 1.2 + 3600,
                       "sample_max_plus_20pct_plus_3600_seconds": optimization_p90 * 1.2 + 3600,
                       "sampling_limit": "8 early updates per arm; sample max is not a measured full-run p90"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = make_report(args.run, args.cache)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"schedule": {k: v for k, v in result["schedule"].items() if k != "pairs"},
                      "projection": result["projection"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
