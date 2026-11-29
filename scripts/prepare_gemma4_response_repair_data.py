"""Freeze independent train/held QA parents for response repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from openternary.adapters.runtime import load_processor
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--overlap-audit", type=Path, required=True)
    parser.add_argument("--near-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for audit_path in (args.overlap_audit, args.near_audit):
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "PASS" or audit.get("final_test_opened") is not False:
            raise ValueError(f"old data boundary audit failed: {audit_path}")
        if audit.get("matches"):
            raise ValueError(f"old near-duplicate audit has matches: {audit_path}")
    data = json.loads(args.data.read_text(encoding="utf-8"))
    cfg = load_config(config_path="configs/gemma4-e2b.yaml", cli_overrides={"model.id": str(args.source)})
    processor = load_processor(cfg, args.source)
    dev_parents = {row["document_id"] for row in data["dev"]}
    chosen: dict[str, list[dict]] = {"train": [], "held": []}
    reasons: Counter[str] = Counter()
    for language in ("en", "ja"):
        candidates = []
        for row in data["train"]:
            if row["kind"] != "qa" or row["language"] != language:
                continue
            if row["document_id"] in dev_parents:
                raise ValueError("train/dev parent overlap")
            user = {"role": "user", "content": row["text"]}
            ids = processor.apply_chat_template(
                [user], tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False,
            )["input_ids"][0].tolist()
            if not 2 <= len(ids) <= 448:
                reasons["prompt_outside_2_to_448"] += 1
                continue
            candidates.append({
                "id": row["id"], "document_id": row["document_id"],
                "language": language, "kind": "qa", "prompt_text": row["text"],
                "human_answer": row["answer"], "prompt_input_ids": ids,
                "prompt_input_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            })
        candidates.sort(key=lambda item: item["document_id"])
        random.Random(42 if language == "en" else 43).shuffle(candidates)
        if len(candidates) < 320:
            raise ValueError(f"insufficient independent {language} QA parents: {len(candidates)}")
        chosen["train"].extend(candidates[:256])
        chosen["held"].extend(candidates[256:320])
    for split in chosen:
        random.Random(44 if split == "train" else 45).shuffle(chosen[split])
    all_rows = chosen["train"] + chosen["held"]
    if len({row["document_id"] for row in all_rows}) != 640:
        raise ValueError("repair train/held parent reuse")
    output = {
        "status": "FROZEN_BEFORE_TEACHER_GENERATION",
        "source_data_sha256": sha256_file(args.data),
        "prior_overlap_audit_sha256": sha256_file(args.overlap_audit),
        "prior_near_audit_sha256": sha256_file(args.near_audit),
        "seed_rule": "sorted parent ids then per-language Random(42/43), train first256 and held next64, split shuffle Random(44/45)",
        "max_prompt_tokens": 448,
        "max_generated_tokens": 64,
        "max_train_length": 512,
        "pre_generation_exclusions": dict(reasons),
        "counts": {split: dict(Counter(row["language"] for row in rows)) for split, rows in chosen.items()},
        "final_test_access_count": 0,
        "limitation": "Prior exact and approximate overlap audits are reused; their approximate method cannot prove absence of paraphrases.",
        **chosen,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "counts": output["counts"], "excluded": dict(reasons)}))


if __name__ == "__main__":
    main()
