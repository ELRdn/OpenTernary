"""Validate the actual train cache loss masks without reading sealed test data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from safetensors.torch import load_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]["train"]
    counters: Counter[str] = Counter()
    per_kind: dict[str, Counter[str]] = {}
    generation = json.loads(args.generation_config.read_text(encoding="utf-8"))
    stop_ids = set(generation["eos_token_id"])
    for entry in entries:
        tensors = load_file(str(args.cache / entry["file"]), device="cpu")
        ids = tensors["input_ids"].flatten()
        attention = tensors["attention_mask"].flatten().bool()
        mask = tensors["loss_mask"].flatten().bool()
        n = ids.numel()
        if n != entry["input_tokens"] or int(attention.sum()) != n or int(mask.sum()) != entry["scored_tokens"]:
            raise ValueError(f"cache count mismatch: {entry['file']}")
        if n < 2 or bool(mask[-1]) or bool((mask & ~attention).any()):
            raise ValueError(f"invalid shifted mask: {entry['file']}")
        kind = entry["kind"]
        bucket = per_kind.setdefault(f"{entry['language']}:{kind}", Counter())
        bucket["sequences"] += 1
        bucket["nonpad_input_tokens"] += n
        bucket["loss_active_tokens"] += int(mask.sum())
        if kind == "qa":
            starts = mask.nonzero().flatten()
            if not starts.numel() or int(starts[-1]) != n - 2:
                raise ValueError(f"QA first/last prediction mask invalid: {entry['file']}")
            begin = int(starts[0])
            if not bool(mask[begin : n - 1].all()) or bool(mask[:begin].any()):
                raise ValueError(f"QA mask must be contiguous: {entry['file']}")
            bucket["prompt_tokens"] += begin + 1
            scored_ids = ids[1:][mask[:-1]]
            stop_count = sum(int(token) in stop_ids for token in scored_ids)
            bucket["assistant_content_or_stop_tokens"] += int(mask.sum())
            bucket["assistant_stop_tokens"] += stop_count
            bucket["assistant_other_template_tokens"] += int(ids[-1]) == 107
            if stop_count == 0:
                bucket["qa_without_scored_stop"] += 1
            if int(mask.sum()) - stop_count - (int(ids[-1]) == 107) <= 0:
                bucket["zero_answer_content_possible"] += 1
        elif kind == "text":
            if not bool(mask[:-1].all()):
                raise ValueError(f"text mask gap: {entry['file']}")
        else:
            raise ValueError(f"unknown kind: {kind}")
        counters["sequences"] += 1
        counters["nonpad_input_tokens"] += n
        counters["loss_active_tokens"] += int(mask.sum())
    result = {
        "status": "PASS_ACTUAL_TRAIN_MASKS",
        "cache_manifest": str(args.cache / "manifest.json"),
        "stop_ids_from_fixed_source_generation_config": sorted(stop_ids),
        "totals": dict(counters),
        "by_language_and_kind": {key: dict(value) for key, value in sorted(per_kind.items())},
        "limits": "Train cache only. QA stop IDs are counted at loss-active prediction labels; the trailing token 107 is counted separately. Chat-template and raw-document lineage require separate audit.",
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "totals": result["totals"]}))


if __name__ == "__main__":
    main()
