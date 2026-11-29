"""Bounded near-duplicate audit for unsealed train/dev and historical text."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zlib
from collections import defaultdict
from pathlib import Path

from audit_gemma4_global_data_overlap import normalize, old_material

MAX_CHARS = 1024
SHINGLE = 5
THRESHOLD = 0.82
generator = random.Random(42)
HASH_PARAMS = [(generator.randrange(1, 2**32, 2), generator.randrange(2**32)) for _ in range(16)]


def grams(text: str) -> set[int]:
    value = normalize(text)[:MAX_CHARS]
    return {zlib.crc32(value[index : index + SHINGLE].encode()) for index in range(max(0, len(value) - SHINGLE + 1))}


def signature(values: set[int]) -> tuple[int, ...]:
    if not values:
        return (2**32 - 1,) * len(HASH_PARAMS)
    return tuple(min(((factor * value + offset) & 0xFFFFFFFF) for value in values) for factor, offset in HASH_PARAMS)


def qa_context(row: dict[str, str]) -> str:
    text = row["text"]
    if row.get("kind") != "qa":
        return text
    if "Passage: " in text:
        return text.split("Passage: ", 1)[1].split("\nQuestion:", 1)[0]
    if "文章: " in text:
        return text.split("文章: ", 1)[1].split("\n質問:", 1)[0]
    return text


def relevant(left: str, right: str) -> bool:
    kinds = {left, right}
    return ("train" in kinds and ("dev" in kinds or "dev_quality" in kinds or "old" in kinds)) or (
        "dev" in kinds and "old" in kinds
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dev-quality", type=Path, required=True)
    parser.add_argument("--quality-dir", type=Path, default=Path("data/quality"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    old_paths = [args.quality_dir / f"gemma4-e2b-quality-v{version}.json" for version in range(1, 6)]
    old_paths += sorted(args.calibration_dir.glob("gemma4-*-train-20260925.json"))
    old_texts, _, _ = old_material(old_paths)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    quality = json.loads(args.dev_quality.read_text(encoding="utf-8"))
    items: list[tuple[str, str, str]] = []
    for split in ("train", "dev"):
        items.extend((split, str(row.get("id", row["document_id"])), qa_context(row)) for row in data[split])
    for split in ("validation", "test"):
        items.extend(
            ("dev_quality", str(row["id"]), str(row["text"])) for row in quality["splits"][split]
        )
        items.extend(
            ("dev_quality", str(row["id"]), str(row["prompt"])) for row in quality["instruction_cases"][split]
        )
    items.extend(
        ("old", hashlib.sha256(value.encode()).hexdigest()[:16], value) for value in sorted(old_texts)
    )
    shingle_sets = [grams(text) for _, _, text in items]
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index, values in enumerate(shingle_sets):
        sig = signature(values)
        for band in range(8):
            buckets[(band, sig[2 * band], sig[2 * band + 1])].append(index)
    candidate_pairs: set[tuple[int, int]] = set()
    for indices in buckets.values():
        for offset, left in enumerate(indices):
            for right in indices[offset + 1 :]:
                if relevant(items[left][0], items[right][0]):
                    candidate_pairs.add((min(left, right), max(left, right)))
    matches = []
    for left, right in sorted(candidate_pairs):
        a, b = shingle_sets[left], shingle_sets[right]
        if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < THRESHOLD:
            continue
        overlap = len(a & b)
        score = overlap / (len(a) + len(b) - overlap)
        if score >= THRESHOLD:
            matches.append({"left": items[left][:2], "right": items[right][:2], "jaccard": round(score, 6)})
    report = {
        "status": "PASS" if not matches else "REVIEW",
        "method": "NFKC character 5-gram Jaccard, first 1024 chars, 16-minhash 8x2 LSH candidates",
        "threshold": THRESHOLD,
        "candidate_pair_count": len(candidate_pairs),
        "items_by_group": {group: sum(item[0] == group for item in items) for group in ("train", "dev", "dev_quality", "old")},
        "matches": matches,
        "limitations": "Approximate LSH can miss pairs; paraphrases and overlaps after the first 1024 chars are not ruled out.",
        "final_test_opened": False,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "matches"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
