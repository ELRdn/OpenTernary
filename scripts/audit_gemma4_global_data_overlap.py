"""Check frozen training/dev rows against earlier material without opening final test."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from openternary.research.global_ternary.contracts import sha256_file


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def old_material(paths: list[Path]) -> tuple[set[str], set[str], dict[str, str]]:
    texts: set[str] = set()
    ids: set[str] = set()
    hashes: dict[str, str] = {}
    for path in paths:
        hashes[path.name] = sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "splits" in payload:
            for rows in payload["splits"].values():
                for row in rows:
                    ids.add(str(row["id"]).split("-", 2)[-1])
                    texts.add(normalize(str(row["text"])))
            for rows in payload["instruction_cases"].values():
                for row in rows:
                    ids.add(str(row["id"]).split("-", 2)[-1])
                    texts.add(normalize(str(row["prompt"])))
        else:
            for split in ("train", "held"):
                for row in payload[split]:
                    ids.add(str(row["id"]).split("-", 2)[-1])
                    texts.add(normalize(str(row["text"])))
    return texts, ids, hashes


def previously_seen(body: str, source_id: str, texts: set[str], ids: set[str]) -> bool:
    normalized = normalize(body)
    excerpt = normalized[:160]
    return source_id in ids or normalized in texts or (
        len(excerpt) >= 80
        and any(excerpt in text or (80 <= len(text) <= len(normalized) and text in normalized) for text in texts)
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
    quality_paths = [args.quality_dir / f"gemma4-e2b-quality-v{version}.json" for version in range(1, 6)]
    calibration_paths = sorted(args.calibration_dir.glob("gemma4-*-train-20260925.json"))
    old_texts, old_ids, hashes = old_material([*quality_paths, *calibration_paths])
    data = json.loads(args.data.read_text(encoding="utf-8"))
    dev_quality = json.loads(args.dev_quality.read_text(encoding="utf-8"))
    rows = [*data["train"], *data["dev"]]
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    duplicate_ids: list[str] = []
    duplicate_texts: list[str] = []
    old_matches: list[str] = []
    for row in rows:
        document_id = str(row["document_id"])
        row_id = str(row.get("id", document_id))
        body = normalize(str(row["text"]))
        if document_id in seen_ids:
            duplicate_ids.append(document_id)
        if body in seen_texts:
            duplicate_texts.append(row_id)
        if previously_seen(body, row_id, old_texts, old_ids):
            old_matches.append(row_id)
        seen_ids.add(document_id)
        seen_texts.add(body)
    dev_texts = [
        normalize(str(row["text"]))
        for split in ("validation", "test")
        for row in dev_quality["splits"][split]
    ]
    dev_prompts = [
        normalize(str(row["prompt"]))
        for split in ("validation", "test")
        for row in dev_quality["instruction_cases"][split]
    ]
    train_bodies = {normalize(str(row["text"])) for row in data["train"]}
    quality_exact_train = sum(text in train_bodies for text in [*dev_texts, *dev_prompts])
    report = {
        "status": "PASS" if not (duplicate_ids or duplicate_texts or old_matches or quality_exact_train) else "REVIEW",
        "method": "normalized ID/text equality and 80-character passage excerpt containment; near-paraphrases may remain",
        "data_sha256": sha256_file(args.data),
        "dev_quality_sha256": sha256_file(args.dev_quality),
        "prior_file_sha256": hashes,
        "train_rows": len(data["train"]),
        "dev_rows": len(data["dev"]),
        "duplicate_document_ids": duplicate_ids,
        "duplicate_normalized_texts": duplicate_texts,
        "prior_id_text_or_excerpt_matches": old_matches,
        "dev_quality_exact_train_texts": quality_exact_train,
        "final_test_opened": False,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "prior_file_sha256"}), flush=True)


if __name__ == "__main__":
    main()
