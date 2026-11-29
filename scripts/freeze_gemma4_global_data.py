"""Freeze document-disjoint global-QAT train/dev and a sealed final quality suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from openternary.benchmark.quality_dataset import build_quality_dataset
from openternary.research.global_ternary.contracts import sha256_file

WIKITEXT = "b08601e04326c79dfdd32d625aee71d232d685c3"
SQUAD = "7b6d24c440a36b6815f21b70d25016731768db1f"
JGLUE = "7f983b6d00db19b534b13ef2a27a7b31576ad812"
REVISIONS = {"wikitext": WIKITEXT, "squad": SQUAD, "jglue": JGLUE}


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def stable_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def old_material(quality_paths: list[Path], calibration_paths: list[Path]) -> tuple[set[str], set[str], dict[str, str]]:
    texts: set[str] = set()
    ids: set[str] = set()
    hashes: dict[str, str] = {}
    for path in [*quality_paths, *calibration_paths]:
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
    if source_id in ids or normalized in texts:
        return True
    excerpt = normalized[:160]
    return len(excerpt) >= 80 and any(
        excerpt in text or (80 <= len(text) <= len(normalized) and text in normalized) for text in texts
    )


def wiki_articles(split: str, old_texts: set[str], old_ids: set[str]) -> list[dict[str, str]]:
    dataset = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split=split, revision=WIKITEXT, cache_dir=".hf_datasets"
    )
    articles: list[dict[str, str]] = []
    title = ""
    paragraphs: list[str] = []

    def finish() -> None:
        body = normalize(" ".join(paragraphs))
        document_id = f"wikitext-{split}-{stable_key(title)[:16]}"
        if len(body) >= 300 and not previously_seen(body, document_id, old_texts, old_ids):
            articles.append({"document_id": document_id, "text": body, "language": "en", "kind": "text"})

    for row in dataset:
        text = normalize(str(row["text"]))
        if re.fullmatch(r"= [^=].* =", text):
            if title:
                finish()
            title, paragraphs = text, []
        elif title and text and not text.startswith("= ="):
            paragraphs.append(text)
    if title:
        finish()
    unique = {row["document_id"]: row for row in articles}
    return sorted(unique.values(), key=lambda row: stable_key(row["document_id"]))


def qa_contexts(source: str, split: str, old_texts: set[str], old_ids: set[str]) -> list[dict[str, Any]]:
    if source == "squad":
        rows = load_dataset("rajpurkar/squad", split=split, revision=SQUAD, cache_dir=".hf_datasets")
    elif source == "jsquad":
        path = hf_hub_download(
            "shunk031/JGLUE", repo_type="dataset", revision=JGLUE, filename=f"JSQuAD/jglue-{split}.parquet"
        )
        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError(source)
    seen: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for row in rows:
        context = normalize(str(row["context"]))
        source_id = str(row["id"])
        answer = row.get("answers", {}).get("text", [])
        if (
            len(context) < 160
            or not answer
            or not str(answer[0]).strip()
            or str(answer[0]).strip() not in context[:160]
            or context in seen
            or previously_seen(context, source_id, old_texts, old_ids)
        ):
            continue
        seen.add(context)
        chosen.append({**row, "context": context, "document_id": f"{source}-{split}-{stable_key(context)[:20]}"})
    return sorted(chosen, key=lambda row: stable_key(row["document_id"]))


def qa_training_row(row: dict[str, Any], source: str, split: str) -> dict[str, str]:
    language = "ja" if source == "jsquad" else "en"
    answer = str(row["answers"]["text"][0]).strip()
    if language == "ja":
        text = f"次の文章を読み、質問に答えてください。答えだけを出力してください。\n文章: {row['context'][:160]}\n質問: {row['question']}"
    else:
        text = f"Read the passage and answer the question. Output only the answer.\nPassage: {row['context'][:160]}\nQuestion: {row['question']}"
    return {
        "id": f"{source}-{split}-{row['id']}",
        "document_id": str(row["document_id"]),
        "language": language,
        "kind": "qa",
        "text": text,
        "answer": answer,
    }


def text_training_row(row: dict[str, Any], source: str) -> dict[str, str]:
    return {
        "id": str(row["document_id"]),
        "document_id": str(row["document_id"]),
        "language": "ja" if source == "jsquad" else "en",
        "kind": "text",
        "text": str(row["context"]),
    }


def save_new(path: Path, payload: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--quality-dir", type=Path, default=Path("data/quality"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("data/calibration"))
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    outputs = [
        run_dir / name
        for name in ("global_data.json", "dev_quality.json", "sealed_final_quality.json", "data_manifest.json")
    ]
    if any(path.exists() for path in outputs):
        raise FileExistsError("global data output already exists")
    quality_paths = [args.quality_dir / f"gemma4-e2b-quality-v{version}.json" for version in range(1, 6)]
    calibration_paths = sorted(args.calibration_dir.glob("gemma4-*-train-20260925.json"))
    if len(calibration_paths) < 4 or not all(path.is_file() for path in quality_paths):
        raise FileNotFoundError("required historical quality/calibration files are missing")
    old_texts, old_ids, old_hashes = old_material(quality_paths, calibration_paths)
    wiki = wiki_articles("train", old_texts, old_ids)
    squad = qa_contexts("squad", "train", old_texts, old_ids)
    jsquad = qa_contexts("jsquad", "train", old_texts, old_ids)
    if len(wiki) < 464 or len(squad) < 592 or len(jsquad) < 1520:
        raise ValueError(f"insufficient distinct training documents: {len(wiki)}, {len(squad)}, {len(jsquad)}")
    train = [*wiki[:400]]
    train += [text_training_row(row, "jsquad") for row in jsquad[:800]]
    train += [qa_training_row(row, "squad", "train") for row in squad[:400]]
    train += [qa_training_row(row, "jsquad", "train") for row in jsquad[800:1200]]
    dev = [*wiki[400:464]]
    dev += [text_training_row(row, "jsquad") for row in jsquad[1200:1328]]
    dev += [qa_training_row(row, "squad", "train") for row in squad[400:464]]
    dev += [qa_training_row(row, "jsquad", "train") for row in jsquad[1328:1392]]
    train_ids = {row["document_id"] for row in train}
    dev_ids = {row["document_id"] for row in dev}
    if train_ids & dev_ids or len(train_ids) != len(train) or len(dev_ids) != len(dev):
        raise ValueError(
            f"new train/dev document overlap: cross={len(train_ids & dev_ids)} "
            f"train_duplicates={len(train) - len(train_ids)} dev_duplicates={len(dev) - len(dev_ids)}"
        )
    revisions = dict(REVISIONS)
    calibration_texts = [str(row["text"])[:1024] for row in wiki[:32]]
    dev_quality = build_quality_dataset(
        calibration_texts=calibration_texts,
        squad_rows=squad[464:592],
        jsquad_rows=jsquad[1392:1520],
        source_revisions=revisions,
        contexts_per_language_per_split=32,
        instructions_per_language_per_split=32,
    )
    dev_quality["dataset"]["id"] = "OpenTernary/global-t3-new-dev-20260926"
    dev_quality["dataset"]["selection"]["prior_exclusion_sha256"] = old_hashes
    final_squad = qa_contexts("squad", "validation", old_texts, old_ids)
    final_jsquad = qa_contexts("jsquad", "validation", old_texts, old_ids)
    if len(final_squad) < 64 or len(final_jsquad) < 64:
        raise ValueError("insufficient unopened final-test QA documents")
    final_quality = build_quality_dataset(
        calibration_texts=calibration_texts,
        squad_rows=final_squad[:64],
        jsquad_rows=final_jsquad[:64],
        source_revisions=revisions,
        contexts_per_language_per_split=32,
        instructions_per_language_per_split=32,
    )
    final_quality["dataset"]["id"] = "OpenTernary/global-t3-sealed-final-20260926"
    final_quality["dataset"]["selection"]["prior_exclusion_sha256"] = old_hashes
    data = {"schema_version": 1, "source_revisions": revisions, "train": train, "dev": dev}
    save_new(outputs[0], data)
    save_new(outputs[1], dev_quality)
    save_new(outputs[2], final_quality)
    manifest = {
        "status": "FROZEN_FINAL_UNOPENED",
        "source_revisions": revisions,
        "source_licenses": dev_quality["dataset"]["license"],
        "prior_file_sha256": old_hashes,
        "new_train_documents": len(train_ids),
        "new_dev_documents": len(dev_ids),
        "new_train_dev_document_overlap": 0,
        "dev_quality_instruction_cases": len(dev_quality["instruction_cases"]["validation"]),
        "sealed_final_instruction_cases": len(final_quality["instruction_cases"]["test"]),
        "global_data_sha256": sha256_file(outputs[0]),
        "dev_quality_sha256": sha256_file(outputs[1]),
        "sealed_final_quality_sha256": sha256_file(outputs[2]),
        "final_test_access_count": 0,
    }
    save_new(outputs[3], manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
