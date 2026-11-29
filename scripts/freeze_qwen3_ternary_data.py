"""Freeze train-only calibration and disjoint whole-article dev/test with provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from openternary.research.qwen_gguf import normalized, text_hash
from openternary.services.artifacts import file_hash


def article_key(text: str) -> str:
    return normalized(text.replace("_", " ")).casefold()


class Deduplicate:
    """Exact character-shingle Jaccard check, with an inverted candidate index."""

    def __init__(self) -> None:
        self.grams: list[set[str]] = []
        self.postings: dict[str, list[int]] = {}

    def accept(self, text: str) -> bool:
        canonical = "".join(normalized(text).casefold().split())
        grams = {canonical[i : i + 5] for i in range(max(1, len(canonical) - 4))}
        counts: dict[int, int] = {}
        for gram in grams:
            for candidate in self.postings.get(gram, []):
                counts[candidate] = counts.get(candidate, 0) + 1
        for index, intersection in counts.items():
            union = len(grams) + len(self.grams[index]) - intersection
            if intersection / union >= 0.8:
                return False
        index = len(self.grams)
        self.grams.append(grams)
        for gram in grams:
            self.postings.setdefault(gram, []).append(index)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3-iq3-ternary.yaml"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--exclude-pilot", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "data-manifest.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous["config_sha256"] != file_hash(args.config):
            raise ValueError("frozen protocol changed")
        for name, digest in previous["files"].items():
            if file_hash(root / name) != digest:
                raise ValueError("frozen dataset changed")
        print("verified frozen dataset", flush=True)
        return
    if any((root / name).exists() for name in ("train.json", "ppl-dev.json", "ppl-test.json")):
        raise ValueError("preserve interrupted data outputs; use fresh root")
    config = yaml.safe_load(args.config.read_text())["data"]
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    cache = root / "hf-cache"
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    api, provenance = HfApi(), []
    blocked: dict[str, set[str]] = {"en": set(), "ja": set()}
    duplicate = Deduplicate()
    for filename in ("calibration.json", "validation.json", "test.json"):
        for row in json.loads((args.exclude_pilot / filename).read_text(encoding="utf-8")):
            blocked[row["language"]].add(article_key(row["article"]))
            duplicate.accept(row["text"])

    def fetch(repo: str, revision: str, path: str) -> Path:
        print(json.dumps({"download": f"{repo}/{path}"}), flush=True)
        local = Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, cache_dir=cache))
        provenance.append({"repo": repo, "revision": revision, "path": path, "sha256": file_hash(local)})
        return local

    def encode(row: dict, language: str, source: str) -> dict | None:
        text = normalized(row["text"])
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        if not 64 <= len(ids) <= 512:
            return None
        return {
            "id": f"{language}:{source}:{row['id']}",
            "language": language,
            "article": article_key(row["title"]),
            "text": text,
            "ids": ids,
            "text_sha256": text_hash(text),
            "ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        }

    train, calibration, instruction_dev, instruction_test, ppl_dev, ppl_test = [], [], [], [], [], []
    for language, repo, revision, train_path, val_path in (
        (
            "en",
            "rajpurkar/squad",
            config["squad_revision"],
            "plain_text/train-00000-of-00001.parquet",
            "plain_text/validation-00000-of-00001.parquet",
        ),
        (
            "ja",
            "shunk031/JGLUE",
            config["jglue_revision"],
            "JSQuAD/jglue-train.parquet",
            "JSQuAD/jglue-validation.parquet",
        ),
    ):
        rows = pq.read_table(fetch(repo, revision, train_path)).to_pylist()
        selected = []
        for row in sorted(rows, key=lambda r: text_hash(str(r["id"]))):
            if article_key(row["title"]) in blocked[language]:
                continue
            item = encode({**row, "text": row["context"]}, language, "train")
            if (
                item is None
                or len(item["ids"]) > 384
                or not row["answers"]["text"]
                or not duplicate.accept(item["text"])
            ):
                continue
            item.update(question=row["question"], answers=list(row["answers"]["text"]))
            selected.append(item)
            if len(selected) == config["train_documents_per_language"]:
                break
        if len(selected) != config["train_documents_per_language"]:
            raise ValueError(f"insufficient train documents: {language}: {len(selected)}")
        train.extend(selected)
        calibration.extend(selected[: config["calibration_documents_per_language"]])
        blocked[language].update(item["article"] for item in selected)
        rows = pq.read_table(fetch(repo, revision, val_path)).to_pylist()
        selected_dev, selected_test = [], []
        for row in sorted(rows, key=lambda r: text_hash(str(r["id"]))):
            title = article_key(row["title"])
            if title in blocked[language]:
                continue
            is_test = int(text_hash(title), 16) % 2 == 1
            target = selected_test if is_test else selected_dev
            count = config["instruction_test_total" if is_test else "instruction_dev_total"] // 2
            if len(target) >= count:
                continue
            item = encode({**row, "text": row["context"]}, language, "instruction")
            if item is None or not row["answers"]["text"] or not duplicate.accept(item["text"]):
                continue
            item.update(question=row["question"], answers=list(row["answers"]["text"]))
            target.append(item)
        if (len(selected_dev), len(selected_test)) != (
            config["instruction_dev_total"] // 2,
            config["instruction_test_total"] // 2,
        ):
            raise ValueError(
                f"insufficient independent instructions: {language}: {len(selected_dev)}/{len(selected_test)}"
            )
        instruction_dev.extend(selected_dev)
        instruction_test.extend(selected_test)
        blocked[language].update(item["article"] for item in selected_dev + selected_test)
        wiki_config = "20231101." + language
        filenames = sorted(
            f
            for f in api.list_repo_files(
                "wikimedia/wikipedia", revision=config["wikipedia_revision"], repo_type="dataset"
            )
            if f.startswith(wiki_config + "/") and f.endswith(".parquet")
        )
        wiki = []
        for filename in filenames:
            path = fetch("wikimedia/wikipedia", config["wikipedia_revision"], filename)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    title = article_key(row["title"])
                    if title in blocked[language]:
                        continue
                    item = encode(row, language, "wikipedia")
                    if item is None or not duplicate.accept(item["text"]):
                        continue
                    blocked[language].add(title)
                    item["url"] = row["url"]
                    wiki.append(item)
                    if len(wiki) == config["dev_articles_per_language"] + config["test_articles_per_language"]:
                        break
                if len(wiki) == config["dev_articles_per_language"] + config["test_articles_per_language"]:
                    break
            if len(wiki) == config["dev_articles_per_language"] + config["test_articles_per_language"]:
                break
        if len(wiki) != config["dev_articles_per_language"] + config["test_articles_per_language"]:
            raise ValueError("insufficient independent Wikipedia articles")
        wiki.sort(key=lambda r: text_hash(r["id"]))
        ppl_dev.extend(wiki[: config["dev_articles_per_language"]])
        ppl_test.extend(wiki[config["dev_articles_per_language"] :])
        print(json.dumps({"language": language, "train": len(selected), "wikipedia": len(wiki)}), flush=True)
    output = {
        "train.json": train,
        "calibration.json": calibration,
        "instruction-dev.json": instruction_dev,
        "instruction-test.json": instruction_test,
        "ppl-dev.json": ppl_dev,
        "ppl-test.json": ppl_test,
    }
    hashes = {}
    for name, rows in output.items():
        path = root / name
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        hashes[name] = file_hash(path)
    marker.write_text(
        json.dumps(
            {
                "status": "FROZEN",
                "config_sha256": file_hash(args.config),
                "sources": provenance,
                "files": hashes,
                "near_duplicate": "exact character-5-gram Jaccard >= 0.8 rejected",
                "wikipedia_license": ["cc-by-sa-3.0", "gfdl"],
                "test_candidate_evaluations": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
