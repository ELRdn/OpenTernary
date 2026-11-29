"""Qwen GGUF experiment contracts, independent of model/runtime imports."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from openternary.services.artifacts import file_hash

PROJECTION = re.compile(r"^blk\.(\d+)\.(attn_(?:q|k|v|output)|ffn_(?:gate|up|down))\.weight$")


def generation_identity(tokenizer: Path, runtime: Path) -> str:
    files = [p for p in tokenizer.iterdir() if p.is_file() and p.suffix != ".safetensors"]
    files += [
        runtime / "llama-build/bin/llama-server",
        runtime / "runtime-manifest.json",
        Path(__file__),
        Path(__file__).resolve().parents[3] / "scripts/evaluate_qwen3_ternary.py",
    ]
    files += list((runtime / "llama-build/bin").glob("*.so*"))
    evidence = {
        "files": {str(p.resolve()): file_hash(p) for p in files},
        "versions": {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")},
    }
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def text_hash(text: str) -> str:
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def partition(title: str) -> str:
    if not title.strip():
        raise ValueError("source article title is required")
    bucket = int(text_hash(title), 16) % 6
    return {0: "validation", 1: "test"}.get(bucket, "calibration")


def select_rows(rows: Iterable[dict[str, Any]], tokenizer: Any, language: str, config: dict[str, Any]) -> dict:
    """Select whole documents, with article-disjoint calibration/dev/confirmation."""
    counts = {
        "calibration": config["calibration_per_language"],
        "validation": config["evaluation_per_language"],
        "test": config["evaluation_per_language"],
    }
    selected: dict[str, list] = {name: [] for name in counts}
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: text_hash(str(item["id"]))):
        text = normalized(str(row["context"]))
        fingerprint = text_hash(text)
        split = partition(str(row["title"]))
        if fingerprint in seen or len(selected[split]) == counts[split]:
            continue
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        answers = list(row["answers"]["text"])
        if not 32 <= len(ids) <= config["max_document_tokens"] or not answers:
            continue
        seen.add(fingerprint)
        selected[split].append(
            {
                "id": f"{language}-{row['id']}",
                "language": language,
                "article": normalized(str(row["title"])),
                "text": text,
                "text_sha256": fingerprint,
                "ids": ids,
                "question": str(row["question"]),
                "answers": answers,
            }
        )
        if all(len(selected[name]) == count for name, count in counts.items()):
            break
    if any(len(selected[name]) != count for name, count in counts.items()):
        raise ValueError(f"insufficient {language} documents: { {k: len(v) for k, v in selected.items()} }")
    return selected


def validate_splits(splits: dict[str, list[dict]]) -> None:
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    article_splits: dict[tuple[str, str], str] = {}
    if set(splits) != {"calibration", "validation", "test"}:
        raise ValueError("require calibration, validation and test")
    for split, rows in splits.items():
        if not rows:
            raise ValueError("empty split")
        for row in rows:
            fingerprint = text_hash(row["text"])
            if row["id"] in seen_ids or fingerprint in seen_texts or row["text_sha256"] != fingerprint:
                raise ValueError("duplicate document or mismatched hash")
            article = (row["language"], row["article"])
            if article_splits.setdefault(article, split) != split:
                raise ValueError("article overlap across splits")
            seen_ids.add(row["id"])
            seen_texts.add(fingerprint)


def instruction(row: dict) -> str:
    if row["language"] == "ja":
        return (
            "次の文章を読み、質問に答えてください。答えだけを原文どおりに出力し、説明は付けないでください。\n"
            f"文章: {row['text']}\n質問: {row['question']}"
        )
    return (
        "Read the passage and answer the question. Output only the exact answer from the passage, with no explanation.\n"
        f"Passage: {row['text']}\nQuestion: {row['question']}"
    )


def chat_ids(tokenizer: Any, row: dict, *, thinking: bool) -> list[int]:
    # Render first: Transformers versions differ in tokenize=True's default return container.
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction(row)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    return list(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def grade(content: str, answers: list[str], *, thinking: bool, truncated: bool) -> dict:
    # Raw completion follows an open <think> in the thinking prompt.
    missing_close = thinking and "</think>" not in content
    final = content.rsplit("</think>", 1)[-1].strip() if thinking else content.strip()
    if missing_close:
        final = ""
    repeated = bool(re.search(r"(.{8,80})\1{3,}", final, re.DOTALL))
    empty = not normalized(final)
    correct = not truncated and not missing_close and normalized(final) in {normalized(a) for a in answers}
    return {
        "final": final,
        "correct": correct,
        "empty": empty,
        "repetition": repeated,
        "collapse": empty or repeated,
        "truncated": truncated,
        "missing_think_close": missing_close,
    }


def inventory(reader: Any, file_bytes: int) -> dict:
    entries = []
    for tensor in reader.tensors:
        count = math.prod(int(n) for n in tensor.shape)
        entries.append(
            {
                "name": tensor.name,
                "shape": [int(n) for n in tensor.shape],
                "parameters": count,
                "type": tensor.tensor_type.name,
                "payload_bytes": int(tensor.data.nbytes),
                "payload_sha256": hashlib.sha256(tensor.data).hexdigest(),
            }
        )
    names = [row["name"] for row in entries]
    if len(names) != len(set(names)) or sum(bool(PROJECTION.fullmatch(n)) for n in names) != 196:
        raise ValueError("expected exactly 196 unique Qwen3 dense projection tensors")
    parameters = sum(row["parameters"] for row in entries)
    ternary = sum(row["parameters"] for row in entries if row["type"] == "TQ1_0")
    return {
        "file_bytes": file_bytes,
        "stored_parameters": parameters,
        "file_bpw_per_stored_parameter": file_bytes * 8 / parameters,
        "tq1_parameter_fraction": ternary / parameters,
        "entries": entries,
    }


def check_overrides(base: dict, candidate: dict, overrides: dict[str, str]) -> None:
    before = {row["name"]: row for row in base["entries"]}
    after = {row["name"]: row for row in candidate["entries"]}
    if set(before) != set(after) or not set(overrides) <= set(before):
        raise ValueError("missing or unexpected tensor")
    for name, row in after.items():
        if row["shape"] != before[name]["shape"] or row["type"] != overrides.get(name, before[name]["type"]):
            raise ValueError(f"tensor assignment/fallback mismatch: {name}")
        if name not in overrides and row["payload_sha256"] != before[name]["payload_sha256"]:
            raise ValueError(f"unexpected tensor payload change: {name}")


def quality_gate(base: dict, candidate: dict, config: dict) -> dict:
    checks = {"size": candidate["file_bytes"] <= base["file_bytes"]}
    for language in ("en", "ja"):
        ratio = candidate["ppl"][language] / base["ppl"][language]
        checks[f"ppl_{language}"] = math.isfinite(ratio) and ratio <= config["ppl_ratio_max"]
    for mode in ("nonthinking", "thinking"):
        b, c = base[mode], candidate[mode]
        checks[f"baseline_completed_{mode}"] = 1 - b["truncation_rate"] >= config["baseline_completion_min"]
        checks[f"instruction_{mode}"] = c["accuracy"] >= b["accuracy"] - config["instruction_regression_points"] / 100
        checks[f"collapse_{mode}"] = c["collapse"] == 0
        checks[f"truncation_{mode}"] = c["truncation_rate"] <= b["truncation_rate"]
    return {"accepted": all(checks.values()), "checks": checks}
