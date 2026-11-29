"""Frozen, paired article-level acceptance; no LLM-as-judge decisions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from openternary.services.artifacts import file_hash


def verified_ppl(path: Path, *, model_sha256: str, split: str) -> dict:
    receipt = json.loads(path.with_suffix(".receipt.json").read_text())
    result: dict = json.loads(path.read_text())
    protocol = result["protocol_evidence"]
    if receipt["output_sha256"] != file_hash(path) or receipt["protocol"] != protocol:
        raise ValueError("PPL score/protocol changed")
    if protocol["model_sha256"] != model_sha256 or protocol["split"] != split:
        raise ValueError("PPL evidence belongs to another model or split")
    return result


def verified_instructions(path: Path, protocol: dict, expected_count: int) -> dict:
    receipt = json.loads(path.with_suffix(".receipt.json").read_text())
    if receipt["output_sha256"] != file_hash(path) or receipt["protocol"] != protocol:
        raise ValueError("instruction score/protocol changed")
    if receipt["journal_sha256"] != file_hash(path.with_suffix(".jsonl")):
        raise ValueError("instruction journal changed")
    summary: dict = json.loads(path.read_text(encoding="utf-8"))
    for mode in ("nonthinking", "thinking"):
        records = summary[mode]["records"]
        if len(records) != expected_count or len({row["id"] for row in records}) != expected_count:
            raise ValueError("incomplete or duplicate instruction records")
        if any(row["protocol"] != protocol or row["mode"] != mode for row in records):
            raise ValueError("instruction records belong to another model or protocol")
    return summary


def verified_diagnostic(path: Path, model: Path, ids: Path, scorer_sha256: str) -> float:
    receipt = json.loads(path.with_suffix(".receipt.json").read_text())
    expected = {
        "model_sha256": file_hash(model),
        "ids_sha256": file_hash(ids),
        "scorer_sha256": scorer_sha256,
        "output_sha256": file_hash(path),
    }
    if receipt != expected:
        raise ValueError("diagnostic model/data/scorer mismatch")
    return float(json.loads(path.read_text())["ppl"])


def paired_ppl_upper(
    reference: list[dict], candidate: list[dict], *, resamples: int = 10000, seed: int = 42, minimum_articles: int = 128
) -> dict:
    def index(rows: list[dict]) -> dict:
        result = {}
        for row in rows:
            if row["id"] in result or row["scored_tokens"] < 1 or not math.isfinite(row["nll_sum"]):
                raise ValueError("invalid article scores")
            if row["nll_sum"] < 0:
                raise ValueError("negative NLL")
            result[row["id"]] = row
        return result

    before, after = index(reference), index(candidate)
    if set(before) != set(after) or len(before) < minimum_articles or resamples < 10000:
        raise ValueError("require matched articles and preregistered sample/resample counts")
    keys = sorted(before)
    for key in keys:
        if (
            before[key]["scored_tokens"] != after[key]["scored_tokens"]
            or before[key]["ids_sha256"] != after[key]["ids_sha256"]
        ):
            raise ValueError("article token mismatch")
    counts = np.array([before[k]["scored_tokens"] for k in keys], dtype=np.float64)
    differences = np.array([after[k]["nll_sum"] - before[k]["nll_sum"] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 256):
        selections = rng.integers(0, len(keys), (min(256, resamples - start), len(keys)))
        bootstrap[start : start + len(selections)] = differences[selections].sum(1) / counts[selections].sum(1)
    upper_log = float(np.quantile(bootstrap, 0.95, method="higher"))
    return {
        "articles": len(keys),
        "resamples": resamples,
        "seed": seed,
        "ppl_ratio": math.exp(float(differences.sum() / counts.sum())),
        "ppl_ratio_upper_95": math.exp(upper_log),
        "pass": upper_log <= math.log(1.02),
    }


def instruction_gate(reference: list[dict], candidate: list[dict]) -> dict:
    before = {r["id"]: r for r in reference}
    after = {r["id"]: r for r in candidate}
    if not before or set(before) != set(after) or len(before) != len(reference) or len(after) != len(candidate):
        raise ValueError("require matching unique instruction IDs")
    n = len(before)
    completion = 1 - sum(bool(r["truncated"]) for r in reference) / n
    regression = (sum(bool(r["correct"]) for r in reference) - sum(bool(r["correct"]) for r in candidate)) / n
    collapse = sum(bool(r["collapse"]) for r in candidate)
    truncation_delta = sum(bool(r["truncated"]) for r in candidate) - sum(bool(r["truncated"]) for r in reference)
    valid = completion >= 0.8
    return {
        "valid": valid,
        "baseline_completion": completion,
        "accuracy_loss_points": 100 * regression,
        "collapse": collapse,
        "truncation_count_delta": truncation_delta,
        "pass": valid and regression <= 0.02 and collapse == 0 and truncation_delta <= 0,
    }


def structural_gate(
    *,
    model: str,
    file_bytes: int,
    reference_bytes: int,
    ternary_projection_parameters: int,
    projection_parameters: int,
    diagnostic_ja_ppl: float | None,
) -> dict:
    if model not in {"0.6B", "1.7B"} or min(file_bytes, reference_bytes, projection_parameters) <= 0:
        raise ValueError("invalid model/size/count")
    if not 0 <= ternary_projection_parameters <= projection_parameters:
        raise ValueError("invalid projection coverage")
    coverage = ternary_projection_parameters / projection_parameters
    size = file_bytes <= 314572800 if model == "0.6B" else file_bytes / reference_bytes <= 0.7808129576316992
    diagnostic = model != "0.6B" or (
        diagnostic_ja_ppl is not None and math.isfinite(diagnostic_ja_ppl) and diagnostic_ja_ppl <= 38.64
    )
    return {
        "size_pass": size,
        "coverage": coverage,
        "diagnostic_pass": diagnostic,
        "pass": size and coverage >= 0.5 and diagnostic,
    }
