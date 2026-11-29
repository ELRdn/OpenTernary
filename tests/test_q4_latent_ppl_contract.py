"""Frozen new-dev IDs are required for the single-projection PPL diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.evaluate_gemma4_q4_latent import candidate_metadata, checked_ids, checked_q4_base, parse_per_run_indices


def test_checked_ids_rejects_modified_or_nonvalidation_data(tmp_path) -> None:
    ids = tmp_path / "ids_en.txt"
    ids.write_text("2 7 8\n", encoding="ascii")
    manifest = tmp_path / "TOKEN_MANIFEST.json"
    payload = {
        "status": "FROZEN",
        "split": "validation",
        "final_test": "SEALED_NOT_ACCESSED",
        "languages": {
            "en": {
                "ids_sha256": hashlib.sha256(ids.read_bytes()).hexdigest(),
                "document_count": 1,
                "scored_tokens": 1,
            }
        },
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert checked_ids(ids, manifest) == ("en", [[2, 7, 8]])
    ids.write_text("2 7 9\n", encoding="ascii")
    with pytest.raises(ValueError, match="provenance"):
        checked_ids(ids, manifest)
    ids.write_text("2 7 8\n", encoding="ascii")
    payload["split"] = "final_test"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        checked_ids(ids, manifest)


def test_candidate_metadata_marks_nondefault_rotation_seed_without_changing_legacy_shape() -> None:
    candidates = [
        ("layer.k_proj", "signed_hadamard_128", 42, Path("old.safetensors"), "p1", "h1"),
        ("layer.v_proj", "signed_hadamard_128", 4, Path("new.safetensors"), "p2", "h2"),
    ]

    assert candidate_metadata(candidates) == [
        {"module": "layer.k_proj", "rotation": "signed_hadamard_128", "progress_sha256": "p1", "latent_sha256": "h1"},
        {
            "module": "layer.v_proj",
            "rotation": "signed_hadamard_128",
            "rotation_seed": 4,
            "progress_sha256": "p2",
            "latent_sha256": "h2",
        },
    ]


def test_per_run_target_selection_requires_exact_unique_canonical_indices() -> None:
    assert parse_per_run_indices(["141", "0,1,3", "146"], 3) == [{141}, {0, 1, 3}, {146}]
    for entries, count in ((["141"], 2), (["141,141"], 1), (["205"], 1), ([""], 1)):
        with pytest.raises(ValueError, match="per-run target"):
            parse_per_run_indices(entries, count)


def test_q4_base_requires_teacher_sha_and_matching_arguments(tmp_path: Path) -> None:
    gguf = tmp_path / "base.gguf"
    gguf.write_bytes(b"fixture")
    cache = {"teacher_gguf_sha256": "a" * 64}
    assert checked_q4_base(gguf, None, cache) == gguf.resolve()
    assert checked_q4_base(None, None, cache) is None
    with pytest.raises(ValueError, match="requires"):
        checked_q4_base(None, tmp_path, cache)
    with pytest.raises(ValueError, match="SHA"):
        checked_q4_base(gguf, None, {})
