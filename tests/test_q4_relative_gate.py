"""The Q4 teacher gate must match BOS IDs and instruction provenance."""

from __future__ import annotations

import json
import math
import sys

import pytest

from scripts.summarize_gemma4_q4_relative_gate import main


def test_q4_relative_gate_uses_matched_q4_reference_and_rejects_mixed_quality(tmp_path, monkeypatch) -> None:
    candidates = [{"module": "model.language_model.layers.4.self_attn.v_proj", "rotation": "identity"}]
    paths = {}
    for language, count, q4_ppl, candidate_ppl in (("en", 4925, 27.0, 26.8), ("ja", 4942, 44.0, 43.8)):

        def docs(ppl, total=count):
            return [{"scored_tokens": 1, "nll_sum": math.log(ppl)}] * 31 + [
                {"scored_tokens": total - 31, "nll_sum": (total - 31) * math.log(ppl)}
            ]

        candidate = {
            "status": "IN_MEMORY_HARD_LATENT_NEW_DEV_PPL_ONLY_NO_EXPORT",
            "base_text_weights": "gguf_q4_restored",
            "base_bridge": {"gguf_sha256": "fixed-gguf"},
            "protocol": "bos-ppl-v3-full-document-raw-targets",
            "language": language,
            "document_count": 32,
            "scored_tokens": count,
            "ids_sha256": language + "-ids",
            "candidates": candidates,
            "selected_target_indices": None,
            "excluded_modules": [],
            "ppl": candidate_ppl,
            "documents": docs(candidate_ppl),
        }
        q4 = {
            "status": "PASS_PARITY",
            "document_count": 32,
            "scored_tokens": count,
            "token_ids_sha256": language + "-ids",
            "bridge": {"gguf_sha256": "fixed-gguf"},
            "hf_q4_ppl": q4_ppl,
            "documents": docs(q4_ppl),
        }
        for prefix, payload in (("candidate", candidate), ("q4", q4)):
            path = tmp_path / f"{prefix}_{language}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            paths[f"{prefix}_{language}"] = path
    fingerprint = {
        "dataset_fingerprint": "data",
        "protocol_fingerprint": "protocol",
        "summary": {
            "instruction_score": 50.0,
            "collapse_count": 0,
        },
    }
    candidate_quality = {
        "status": "IN_MEMORY_HARD_LATENT_NEW_DEV_QUALITY_ONLY_NO_EXPORT",
        "base_text_weights": "gguf_q4_restored",
        "base_bridge": {"gguf_sha256": "fixed-gguf"},
        "split": "validation",
        "candidates": candidates,
        "selected_target_indices": None,
        "excluded_modules": [],
        "data_sha256": "quality-data",
        "quality": fingerprint,
    }
    q4_quality = {
        "status": "Q4_GGUF_TEACHER_HF_NEW_DEV_QUALITY_ONLY",
        "split": "validation",
        "bridge": {"gguf_sha256": "fixed-gguf"},
        "data_sha256": "quality-data",
        "quality": fingerprint,
        "final_test": "SEALED_NOT_ACCESSED",
    }
    for name, payload in (("candidate_quality", candidate_quality), ("q4_quality", q4_quality)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = path
    output = tmp_path / "gate.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--candidate-en",
            str(paths["candidate_en"]),
            "--candidate-ja",
            str(paths["candidate_ja"]),
            "--candidate-quality",
            str(paths["candidate_quality"]),
            "--q4-parity-en",
            str(paths["q4_en"]),
            "--q4-parity-ja",
            str(paths["q4_ja"]),
            "--q4-quality",
            str(paths["q4_quality"]),
            "--output",
            str(output),
        ],
    )
    main()
    assert json.loads(output.read_text())["status"] == "PASS_Q4_RELATIVE_NEW_DEV_ONLY_NO_TERNARY_EXPORT"
    output.unlink()
    candidate_quality["base_text_weights"] = "source_qat_bf16"
    paths["candidate_quality"].write_text(json.dumps(candidate_quality), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        main()
    candidate_quality["base_text_weights"] = "gguf_q4_restored"
    paths["candidate_quality"].write_text(json.dumps(candidate_quality), encoding="utf-8")
    candidate_quality["data_sha256"] = "different-quality-data"
    paths["candidate_quality"].write_text(json.dumps(candidate_quality), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        main()
    assert not output.exists()
