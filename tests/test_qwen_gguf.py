"""Scientific boundaries for the small-model GGUF pilot."""

from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openternary.research.qwen_gguf import (
    check_overrides,
    generation_identity,
    grade,
    inventory,
    partition,
    quality_gate,
    select_rows,
    text_hash,
    validate_splits,
)


@pytest.mark.parametrize("changed", ["tokenizer", "template", "server", "library"])
def test_generation_journal_identity_changes_with_prompt_or_runtime(tmp_path, changed):
    tokenizer, runtime = tmp_path / "tokenizer", tmp_path / "runtime"
    tokenizer.mkdir()
    (runtime / "llama-build/bin").mkdir(parents=True)
    paths = {
        "tokenizer": tokenizer / "tokenizer.json",
        "template": tokenizer / "chat_template.jinja",
        "server": runtime / "llama-build/bin/llama-server",
        "library": runtime / "llama-build/bin/libllama.so",
    }
    for path in (*paths.values(), runtime / "runtime-manifest.json"):
        path.write_text("original")
    before = generation_identity(tokenizer, runtime)
    assert generation_identity(tokenizer, runtime) == before
    paths[changed].write_text("changed")
    assert generation_identity(tokenizer, runtime) != before


def test_article_partition_and_document_selection() -> None:
    rows = [
        {
            "id": str(n),
            "title": f"article-{n}",
            "context": f"document {n}",
            "question": "what?",
            "answers": {"text": [str(n)]},
        }
        for n in range(100)
    ]

    def tokenizer(text, **kw):
        return {"input_ids": list(range(32))}

    config = {"calibration_per_language": 2, "evaluation_per_language": 2, "max_document_tokens": 512}
    forward = select_rows(rows, tokenizer, "en", config)
    assert forward == select_rows(reversed(rows), tokenizer, "en", config)
    validate_splits(forward)
    assert all(partition(row["article"]) == split for split, records in forward.items() for row in records)


def test_split_overlap_and_fingerprint_are_rejected() -> None:
    def row(identity, article, text):
        return {"id": identity, "article": article, "language": "en", "text": text, "text_sha256": text_hash(text)}

    splits = {
        "calibration": [row("a", "article", "first")],
        "validation": [row("b", "other", "second")],
        "test": [row("c", "third", "third")],
    }
    validate_splits(splits)
    splits["test"][0] = row("c", "article", "third")
    with pytest.raises(ValueError, match="article overlap"):
        validate_splits(splits)
    splits["test"][0] = row("c", "third", "  second ")
    with pytest.raises(ValueError, match="duplicate"):
        validate_splits(splits)


def test_grading_does_not_score_unfinished_thinking_or_truncation() -> None:
    assert grade("reasoning</think>\n東京", ["東京"], thinking=True, truncated=False)["correct"]
    assert not grade("東京", ["東京"], thinking=True, truncated=False)["correct"]
    assert not grade("東京", ["東京"], thinking=False, truncated=True)["correct"]
    assert not grade("東京です", ["東京"], thinking=False, truncated=False)["correct"]
    assert grade("abcdefgh" * 6, ["x"], thinking=False, truncated=False)["repetition"]


def test_tensor_assignment_rejects_silent_fallback_and_shape_changes() -> None:
    base = {
        "entries": [
            {"name": "a", "shape": [256, 32], "type": "IQ1_M", "payload_sha256": "a"},
            {"name": "b", "shape": [32], "type": "F32", "payload_sha256": "b"},
        ]
    }
    candidate = deepcopy(base)
    candidate["entries"][0]["type"] = "TQ1_0"
    check_overrides(base, candidate, {"a": "TQ1_0"})
    with pytest.raises(ValueError, match="mismatch"):
        check_overrides(base, candidate, {"a": "IQ2_XXS"})
    changed_payload = deepcopy(candidate)
    changed_payload["entries"][1]["payload_sha256"] = "changed"
    with pytest.raises(ValueError, match="payload change"):
        check_overrides(base, changed_payload, {"a": "TQ1_0"})
    candidate["entries"][1]["shape"] = [64]
    with pytest.raises(ValueError, match="mismatch"):
        check_overrides(base, candidate, {"a": "TQ1_0"})


def test_inventory_uses_actual_stored_parameters() -> None:
    names = [
        f"blk.{layer}.{role}.weight"
        for layer in range(28)
        for role in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    ]
    tensors = [
        SimpleNamespace(
            name=name, shape=[256, 32], tensor_type=SimpleNamespace(name="TQ1_0"), data=np.zeros(1728, dtype=np.uint8)
        )
        for name in names
    ]
    result = inventory(SimpleNamespace(tensors=tensors), 400000)
    assert result["stored_parameters"] == 196 * 256 * 32
    assert result["tq1_parameter_fraction"] == 1
    with pytest.raises(ValueError, match="196"):
        inventory(SimpleNamespace(tensors=tensors[:-1]), 400000)


def test_quality_gate_needs_both_languages_and_modes() -> None:
    base = {
        "file_bytes": 100,
        "ppl": {"en": 10, "ja": 20},
        "nonthinking": {"accuracy": 0.5, "collapse": 0, "truncation_rate": 0},
        "thinking": {"accuracy": 0.5, "collapse": 0, "truncation_rate": 0.1},
    }
    candidate = deepcopy(base)
    candidate["ppl"] = {"en": 9.8, "ja": 19.6}
    config = {"ppl_ratio_max": 0.99, "baseline_completion_min": 0.8, "instruction_regression_points": 2}
    assert quality_gate(base, candidate, config)["accepted"]
    candidate["thinking"]["truncation_rate"] = 0.2
    assert not quality_gate(base, candidate, config)["accepted"]
    candidate["thinking"]["truncation_rate"] = 0.1
    candidate["ppl"]["ja"] = 20
    assert not quality_gate(base, candidate, config)["accepted"]


def test_completed_stage_resume_rejects_tampering_and_preserves_failed_output(tmp_path, monkeypatch) -> None:
    path = Path(__file__).parents[1] / "scripts/run_qwen3_gguf_pilot.py"
    spec = importlib.util.spec_from_file_location("qwen_pilot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pilot = module.Pilot.__new__(module.Pilot)
    pilot.root = tmp_path
    (tmp_path / "logs").mkdir()
    pilot.config_hash, pilot.timeout, pilot.timings = "fixed", 1, {}
    output = tmp_path / "model.gguf"
    output.write_bytes(b"interrupted partial output")
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        output.write_bytes(b"completed")

    monkeypatch.setattr(module, "run_process", execute)
    pilot.step("quantize", ["tool"], [output])
    pilot.step("quantize", ["tool"], [output])
    assert len(calls) == 1
    assert len(list(tmp_path.glob("model.gguf.incomplete-*"))) == 1
    output.write_bytes(b"changed")
    with pytest.raises(ValueError, match="completed stage changed"):
        pilot.step("quantize", ["tool"], [output])
    assert json.loads((tmp_path / "quantize.step.json").read_text())["key"]["config_sha256"] == "fixed"


def test_failed_stage_is_not_marked_complete(tmp_path, monkeypatch) -> None:
    path = Path(__file__).parents[1] / "scripts/run_qwen3_gguf_pilot.py"
    spec = importlib.util.spec_from_file_location("qwen_pilot_failure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pilot = module.Pilot.__new__(module.Pilot)
    pilot.root = tmp_path
    (tmp_path / "logs").mkdir()
    pilot.config_hash, pilot.timeout, pilot.timings = "fixed", 1, {}

    def execute(command, **kwargs):
        raise TimeoutError("deadline")

    monkeypatch.setattr(module, "run_process", execute)
    with pytest.raises(TimeoutError):
        pilot.step("quantize", ["tool"], [tmp_path / "output"])
    assert not (tmp_path / "quantize.step.json").exists()


def test_report_stops_at_budget_boundary_without_reading_confirmation(tmp_path) -> None:
    path = Path(__file__).parents[1] / "scripts/run_qwen3_gguf_pilot.py"
    spec = importlib.util.spec_from_file_location("qwen_pilot_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pilot = module.Pilot.__new__(module.Pilot)
    pilot.root = tmp_path
    pilot.cfg = {"gate": {"ppl_ratio_max": 0.99, "baseline_completion_min": 0.8, "instruction_regression_points": 2}}
    names = ("BF16", "IQ1_M", "IQ2_M", "TQ1_0", "IQ3_M", "IQ1_M-TQ-up0")
    base = {
        "file_bytes": 100,
        "ppl": {"en": 10, "ja": 20},
        "nonthinking": {"accuracy": 0.5, "collapse": 0, "truncation_rate": 0},
        "thinking": {"accuracy": 0.5, "collapse": 0, "truncation_rate": 0},
    }
    results = {name: deepcopy(base) for name in names}
    results["IQ1_M-TQ-up0"]["ppl"] = {"en": 9, "ja": 18}
    pilot.timings = {"quantize-IQ1_M": 20, **{f"ppl-{name}-{lang}": 4 for name in names for lang in ("en", "ja")}}
    (tmp_path / "hf-scorer-parity.json").write_text('{"status":"PASS"}')
    (tmp_path / "REPLAY_AUDIT.json").write_text('{"exact_observables_match":true}')
    (tmp_path / "test.json").write_text("invalid JSON: confirmation must stay unread")
    pilot.report(results)
    report = json.loads((tmp_path / "RESULT.json").read_text())
    assert report["status"] == "PILOT_COMPLETE_BUDGET_REQUIRED"
    assert report["pilot_only_gate_diagnostics"]["IQ1_M-TQ-up0"]["accepted"]
    assert not report["quality_accepted"]
    assert report["confirmation_evaluations"] == 0
    assert "IQ2_M" in report["results"]
    assert "IQ2_M" in report["baseline_completion_valid"]
