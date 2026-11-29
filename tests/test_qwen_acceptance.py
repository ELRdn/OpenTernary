import json
import math

import pytest

from openternary.research.qwen_acceptance import (
    instruction_gate,
    paired_ppl_upper,
    structural_gate,
    verified_diagnostic,
    verified_instructions,
    verified_ppl,
)
from openternary.services.artifacts import file_hash


def scores(delta=0):
    return [
        {"id": str(i), "scored_tokens": i + 64, "nll_sum": (i + 64) * (3 + delta), "ids_sha256": str(i)}
        for i in range(128)
    ]


def test_paired_ratio_and_upper_bound():
    result = paired_ppl_upper(scores(), scores(math.log(1.01)))
    assert result["pass"]
    assert result["ppl_ratio_upper_95"] == pytest.approx(1.01)
    assert not paired_ppl_upper(scores(), scores(math.log(1.03)))["pass"]
    assert not paired_ppl_upper(scores(), scores(math.log(1.03)))["pass"]


def test_incomplete_or_mismatched_ppl_is_not_success():
    with pytest.raises(ValueError):
        paired_ppl_upper(scores()[:2], scores()[:2])
    candidate = scores()
    candidate[0]["ids_sha256"] = "different"
    with pytest.raises(ValueError):
        paired_ppl_upper(scores(), candidate)


def test_completion_and_collapse_are_independent_gates():
    baseline = [{"id": str(i), "correct": True, "collapse": False, "truncated": False} for i in range(64)]
    assert instruction_gate(baseline, baseline)["pass"]
    failing = [dict(r) for r in baseline]
    failing[0]["collapse"] = True
    assert not instruction_gate(baseline, failing)["pass"]
    for row in failing[:20]:
        row["truncated"] = True
    assert not instruction_gate(failing, failing)["valid"]


def test_size_coverage_and_unrounded_diagnostic():
    args = {
        "model": "0.6B",
        "file_bytes": 314572800,
        "reference_bytes": 402878560,
        "ternary_projection_parameters": 220200960,
        "projection_parameters": 440401920,
    }
    assert structural_gate(**args, diagnostic_ja_ppl=38.64)["pass"]
    assert not structural_gate(**args, diagnostic_ja_ppl=38.644169)["pass"]
    args["model"] = "1.7B"
    assert structural_gate(**args, diagnostic_ja_ppl=None)["pass"]


def test_ppl_rejects_other_model_split_and_modified_scores(tmp_path):
    path = tmp_path / "ppl-en.json"
    protocol = {"model_sha256": "model-a", "split": "test"}
    path.write_text(json.dumps({"protocol_evidence": protocol, "ppl": 20}))
    path.with_suffix(".receipt.json").write_text(json.dumps({"protocol": protocol, "output_sha256": file_hash(path)}))
    assert verified_ppl(path, model_sha256="model-a", split="test")["ppl"] == 20
    for model, split in (("model-b", "test"), ("model-a", "dev")):
        with pytest.raises(ValueError, match="another model or split"):
            verified_ppl(path, model_sha256=model, split=split)
    path.write_text(json.dumps({"protocol_evidence": protocol, "ppl": 10}))
    with pytest.raises(ValueError, match="changed"):
        verified_ppl(path, model_sha256="model-a", split="test")


@pytest.mark.parametrize("change", ["model", "mode", "duplicate", "journal", "score"])
def test_instruction_evidence_cannot_be_swapped_or_modified(tmp_path, change):
    path = tmp_path / "instructions.json"
    journal = path.with_suffix(".jsonl")
    protocol = {"model_sha256": "original", "split": "dev", "execution_sha256": "recipe"}
    summary = {
        mode: {"records": [{"id": f"{i}:{mode}", "mode": mode, "protocol": dict(protocol)} for i in range(2)]}
        for mode in ("nonthinking", "thinking")
    }
    journal.write_text("owned response journal")

    def save():
        path.write_text(json.dumps(summary))
        path.with_suffix(".receipt.json").write_text(
            json.dumps({"protocol": protocol, "output_sha256": file_hash(path), "journal_sha256": file_hash(journal)})
        )

    save()
    assert verified_instructions(path, protocol, 2) == summary
    row = summary["thinking"]["records"][0]
    if change == "model":
        row["protocol"]["model_sha256"] = "other"
        save()
    elif change == "mode":
        row["mode"] = "nonthinking"
        save()
    elif change == "duplicate":
        row["id"] = summary["thinking"]["records"][1]["id"]
        save()
    elif change == "journal":
        journal.write_text("replacement responses")
    else:
        path.write_text("{}")
    with pytest.raises(ValueError):
        verified_instructions(path, protocol, 2)


@pytest.mark.parametrize("change", ["model", "ids", "scorer", "score"])
def test_diagnostic_binds_actual_gguf_ids_and_scorer(tmp_path, change):
    model, ids, path = [tmp_path / name for name in ("model.gguf", "pilot-ja.ids", "diagnostic.json")]
    model.write_bytes(b"original")
    ids.write_text("1 2 3")
    path.write_text(json.dumps({"ppl": 38.63}))
    path.with_suffix(".receipt.json").write_text(
        json.dumps(
            {
                "model_sha256": file_hash(model),
                "ids_sha256": file_hash(ids),
                "scorer_sha256": "scorer-v1",
                "output_sha256": file_hash(path),
            }
        )
    )
    assert verified_diagnostic(path, model, ids, "scorer-v1") == 38.63
    scorer = "scorer-v1"
    if change == "model":
        model.write_bytes(b"replacement")
    elif change == "ids":
        ids.write_text("4 5 6")
    elif change == "score":
        path.write_text(json.dumps({"ppl": 20}))
    else:
        scorer = "scorer-v2"
    with pytest.raises(ValueError, match="mismatch"):
        verified_diagnostic(path, model, ids, scorer)
