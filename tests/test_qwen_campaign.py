"""Orchestration policy only; numerical/model checks have separate real-runtime gates."""

import importlib.util
import json
from pathlib import Path

import pytest


def campaign(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "qwen_campaign", Path(__file__).parents[1] / "scripts/run_qwen3_iq3_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, pilot = tmp_path / "run", tmp_path / "pilot"
    root.mkdir()
    pilot.mkdir()
    (root / "gpu-preflight.json").write_text(json.dumps({"seconds": 0}))
    (root / "data").mkdir()
    (root / "data/data-manifest.json").write_text("{}")
    (root / "method-freeze.json").write_text(
        json.dumps(
            {
                "use_protection": True,
                "config_sha256": module.file_hash(module.REPO / "configs/qwen3-iq3-ternary.yaml"),
                "execution_sha256": module.file_hash(module.REPO / "configs/qwen3-iq3-ternary-execution.yaml"),
                "data_manifest_sha256": module.file_hash(root / "data/data-manifest.json"),
            }
        )
    )
    (pilot / "IQ3_M.gguf").write_bytes(b"baseline06")
    (root / "IQ3_M-1.7B.gguf").write_bytes(b"baseline17")
    for name in ("teacher-0.6B-v2", "teacher-1.7B", "eval-IQ3_M-0.6B", "eval-IQ3_M-1.7B"):
        folder = root / name
        folder.mkdir()
        (folder / ("manifest.json" if name.startswith("teacher") else "instructions.json")).write_text("{}")
    return module.Campaign(root, pilot)


def test_insufficient_dev_seeds_never_opens_final_test(tmp_path, monkeypatch):
    run = campaign(tmp_path)

    def train(model, seed, *values):
        if seed == 42:
            run.dev_passed[model].append({"seed": seed})

    monkeypatch.setattr(run, "train_seed", train)
    monkeypatch.setattr(run, "evaluate", lambda *a, **kw: pytest.fail("must not open final test"))
    run.finish()
    assert json.loads((run.root / "CAMPAIGN_RESULT.json").read_text())["status"] == "NOT_ACCEPTED_DEV"
    assert not (run.root / "final-freeze.json").exists()


def test_freeze_all_candidates_before_final_and_require_two_passes(tmp_path, monkeypatch):
    run = campaign(tmp_path)
    trained = []

    def train(model, seed, *values):
        assert not (run.root / "final-freeze.json").exists()
        path = run.root / f"{model}-{seed}.gguf"
        path.write_bytes(f"{model}-{seed}".encode())
        run.dev_passed[model].append({"seed": seed, "model": str(path), "diagnostic": None})
        trained.append((model, seed))

    def evaluate(name, model, source, *, instructions, final):
        assert len(trained) == 6 and final is True
        freeze = json.loads((run.root / "final-freeze.json").read_text())
        assert len(set(freeze["model_sha256"])) == 8
        return run.root / name

    def quality(name, *args, **kwargs):
        output = run.root / (name + ".json")
        output.write_text(json.dumps({"status": "NOT_ACCEPTED" if "seed44" in name else "PASS_SINGLE_FINAL_CANDIDATE"}))
        return output

    monkeypatch.setattr(run, "train_seed", train)
    monkeypatch.setattr(run, "evaluate", evaluate)
    monkeypatch.setattr(run, "quality", quality)
    run.finish()
    assert json.loads((run.root / "CAMPAIGN_RESULT.json").read_text())["status"] == "ACCEPTED"
    assert len(trained) == 6


def test_wait_cannot_run_past_training_budget(tmp_path):
    run = campaign(tmp_path)
    run.training_deadline = 0
    with pytest.raises(TimeoutError):
        run.wait(run.root / "never-produced.json")


@pytest.mark.parametrize("change", ["model", "code"])
def test_completed_stage_rejects_changed_input_at_same_path(tmp_path, monkeypatch, change):
    run = campaign(tmp_path)
    source, output = tmp_path / "model.gguf", tmp_path / "scores.json"
    source.write_bytes(b"original model")
    # The dynamically loaded script retains its globals even without module registration.
    calls = []

    def execute(*args, **kwargs):
        calls.append(args)
        output.write_text("complete")

    monkeypatch.setitem(run.run.__func__.__globals__, "run_process", execute)
    run.run("fixture", ["fixture"], output, inputs=[source])
    run.run("fixture", ["fixture"], output, inputs=[source])
    assert len(calls) == 1
    if change == "model":
        source.write_bytes(b"different model")
    else:
        monkeypatch.setitem(run.run.__func__.__globals__, "code_provenance", lambda: {"changed": True})
    with pytest.raises(ValueError, match="completed campaign stage changed"):
        run.run("fixture", ["fixture"], output, inputs=[source])
    assert len(calls) == 1


def test_stage_input_change_during_execution_never_creates_receipt(tmp_path, monkeypatch):
    run = campaign(tmp_path)
    source, output = tmp_path / "model.gguf", tmp_path / "scores.json"
    source.write_bytes(b"original")

    def execute(*args, **kwargs):
        output.write_text("complete")
        source.write_bytes(b"changed while scoring")

    monkeypatch.setitem(run.run.__func__.__globals__, "run_process", execute)
    with pytest.raises(ValueError, match="changed during execution"):
        run.run("fixture", ["fixture"], output, inputs=[source])
    assert not (run.root / "campaign-fixture.json").exists()


def test_final_freeze_cannot_be_replaced_on_resume(tmp_path, monkeypatch):
    run = campaign(tmp_path)
    freeze = run.root / "final-freeze.json"
    freeze.write_text('{"rule": "already sealed"}')

    def train(model, seed, *values):
        path = run.root / f"{model}-{seed}.gguf"
        path.write_bytes(f"{model}-{seed}".encode())
        run.dev_passed[model].append({"seed": seed, "model": str(path), "diagnostic": None})

    monkeypatch.setattr(run, "train_seed", train)
    monkeypatch.setattr(run, "evaluate", lambda *a, **kw: pytest.fail("changed final freeze must stop evaluation"))
    with pytest.raises(ValueError, match="final freeze changed"):
        run.finish()
    assert json.loads(freeze.read_text()) == {"rule": "already sealed"}
