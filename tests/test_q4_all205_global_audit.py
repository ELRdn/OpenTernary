"""All-205 train audit must reject a partial or reordered latent inventory."""

from __future__ import annotations

import copy
import json
import shutil

import pytest
import torch
from safetensors.torch import save_file

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_code_runs import checked_code_fit, checked_code_fit_chain
from scripts.audit_gemma4_q4_all205_global_loss import checked_all205, checked_fresh_train_cache


def test_checked_all205_requires_exact_converged_inventory(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    names = [f"layer.{index}" for index in range(205)]
    cache = {"path": manifest, "targets": names}
    source = {"fingerprint": "frozen"}
    progress = {
        "status": "COMPLETE_LATENT_ONLY",
        "source_identity": source,
        "cache_manifest_sha256": sha256_file(manifest),
        "targets": [
            {"index": index, "module": name, "status": "STRICT_CONVERGED_LATENT_ONLY"}
            for index, name in enumerate(names)
        ],
    }
    checked_all205(progress, cache, source)
    for mutation in ("missing", "reorder", "not_converged", "source"):
        changed = copy.deepcopy(progress)
        if mutation == "missing":
            changed["targets"].pop()
        elif mutation == "reorder":
            changed["targets"][0], changed["targets"][1] = changed["targets"][1], changed["targets"][0]
        elif mutation == "not_converged":
            changed["targets"][42]["status"] = "IN_PROGRESS"
        else:
            changed["source_identity"] = {"fingerprint": "other"}
        with pytest.raises(ValueError, match="all-205 fit"):
            checked_all205(changed, cache, source)


def test_fresh_train_audit_rejects_reused_rows_and_teacher_mismatch() -> None:
    source = {"fingerprint": "model"}
    old = {"teacher_gguf_sha256": "gguf", "data_sha256": "data", "rows": [{"id": "old"}]}
    rows = [
        {"id": f"{language}-{kind}-{index}", "language": language, "kind": kind}
        for language in ("en", "ja")
        for kind in ("text", "chat")
        for index in range(4)
    ]
    fresh = {
        "status": "COMPLETE",
        "split": "train",
        "full_vocab_logits_cached": True,
        "source_identity": source,
        "teacher_gguf_sha256": "gguf",
        "data_sha256": "data",
        "rows": rows,
    }
    assert checked_fresh_train_cache(fresh, old, source) == rows
    reused = copy.deepcopy(fresh)
    reused["rows"][0]["id"] = "old"
    with pytest.raises(ValueError, match="partition"):
        checked_fresh_train_cache(reused, old, source)
    wrong_teacher = copy.deepcopy(fresh)
    wrong_teacher["teacher_gguf_sha256"] = "other"
    with pytest.raises(ValueError, match="provenance"):
        checked_fresh_train_cache(wrong_teacher, old, source)


def test_saved_code_fit_requires_same_q4_base_and_all_204_fixed_latents(tmp_path) -> None:
    teacher = tmp_path / "teacher.json"
    projection_path = tmp_path / "projection.json"
    teacher.write_text("{}", encoding="utf-8")
    projection_path.write_text("{}", encoding="utf-8")
    names = [f"layer.{index}" for index in range(205)]
    projection = {"path": projection_path, "targets": names, "teacher_gguf_sha256": "a" * 64}
    source = {"fingerprint": "same"}
    fit = {"targets": [{"index": index, "selected_latent_sha256": f"latent-{index}"} for index in range(205)]}
    run = tmp_path / "run"
    run.mkdir()
    selected = run / "selected_code_logits.safetensors"
    save_file({"code_logits_fp32": torch.zeros(2, 128)}, str(selected))
    identity = {
        "parameterization": "codes",
        "base_text_weights": "gguf_q4_restored",
        "base_bridge": {"gguf_sha256": "a" * 64},
        "source_identity": source,
        "teacher_cache_manifest_sha256": sha256_file(teacher),
        "projection_cache_manifest_sha256": sha256_file(projection_path),
        "target_index": 48,
        "target_module": names[48],
        "target_latent_sha256": "latent-48",
        "base": [{"index": index, "latent_sha256": f"latent-{index}"} for index in range(205) if index != 48],
        "config": {"code_initial_margin": 0.55, "nll_weight": 0.1},
    }
    progress = {
        "status": "COMPLETE_CODES_PROBE_ONLY_NO_EXPORT",
        "best_update": 128,
        "selection": [{"update": 128, "mean_selection_objective": 2.0}],
        "selected_convergence": {"code_domain": [-1, 0, 1]},
        "selected_parameter_file": selected.name,
        "selected_parameter_sha256": sha256_file(selected),
        "audit": {"rows": []},
    }
    (run / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
    (run / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
    index, logits, evidence = checked_code_fit(
        run, source_identity=source, teacher_path=teacher, projection=projection, fit_progress=fit
    )
    assert index == 48 and logits.shape == (2, 128) and evidence["margin"] == 0.55
    second = tmp_path / "second"
    shutil.copytree(run, second)
    second_identity = copy.deepcopy(identity)
    second_identity["target_index"] = 160
    second_identity["target_module"] = names[160]
    second_identity["target_latent_sha256"] = "latent-160"
    second_identity["base"] = [{"index": item, "latent_sha256": f"latent-{item}"} for item in range(205) if item != 160]
    second_identity["base_code_fits"] = [{"index": 48, "selected_sha256": evidence["selected_sha256"]}]
    (second / "identity.json").write_text(json.dumps(second_identity), encoding="utf-8")
    chain_args = {
        "source_identity": source,
        "teacher_path": teacher,
        "projection": projection,
        "fit_progress": fit,
    }
    assert list(checked_code_fit_chain([run, second], **chain_args)) == [48, 160]
    with pytest.raises(ValueError, match="parent chain"):
        checked_code_fit_chain([second, run], **chain_args)
    with pytest.raises(ValueError, match="duplicate"):
        checked_code_fit_chain([run, run], **chain_args)
    other_teacher = tmp_path / "other_teacher.json"
    other_teacher.write_text('{"new": true}', encoding="utf-8")
    second_identity["teacher_cache_manifest_sha256"] = sha256_file(other_teacher)
    (second / "identity.json").write_text(json.dumps(second_identity), encoding="utf-8")
    assert list(checked_code_fit_chain([run, second], teacher_paths=[teacher, other_teacher], **chain_args)) == [
        48,
        160,
    ]
    with pytest.raises(ValueError, match="provenance"):
        checked_code_fit_chain([run, second], **chain_args)
    with pytest.raises(ValueError, match="count"):
        checked_code_fit_chain([run, second], teacher_paths=[teacher], **chain_args)
    second_identity["base_code_fits"][0]["selected_sha256"] = "wrong"
    (second / "identity.json").write_text(json.dumps(second_identity), encoding="utf-8")
    with pytest.raises(ValueError, match="parent chain"):
        checked_code_fit_chain([run, second], teacher_paths=[teacher, other_teacher], **chain_args)
    identity["base"][0]["latent_sha256"] = "wrong"
    (run / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        checked_code_fit(run, source_identity=source, teacher_path=teacher, projection=projection, fit_progress=fit)
