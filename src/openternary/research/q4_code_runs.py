"""Verify saved preternary code-logit probes before reuse in Q4 experiments."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.research.global_ternary.contracts import sha256_file


def checked_code_fit(
    run: Path, *, source_identity: dict, teacher_path: Path, projection: dict, fit_progress: dict
) -> tuple[int, torch.Tensor, dict]:
    run = run.resolve(strict=True)
    identity_path = run / "identity.json"
    progress_path = run / "progress.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    index = identity.get("target_index")
    if not isinstance(index, int) or not 0 <= index < 205:
        raise ValueError("invalid code-fit target index")
    expected_base = {
        item["index"]: item["selected_latent_sha256"] for item in fit_progress["targets"] if item["index"] != index
    }
    recorded_base = identity.get("base", [])
    best_update = progress.get("best_update")
    best_selection = [row for row in progress.get("selection", []) if row.get("update") == best_update]
    if (
        identity.get("parameterization") != "codes"
        or identity.get("base_text_weights") != "gguf_q4_restored"
        or identity.get("base_bridge", {}).get("gguf_sha256") != projection.get("teacher_gguf_sha256")
        or identity.get("source_identity") != source_identity
        or identity.get("teacher_cache_manifest_sha256") != sha256_file(teacher_path)
        or identity.get("projection_cache_manifest_sha256") != sha256_file(projection["path"])
        or identity.get("target_module") != projection["targets"][index]
        or identity.get("target_latent_sha256") != fit_progress["targets"][index]["selected_latent_sha256"]
        or len(recorded_base) != 204
        or {item["index"]: item["latent_sha256"] for item in recorded_base} != expected_base
        or progress.get("status") != "COMPLETE_CODES_PROBE_ONLY_NO_EXPORT"
        or progress.get("selected_convergence", {}).get("code_domain") != [-1, 0, 1]
        or not isinstance(best_update, int)
        or best_update < 1
        or len(best_selection) != 1
        or not isinstance(best_selection[0].get("mean_selection_objective"), (int, float))
        or not 0.5 < identity.get("config", {}).get("code_initial_margin", 0) < 1
        or not isinstance(identity.get("base_code_fits", []), list)
    ):
        raise ValueError("code-fit provenance mismatch")
    selected_path = run / progress["selected_parameter_file"]
    if selected_path.resolve().parent != run or sha256_file(selected_path) != progress["selected_parameter_sha256"]:
        raise ValueError("code-fit selected parameter SHA mismatch")
    with safe_open(str(selected_path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"code_logits_fp32"}:
            raise ValueError("unexpected code-fit tensor contents")
        logits = handle.get_tensor("code_logits_fp32")
    if logits.dtype != torch.float32 or logits.ndim != 2 or not bool(torch.isfinite(logits).all()):
        raise ValueError("invalid saved code logits")
    return (
        index,
        logits,
        {
            "teacher_manifest_sha256": sha256_file(teacher_path),
            "identity_sha256": sha256_file(identity_path),
            "progress_sha256": sha256_file(progress_path),
            "selected_sha256": sha256_file(selected_path),
            "audit": progress["audit"],
            "margin": identity["config"]["code_initial_margin"],
            "base_code_fits": identity.get("base_code_fits", []),
            "selection_objective": best_selection[0]["mean_selection_objective"],
            "nll_weight": identity["config"]["nll_weight"],
        },
    )


def checked_code_fit_chain(
    runs: list[Path],
    *,
    source_identity: dict,
    teacher_path: Path,
    projection: dict,
    fit_progress: dict,
    teacher_paths: list[Path] | None = None,
) -> dict[int, tuple[torch.Tensor, dict]]:
    """Load code probes in dependency order, rejecting missing or mismatched parents."""
    fits: dict[int, tuple[torch.Tensor, dict]] = {}
    if teacher_paths is not None and len(teacher_paths) != len(runs):
        raise ValueError("code-fit teacher path count mismatch")
    for position, run in enumerate(runs):
        index, logits, evidence = checked_code_fit(
            run,
            source_identity=source_identity,
            teacher_path=teacher_paths[position] if teacher_paths is not None else teacher_path,
            projection=projection,
            fit_progress=fit_progress,
        )
        if index in fits:
            raise ValueError("duplicate code-fit target index")
        parents = evidence["base_code_fits"]
        if not isinstance(parents, list) or any(not isinstance(item, dict) for item in parents):
            raise ValueError("invalid code-fit parent chain")
        recorded = {item.get("index"): item.get("selected_sha256") for item in parents}
        expected = {parent: item[1]["selected_sha256"] for parent, item in fits.items()}
        if len(recorded) != len(parents) or recorded != expected:
            raise ValueError("code-fit parent chain mismatch")
        fits[index] = (logits, evidence)
    return fits
