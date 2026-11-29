"""Audit all 205 converged latents against Q4 logits on unused train rows.

The result is a full-model diagnostic. It never saves ternary codes or GGUF.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_code_runs import checked_code_fit_chain
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_ternary_fit import FrozenHardLayerFitLinear, TrainableTritCodeLinear
from openternary.services.identity import snapshot_identity
from scripts.train_gemma4_q4_incremental_fullkl import checked_partition, score_rows, verified_latent


def checked_all205(progress: dict, projection_cache: dict, source_identity: dict) -> None:
    targets = progress.get("targets")
    if (
        progress.get("status") != "COMPLETE_LATENT_ONLY"
        or progress.get("source_identity") != source_identity
        or progress.get("cache_manifest_sha256") != sha256_file(projection_cache["path"])
        or not isinstance(targets, list)
        or len(targets) != 205
        or [entry.get("index") for entry in targets] != list(range(205))
        or [entry.get("module") for entry in targets] != projection_cache.get("targets")
        or any(entry.get("status") != "STRICT_CONVERGED_LATENT_ONLY" for entry in targets)
    ):
        raise ValueError("all-205 fit provenance or convergence mismatch")


def checked_fresh_train_cache(fresh: dict, original: dict, source_identity: dict) -> list[dict]:
    rows = fresh.get("rows")
    original_rows = original.get("rows", [])
    if (
        fresh.get("status") != "COMPLETE"
        or fresh.get("split") != "train"
        or fresh.get("full_vocab_logits_cached") is not True
        or fresh.get("source_identity") != source_identity
        or fresh.get("teacher_gguf_sha256") != original.get("teacher_gguf_sha256")
        or fresh.get("data_sha256") != original.get("data_sha256")
        or not isinstance(rows, list) or len(rows) != 16
        or len({row.get("id") for row in rows}) != len(rows)
        or {row.get("id") for row in rows} & {row.get("id") for row in original_rows}
        or Counter((row.get("language"), row.get("kind")) for row in rows)
        != {("en", "text"): 4, ("ja", "text"): 4, ("en", "chat"): 4, ("ja", "chat"): 4}
    ):
        raise ValueError("fresh Q4 train audit cache provenance or partition mismatch")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-package-dir", type=Path, required=True)
    parser.add_argument("--teacher-cache-dir", type=Path, required=True)
    parser.add_argument("--teacher-preflight", type=Path, required=True)
    parser.add_argument("--projection-cache-dir", type=Path, required=True)
    parser.add_argument("--fit-run-dir", type=Path, required=True)
    parser.add_argument("--code-fit-run-dir", type=Path, action="append", default=[])
    parser.add_argument("--code-fit-teacher-cache-dir", type=Path, action="append", default=[])
    parser.add_argument("--schedule-train-rows", type=int, default=32)
    parser.add_argument("--schedule-selection-rows", type=int, default=8)
    parser.add_argument("--fresh-audit-cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (
        args.code_fit_teacher_cache_dir
        and len(args.code_fit_teacher_cache_dir) != len(args.code_fit_run_dir)
    ):
        raise ValueError("existing audit output or code-fit teacher path count mismatch")
    source = args.source.resolve(strict=True)
    gguf = args.gguf.resolve(strict=True)
    teacher_dir = args.teacher_cache_dir.resolve(strict=True)
    projection_dir = args.projection_cache_dir.resolve(strict=True)
    fit_run = args.fit_run_dir.resolve(strict=True)
    source_identity = snapshot_identity(source)
    teacher_path = teacher_dir / "manifest.json"
    projection_path = projection_dir / "manifest.json"
    progress_path = fit_run / "progress.json"
    teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
    preflight = json.loads(args.teacher_preflight.read_text(encoding="utf-8"))
    projection = json.loads(projection_path.read_text(encoding="utf-8"))
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    projection["path"] = projection_path
    _, _, audit = checked_partition(
        teacher, preflight, args.schedule_train_rows, args.schedule_selection_rows
    )
    audit_dir = teacher_dir
    fresh_audit_path = None
    if args.fresh_audit_cache_dir is not None:
        audit_dir = args.fresh_audit_cache_dir.resolve(strict=True)
        fresh_audit_path = audit_dir / "manifest.json"
        fresh = json.loads(fresh_audit_path.read_text(encoding="utf-8"))
        audit = checked_fresh_train_cache(fresh, teacher, source_identity)
    if (
        teacher.get("source_identity") != source_identity
        or projection.get("source_identity") != source_identity
        or projection.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or projection.get("target_count") != 205
        or projection.get("teacher_gguf_sha256") != teacher.get("teacher_gguf_sha256")
    ):
        raise ValueError("Q4 teacher/projection provenance mismatch")
    checked_all205(progress, projection, source_identity)
    code_fits = checked_code_fit_chain(
        args.code_fit_run_dir, source_identity=source_identity, teacher_path=teacher_path,
        projection=projection, fit_progress=progress,
        teacher_paths=[directory.resolve(strict=True) / "manifest.json"
                       for directory in args.code_fit_teacher_cache_dir]
        if args.code_fit_teacher_cache_dir else None,
    )
    sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, gguf, expected_sha256=teacher["teacher_gguf_sha256"])
    baseline = score_rows(model, audit_dir, audit, role="q4_audit", nll_weight=1.0)
    if baseline["mean_kl_t2"] > 0.01:
        raise ValueError("restored Q4 teacher does not replay its cached logits")
    installed = []
    for index in range(205):
        latent, rotation, seed, digest = verified_latent(fit_run, projection, index, source_identity)
        name = projection["targets"][index]
        original = model.get_submodule(name)
        if not isinstance(original, torch.nn.Linear) or original.weight.shape != latent.shape:
            raise ValueError(f"target shape mismatch: {index}")
        parent, role = name.rsplit(".", 1)
        if index in code_fits:
            logits, evidence = code_fits[index]
            wrapper = TrainableTritCodeLinear(
                latent.to("cuda:0"), name=name, rotation=rotation, seed=seed, initial_margin=evidence["margin"]
            ).to("cuda:0")
            if logits.shape != wrapper.code_logits.shape:
                raise ValueError("saved code logits shape mismatch")
            with torch.no_grad():
                wrapper.code_logits.copy_(logits.to("cuda:0"))
            wrapper.eval()
        else:
            wrapper = FrozenHardLayerFitLinear(latent.to("cuda:0"), name=name, rotation=rotation, seed=seed).eval()
        model.get_submodule(parent).set_submodule(role, wrapper)
        installed.append({"index": index, "module": name, "rotation": rotation, "latent_sha256": digest})
        if (index + 1) % 25 == 0 or index == 204:
            print(json.dumps({"installed": index + 1, "of": 205}), flush=True)
    candidate = score_rows(model, audit_dir, audit, role="all205_audit", nll_weight=1.0)
    if code_fits and fresh_audit_path is None:
        recorded = list(code_fits.values())[-1][1]["audit"]
        if (
            [row["id"] for row in candidate["rows"]] != [row["id"] for row in recorded["rows"]]
            or any(
                not math.isclose(actual[metric], saved[metric], rel_tol=1e-4, abs_tol=1e-4)
                for actual, saved in zip(candidate["rows"], recorded["rows"], strict=True)
                for metric in ("kl_t2", "causal_nll")
            )
        ):
            raise ValueError("saved code-fit audit did not replay")
    result = {
        "status": (
            "ALL205_Q4_BASE_FRESH_TRAIN_AUDIT_ONLY_NO_TERNARY_EXPORT" if fresh_audit_path else
            "ALL205_Q4_BASE_CODE_REPLAY_AUDIT_ONLY_NO_TERNARY_EXPORT" if code_fits
            else "ALL205_Q4_BASE_GLOBAL_TRAIN_AUDIT_ONLY_NO_TERNARY_EXPORT"
        ),
        "source_identity": source_identity,
        "bridge": bridge,
        "teacher_manifest_sha256": sha256_file(teacher_path),
        "audit_teacher_manifest_sha256": sha256_file(fresh_audit_path) if fresh_audit_path else sha256_file(teacher_path),
        "teacher_preflight_sha256": sha256_file(args.teacher_preflight),
        "projection_manifest_sha256": sha256_file(projection_path),
        "fit_progress_sha256": sha256_file(progress_path),
        "audit_ids": [row["id"] for row in audit],
        "installed": installed,
        "baseline_q4": baseline,
        "candidate_all205": candidate,
        "code_fits": [
            {"index": index, **{key: value for key, value in evidence.items() if key != "audit"}}
            for index, (_, evidence) in code_fits.items()
        ],
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "q4": baseline["mean_kl_t2"],
                      "all205": candidate["mean_kl_t2"]}), flush=True)


if __name__ == "__main__":
    main()
