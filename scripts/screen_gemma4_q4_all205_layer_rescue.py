"""Rank all-205 layer damage by restoring one Q4 layer at a time on train rows."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_code_runs import checked_code_fit_chain
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_ternary_fit import FrozenHardLayerFitLinear, FrozenTritCodeLinear
from openternary.services.identity import snapshot_identity
from scripts.audit_gemma4_q4_all205_global_loss import checked_all205
from scripts.train_gemma4_q4_incremental_fullkl import checked_partition, score_rows, verified_latent


def layer_groups(names: list[str]) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = defaultdict(list)
    for name in names:
        matched = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(?:mlp|self_attn)\.[^.]+", name)
        if matched is None:
            raise ValueError(f"noncanonical projection module: {name}")
        groups[int(matched.group(1))].append(name)
    if len(groups) != 35 or sum(map(len, groups.values())) != 205 or sorted(groups) != list(range(35)):
        raise ValueError("incomplete 35-layer/205-projection inventory")
    return dict(sorted(groups.items()))


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-package-dir", type=Path, required=True)
    parser.add_argument("--teacher-cache-dir", type=Path, required=True)
    parser.add_argument("--teacher-preflight", type=Path, required=True)
    parser.add_argument("--projection-cache-dir", type=Path, required=True)
    parser.add_argument("--fit-run-dir", type=Path, required=True)
    parser.add_argument("--base-code-fit-run-dir", type=Path, action="append", default=[])
    parser.add_argument("--base-code-fit-teacher-cache-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=4)
    parser.add_argument("--schedule-train-rows", type=int, default=32)
    parser.add_argument("--schedule-selection-rows", type=int, default=8)
    parser.add_argument("--nll-weight", type=float, default=0.1)
    parser.add_argument("--site-layer", type=int)
    args = parser.parse_args()
    if (
        args.output_dir.exists() or not 1 <= args.train_rows <= 32 or not 0 <= args.nll_weight <= 1
        or (args.base_code_fit_teacher_cache_dir
            and len(args.base_code_fit_teacher_cache_dir) != len(args.base_code_fit_run_dir))
        or (args.site_layer is not None and args.site_layer not in range(35))
    ):
        raise ValueError("invalid layer rescue screen settings or existing output")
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
    train, _, _ = checked_partition(
        teacher, preflight, args.schedule_train_rows, args.schedule_selection_rows
    )
    rows = train[: args.train_rows]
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
        args.base_code_fit_run_dir, source_identity=source_identity,
        teacher_path=teacher_path, projection=projection, fit_progress=progress,
        teacher_paths=[directory.resolve(strict=True) / "manifest.json"
                       for directory in args.base_code_fit_teacher_cache_dir]
        if args.base_code_fit_teacher_cache_dir else None,
    )
    groups = layer_groups(projection["targets"])
    args.output_dir.mkdir(parents=False)
    report = {
        "status": "IN_PROGRESS_TRAIN_SIDE_LAYER_RESCUE_ONLY",
        "source_identity": source_identity,
        "teacher_manifest_sha256": sha256_file(teacher_path),
        "teacher_preflight_sha256": sha256_file(args.teacher_preflight),
        "projection_manifest_sha256": sha256_file(projection_path),
        "fit_progress_sha256": sha256_file(progress_path),
        "train_ids": [row["id"] for row in rows],
        "schedule_split": {"train": args.schedule_train_rows, "selection": args.schedule_selection_rows},
        "nll_weight": args.nll_weight,
        "base_code_fits": [
            {"index": index, **{key: value for key, value in evidence.items() if key != "audit"}}
            for index, (_, evidence) in code_fits.items()
        ],
        "site_layer": args.site_layer,
        "layers": [],
        "final_test": "SEALED_NOT_ACCESSED",
    }
    atomic_json(args.output_dir / "progress.json", report)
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
    report["bridge"] = load_q4_text_weights(model, gguf, expected_sha256=teacher["teacher_gguf_sha256"])
    report["baseline_q4"] = score_rows(model, teacher_dir, rows, role="q4_train", nll_weight=args.nll_weight)
    if report["baseline_q4"]["mean_kl_t2"] > 0.01:
        raise ValueError("restored Q4 teacher does not replay cached logits")
    originals = {}
    hard = {}
    for index, name in enumerate(projection["targets"]):
        latent, rotation, seed, _ = verified_latent(fit_run, projection, index, source_identity)
        original = model.get_submodule(name)
        if not isinstance(original, torch.nn.Linear) or original.weight.shape != latent.shape:
            raise ValueError(f"target shape mismatch: {index}")
        originals[name] = original.cpu()
        if index in code_fits:
            logits, _ = code_fits[index]
            wrapper = FrozenTritCodeLinear(
                latent.to("cuda:0"), logits.to("cuda:0"), name=name, rotation=rotation, seed=seed
            ).eval()
        else:
            wrapper = FrozenHardLayerFitLinear(latent.to("cuda:0"), name=name, rotation=rotation, seed=seed).eval()
        hard[name] = wrapper
        parent, role = name.rsplit(".", 1)
        model.get_submodule(parent).set_submodule(role, wrapper)
        if (index + 1) % 25 == 0 or index == 204:
            print(json.dumps({"installed": index + 1, "of": 205}), flush=True)
    report["baseline_all205"] = score_rows(model, teacher_dir, rows, role="all205_train", nll_weight=args.nll_weight)
    all205 = report["baseline_all205"]["mean_selection_objective"]
    experiments = (
        [(args.site_layer, [name]) for name in groups[args.site_layer]]
        if args.site_layer is not None else list(groups.items())
    )
    for layer, names in experiments:
        for name in names:
            parent, role = name.rsplit(".", 1)
            model.get_submodule(parent).set_submodule(role, originals[name].to("cuda:0"))
        try:
            scored = score_rows(model, teacher_dir, rows, role=f"q4_rescue_layer_{layer}", nll_weight=args.nll_weight)
        finally:
            for name in names:
                parent, role = name.rsplit(".", 1)
                model.get_submodule(parent).set_submodule(role, hard[name])
                originals[name].cpu()
        entry = {
            "layer": layer,
            "site": names[0] if args.site_layer is not None else None,
            "modules": names,
            "score": scored,
            "objective_recovery": all205 - scored["mean_selection_objective"],
        }
        report["layers"].append(entry)
        atomic_json(args.output_dir / "progress.json", report)
        print(json.dumps({"layer": layer, "site": entry["site"],
                          "objective_recovery": entry["objective_recovery"]}), flush=True)
    report["status"] = "COMPLETE_TRAIN_SIDE_LAYER_RESCUE_ONLY_NO_TERNARY_EXPORT"
    report["ranked"] = [
        row["site"] if args.site_layer is not None else row["layer"]
        for row in sorted(report["layers"], key=lambda item: item["objective_recovery"], reverse=True)
    ]
    atomic_json(args.output_dir / "progress.json", report)
    print(json.dumps({"status": report["status"], "top": report["ranked"][:8]}), flush=True)


if __name__ == "__main__":
    main()
