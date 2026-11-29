"""Train one latent against full Q4 logits with a frozen partial hard-ternary base.

Research-only FP32 latent output. Selection uses train rows; audit rows are opened
once after selection. No packed weights or GGUF are created.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.quant.logit_ste import hard_logit_codes
from openternary.research.full_kl import causal_nll, full_kl_chunked
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_code_runs import checked_code_fit
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_ternary_fit import (
    FixedTritScaleLinear,
    FrozenHardLayerFitLinear,
    FrozenTritCodeLinear,
    LayerFitLinear,
    TrainableTritCodeLinear,
    pull_latent_toward_g128,
)
from openternary.research.ternary_convergence import nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_partition(manifest: dict, preflight: dict, train_rows: int, selection_rows: int) -> tuple[list, list, list]:
    rows = manifest.get("rows")
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("split") != "train"
        or manifest.get("full_vocab_logits_cached") is not True
        or preflight.get("status") != "PREFLIGHT_ONLY_NO_GPU_CACHE"
        or not isinstance(rows, list)
        or len(rows) != len(preflight.get("train", [])) + len(preflight.get("selection", [])) + len(preflight.get("audit", []))
        or len(preflight["train"]) != train_rows
        or len(preflight["selection"]) != selection_rows
        or not preflight["audit"]
        or manifest.get("data_sha256") != preflight.get("data_sha256")
        or [row["id"] for row in rows]
        != [row["id"] for role in ("train", "selection", "audit") for row in preflight[role]]
        or len({row["id"] for row in rows}) != len(rows)
    ):
        raise ValueError("Q4 teacher train/selection/audit partition mismatch")
    return rows[:train_rows], rows[train_rows : train_rows + selection_rows], rows[train_rows + selection_rows :]


def verified_latent(run: Path, cache: dict, index: int, source_identity: dict) -> tuple[torch.Tensor, str, int, str]:
    progress_path = run / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if (
        progress.get("status") != "COMPLETE_LATENT_ONLY"
        or progress.get("source_identity") != source_identity
        or not 0 <= index < len(cache["targets"])
        or progress.get("cache_manifest_sha256") != sha256_file(cache["path"])
    ):
        raise ValueError(f"fit provenance mismatch: {run}")
    targets = [target for target in progress["targets"] if target.get("index") == index]
    if len(targets) != 1:
        raise ValueError(f"target index absent or duplicated: {index}")
    target = targets[0]
    name = cache["targets"][index]
    filename = target.get("selected_latent_file")
    if target.get("module") != name or target.get("status") != "STRICT_CONVERGED_LATENT_ONLY" or not filename:
        raise ValueError(f"target is not converged: {index}")
    path = run / filename
    if path.resolve().parent != run.resolve() or sha256_file(path) != target["selected_latent_sha256"]:
        raise ValueError(f"latent SHA mismatch: {index}")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        if set(weights.keys()) != {"latent_fp32"}:
            raise ValueError(f"unexpected latent contents: {index}")
        latent = weights.get_tensor("latent_fp32")
    if latent.dtype != torch.float32 or latent.ndim != 2 or not bool(torch.isfinite(latent).all()):
        raise ValueError(f"invalid latent: {index}")
    return latent, target["selected_rotation"], progress.get("rotation_seed", 42), target["selected_latent_sha256"]


def load_row(cache_dir: Path, row: dict) -> tuple[torch.Tensor, torch.Tensor]:
    path = cache_dir / row["file"]
    if path.resolve().parent != cache_dir.resolve() or sha256_file(path) != row["sha256"]:
        raise ValueError("Q4 teacher shard SHA mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        ids = handle.get_tensor("input_ids").long()
        teacher = handle.get_tensor("logits_fp16")
    if ids.ndim != 1 or teacher.shape != (len(ids), 262144) or not bool(torch.isfinite(teacher).all()):
        raise ValueError("invalid Q4 teacher row")
    return ids, teacher


def row_losses(model, cache_dir: Path, row: dict, *, grad: bool, nll_weight: float) -> tuple[torch.Tensor, torch.Tensor | None]:
    ids, teacher = load_row(cache_dir, row)
    ids = ids.unsqueeze(0).to("cuda:0")
    teacher = teacher.float().unsqueeze(0)
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits.float()
        mask = torch.ones(ids.shape, dtype=torch.float32, device="cuda:0")
        kl = full_kl_chunked(logits, teacher, mask)
        nll = causal_nll(logits, ids) if nll_weight > 0 else None
    if not bool(torch.isfinite(kl)):
        raise ValueError("nonfinite full-vocabulary KL")
    if nll is not None and not bool(torch.isfinite(nll)):
        raise ValueError("nonfinite causal NLL")
    return kl, nll


@torch.no_grad()
def score_rows(model, cache_dir: Path, rows: list[dict], *, role: str, nll_weight: float) -> dict:
    model.eval()
    values = []
    for index, row in enumerate(rows):
        kl_tensor, nll_tensor = row_losses(model, cache_dir, row, grad=False, nll_weight=nll_weight)
        kl = float(kl_tensor)
        nll = float(nll_tensor) if nll_tensor is not None else None
        values.append({"id": row["id"], "kl_t2": kl, "causal_nll": nll, "tokens": row["tokens"]})
        print(json.dumps({"role": role, "row": index + 1, "of": len(rows), "kl_t2": kl, "causal_nll": nll}), flush=True)
    mean_kl = sum(row["kl_t2"] for row in values) / len(values)
    mean_nll = sum(row["causal_nll"] for row in values) / len(values) if nll_weight > 0 else None
    return {"mean_kl_t2": mean_kl, "mean_causal_nll": mean_nll,
            "mean_selection_objective": mean_kl + nll_weight * mean_nll if mean_nll is not None else mean_kl,
            "rows": values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--q4-base-gguf", type=Path)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--teacher-cache-dir", type=Path, required=True)
    parser.add_argument("--teacher-preflight", type=Path, required=True)
    parser.add_argument("--projection-cache-dir", type=Path, required=True)
    parser.add_argument("--target-run-dir", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--base-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--base-cache-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--base-indices-per-run", nargs="+", required=True)
    parser.add_argument("--base-code-fit-run-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--base-code-fit-teacher-cache-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--warm-start-code-fit-run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--selection-rows", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--selection-every", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--parameterization", choices=("latent", "scale", "codes"), default="latent")
    parser.add_argument("--code-initial-margin", type=float, default=0.55)
    parser.add_argument("--proximity-weight", type=float, required=True)
    parser.add_argument("--nll-weight", type=float, default=0.0)
    parser.add_argument("--proximal-pull", type=float, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        args.output_dir.exists() or args.train_rows < 1 or args.selection_rows < 1
        or args.updates < 1 or args.selection_every < 1 or args.max_seconds < 1
        or not 0 < args.learning_rate < 0.01 or not math.isfinite(args.proximity_weight)
        or args.proximity_weight < 0 or not math.isfinite(args.nll_weight) or args.nll_weight < 0
        or not 0 <= args.proximal_pull < 1
        or (args.parameterization in {"scale", "codes"} and args.proximal_pull != 0)
        or not 0.5 < args.code_initial_margin < 1
        or not 0 < args.gpu_memory_fraction <= 0.95
        or len(args.base_runs) != len(args.base_indices_per_run)
        or len(args.base_runs) != len(args.base_cache_dirs)
        or (args.base_code_fit_teacher_cache_dirs
            and len(args.base_code_fit_teacher_cache_dirs) != len(args.base_code_fit_run_dirs))
        or (args.gguf_package_dir is not None and args.q4_base_gguf is None)
    ):
        raise ValueError("invalid incremental KL experiment configuration")
    source = args.source.resolve(strict=True)
    teacher_dir = args.teacher_cache_dir.resolve(strict=True)
    projection_dir = args.projection_cache_dir.resolve(strict=True)
    source_identity = snapshot_identity(source)
    teacher_manifest = json.loads((teacher_dir / "manifest.json").read_text(encoding="utf-8"))
    preflight = json.loads(args.teacher_preflight.read_text(encoding="utf-8"))
    train, selection, audit = checked_partition(
        teacher_manifest, preflight, args.train_rows, args.selection_rows
    )
    if (
        teacher_manifest.get("source_identity") != source_identity
        or preflight.get("source_identity") != source_identity
    ):
        raise ValueError("Q4 teacher source identity mismatch")
    if args.q4_base_gguf is not None and (
        not isinstance(teacher_manifest.get("teacher_gguf_sha256"), str)
        or len(teacher_manifest["teacher_gguf_sha256"]) != 64
    ):
        raise ValueError("Q4 teacher GGUF SHA missing")
    projection_path = projection_dir / "manifest.json"
    projection_cache = json.loads(projection_path.read_text(encoding="utf-8"))
    projection_cache["path"] = projection_path
    if (
        projection_cache.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
        or projection_cache.get("source_identity") != source_identity
        or projection_cache.get("teacher_gguf_sha256") != teacher_manifest.get("teacher_gguf_sha256")
        or projection_cache.get("target_count") != 205
    ):
        raise ValueError("projection/Q4 teacher provenance mismatch")
    base = []
    for run, cache_dir, raw_indices in zip(
        args.base_runs, args.base_cache_dirs, args.base_indices_per_run, strict=True
    ):
        base_cache_path = cache_dir.resolve(strict=True) / "manifest.json"
        base_cache = json.loads(base_cache_path.read_text(encoding="utf-8"))
        base_cache["path"] = base_cache_path
        if (
            base_cache.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
            or base_cache.get("source_identity") != source_identity
            or base_cache.get("targets") != projection_cache["targets"]
            or base_cache.get("teacher_gguf_sha256") != projection_cache.get("teacher_gguf_sha256")
        ):
            raise ValueError("base/target projection cache mismatch")
        indices = [int(part) for part in raw_indices.split(",")]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("duplicate or missing base indices")
        for index in indices:
            latent, rotation, seed, digest = verified_latent(
                run.resolve(strict=True), base_cache, index, source_identity
            )
            base.append((index, latent, rotation, seed, digest))
    base_indices = [entry[0] for entry in base]
    if len(set(base_indices)) != len(base_indices) or args.target_index in base_indices:
        raise ValueError("base and target overlap")
    code_fits = {}
    if args.base_code_fit_run_dirs:
        if (
            len(args.base_runs) != 1
            or args.base_runs[0].resolve() != args.target_run_dir.resolve()
            or set(base_indices) != set(range(205)) - {args.target_index}
            or args.q4_base_gguf is None
        ):
            raise ValueError("code-fit reuse requires a complete Q4-based 204-site parent")
        fit_progress = json.loads((args.base_runs[0] / "progress.json").read_text(encoding="utf-8"))
        for position, code_run in enumerate(args.base_code_fit_run_dirs):
            code_teacher_path = (
                args.base_code_fit_teacher_cache_dirs[position].resolve(strict=True) / "manifest.json"
                if args.base_code_fit_teacher_cache_dirs else teacher_dir / "manifest.json"
            )
            index, logits, evidence = checked_code_fit(
                code_run, source_identity=source_identity, teacher_path=code_teacher_path,
                projection=projection_cache, fit_progress=fit_progress,
            )
            if index not in base_indices or index in code_fits:
                raise ValueError("duplicate or non-base code-fit override")
            code_fits[index] = (logits, evidence)
        for index, (_, evidence) in code_fits.items():
            for parent in evidence["base_code_fits"]:
                dependency = code_fits.get(parent.get("index"))
                if (
                    dependency is None or parent.get("index") == index
                    or parent.get("selected_sha256") != dependency[1]["selected_sha256"]
                ):
                    raise ValueError("code-fit parent chain mismatch")
    target_latent, target_rotation, target_seed, target_digest = verified_latent(
        args.target_run_dir.resolve(strict=True), projection_cache, args.target_index, source_identity
    )
    warm_code = None
    if args.warm_start_code_fit_run_dir is not None:
        if (
            args.parameterization != "codes" or args.q4_base_gguf is None or len(args.base_runs) != 1
            or args.base_runs[0].resolve() != args.target_run_dir.resolve()
            or set(base_indices) != set(range(205)) - {args.target_index}
        ):
            raise ValueError("code warm start requires a complete Q4-based 204-site parent")
        fit_progress = json.loads((args.target_run_dir / "progress.json").read_text(encoding="utf-8"))
        warm_index, logits, evidence = checked_code_fit(
            args.warm_start_code_fit_run_dir, source_identity=source_identity,
            teacher_path=teacher_dir / "manifest.json", projection=projection_cache, fit_progress=fit_progress,
        )
        expected_parents = {index: item[1]["selected_sha256"] for index, item in code_fits.items()}
        recorded_parents = {item["index"]: item["selected_sha256"] for item in evidence["base_code_fits"]}
        if (
            warm_index != args.target_index or recorded_parents != expected_parents
            or evidence["nll_weight"] != args.nll_weight
        ):
            raise ValueError("code warm-start parent or loss mismatch")
        warm_code = (logits, evidence)
    if args.dry_run:
        print(json.dumps({
            "status": "PREFLIGHT_ONLY_NO_GPU_TRAINING",
            "train_rows": len(train), "selection_rows": len(selection), "audit_rows": len(audit),
            "base_indices": base_indices, "target_index": args.target_index,
            "target_latent_sha256": target_digest,
            "teacher_gguf_sha256": teacher_manifest["teacher_gguf_sha256"],
            "base_code_indices": sorted(code_fits),
            "warm_start_code_sha256": warm_code[1]["selected_sha256"] if warm_code else None,
        }))
        return
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    if args.gguf_package_dir is not None:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    base_bridge = (
        load_q4_text_weights(
            model, args.q4_base_gguf, expected_sha256=teacher_manifest["teacher_gguf_sha256"]
        ) if args.q4_base_gguf is not None else None
    )
    model.requires_grad_(False)
    for index, latent, rotation, seed, _ in base:
        name = projection_cache["targets"][index]
        original = model.get_submodule(name)
        if not isinstance(original, torch.nn.Linear) or latent.shape != original.weight.shape:
            raise ValueError(f"base latent/module shape mismatch: {index}")
        parent, role = name.rsplit(".", 1)
        if index in code_fits:
            wrapper = FrozenTritCodeLinear(
                latent.to("cuda:0"), code_fits[index][0].to("cuda:0"), name=name, rotation=rotation, seed=seed
            ).eval()
        else:
            wrapper = FrozenHardLayerFitLinear(latent.to("cuda:0"), name=name, rotation=rotation, seed=seed).eval()
        model.get_submodule(parent).set_submodule(role, wrapper)
    target_name = projection_cache["targets"][args.target_index]
    original = model.get_submodule(target_name)
    if not isinstance(original, torch.nn.Linear) or target_latent.shape != original.weight.shape:
        raise ValueError("target latent/module shape mismatch")
    if args.parameterization == "latent":
        wrapper = LayerFitLinear(
            original.weight.detach().float(), name=target_name, rotation=target_rotation, seed=target_seed
        ).to("cuda:0")
        with torch.no_grad():
            wrapper.latent.copy_(target_latent.to("cuda:0"))
        wrapper.hardness = 1.0
        parameter = wrapper.latent
        initial_latent = parameter.detach().clone()
        _, initial_codes, _ = nearest_g128_ternary(initial_latent)
    elif args.parameterization == "scale":
        wrapper = FixedTritScaleLinear(
            target_latent.to("cuda:0"), name=target_name, rotation=target_rotation, seed=target_seed
        )
        parameter = wrapper.log_scales
        initial_latent = None
        initial_codes = wrapper.codes.detach().clone()
    else:
        wrapper = TrainableTritCodeLinear(
            target_latent.to("cuda:0"), name=target_name, rotation=target_rotation, seed=target_seed,
            initial_margin=args.code_initial_margin,
        )
        parameter = wrapper.code_logits
        initial_latent = None
        initial_codes = wrapper.initial_codes.detach().clone()
        if warm_code is not None:
            if warm_code[0].shape != parameter.shape:
                raise ValueError("warm-start code logit shape mismatch")
            with torch.no_grad():
                parameter.copy_(warm_code[0].to("cuda:0"))
                wrapper.initial_logits.copy_(parameter)
            initial_codes = wrapper.hard_codes().detach().clone()
    initial_parameter = parameter.detach().clone()
    parent, role = target_name.rsplit(".", 1)
    model.get_submodule(parent).set_submodule(role, wrapper)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    root = args.output_dir
    root.mkdir(parents=False)
    identity = {
        "source_identity": source_identity,
        "teacher_cache_manifest_sha256": sha256_file(teacher_dir / "manifest.json"),
        "teacher_preflight_sha256": sha256_file(args.teacher_preflight),
        "projection_cache_manifest_sha256": sha256_file(projection_path),
        "base": [{"index": index, "latent_sha256": digest} for index, _, _, _, digest in base],
        "base_code_fits": [
            {"index": index, "selected_sha256": evidence["selected_sha256"],
             "identity_sha256": evidence["identity_sha256"], "progress_sha256": evidence["progress_sha256"]}
            for index, (_, evidence) in sorted(code_fits.items())
        ],
        "warm_start_code_fit": (
            {key: value for key, value in warm_code[1].items() if key != "audit"} if warm_code else None
        ),
        "target_index": args.target_index,
        "target_module": target_name,
        "target_latent_sha256": target_digest,
        "target_rotation": target_rotation,
        "target_rotation_seed": target_seed,
        "parameterization": args.parameterization,
        "base_text_weights": "gguf_q4_restored" if base_bridge is not None else "source_qat_bf16",
        "base_bridge": base_bridge,
        "split": {"train": len(train), "selection": len(selection), "audit": len(audit)},
        "config": {"updates": args.updates, "selection_every": args.selection_every,
                   "learning_rate": args.learning_rate, "proximity_weight": args.proximity_weight,
                   "nll_weight": args.nll_weight, "code_initial_margin": args.code_initial_margin,
                   "gpu_memory_fraction": args.gpu_memory_fraction,
                   "proximal_pull": args.proximal_pull, "max_seconds": args.max_seconds},
        "final_test": "SEALED_NOT_ACCESSED",
    }
    atomic_json(root / "identity.json", identity)
    optimizer = torch.optim.AdamW([parameter], lr=args.learning_rate, weight_decay=0)
    progress = {"status": "IN_PROGRESS_RESEARCH_ONLY_NO_EXPORT", "updates": [], "selection": []}
    started = time.monotonic()
    try:
        initial_selection = score_rows(model, teacher_dir, selection, role="selection_initial", nll_weight=args.nll_weight)
        if warm_code is not None and not math.isclose(
            initial_selection["mean_selection_objective"], warm_code[1]["selection_objective"],
            rel_tol=1e-4, abs_tol=1e-4,
        ):
            raise ValueError("warm-start code fit did not replay its selection objective")
        progress["selection"].append({"update": 0, **initial_selection})
        atomic_json(root / "progress.json", progress)
        best_objective = initial_selection["mean_selection_objective"]
        best_update = 0
        best_parameter = initial_parameter.cpu().clone()
        for update in range(args.updates):
            if time.monotonic() - started > args.max_seconds:
                raise TimeoutError("incremental full-KL GPU budget reached")
            model.train()
            entry = train[update % len(train)]
            optimizer.zero_grad(set_to_none=True)
            step_started = time.monotonic()
            kl, nll = row_losses(model, teacher_dir, entry, grad=True, nll_weight=args.nll_weight)
            if args.parameterization == "latent":
                hard, _, _ = nearest_g128_ternary(parameter.detach())
                proximity = (parameter - hard).square().mean() / parameter.detach().square().mean().clamp_min(1e-8)
            elif args.parameterization == "scale":
                proximity = wrapper.scale_deviation()
            else:
                proximity = wrapper.logit_deviation()
            loss = kl + args.nll_weight * nll + args.proximity_weight * proximity if nll is not None else kl + args.proximity_weight * proximity
            loss.backward()
            if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                raise ValueError("missing or nonfinite target gradient")
            gradient_norm = float(torch.linalg.vector_norm(parameter.grad.detach()))
            optimizer.step()
            if args.parameterization == "latent":
                pull_latent_toward_g128(parameter, args.proximal_pull)
                current_hard, current_codes, _ = nearest_g128_ternary(parameter.detach())
                relative_rms = float(
                    torch.linalg.vector_norm(parameter.detach() - current_hard)
                    / torch.linalg.vector_norm(parameter.detach()).clamp_min(1e-8)
                )
            elif args.parameterization == "scale":
                current_codes = wrapper.codes
                relative_rms = 0.0
            else:
                current_codes = wrapper.hard_codes()
                relative_rms = 0.0
            flip_fraction = float((current_codes != initial_codes).float().mean())
            row = {"update": update + 1, "id": entry["id"], "train_kl_t2": float(kl.detach()),
                   "train_causal_nll": float(nll.detach()) if nll is not None else None,
                   "proximity": float(proximity.detach()), "gradient_norm": gradient_norm,
                   "relative_rms": relative_rms, "code_flip_fraction_from_initial": flip_fraction,
                   "seconds": time.monotonic() - step_started}
            progress["updates"].append(row)
            atomic_json(root / "progress.json", progress)
            print(json.dumps(row), flush=True)
            if (update + 1) % args.selection_every == 0 or update + 1 == args.updates:
                scored = score_rows(model, teacher_dir, selection, role=f"selection_{update + 1}", nll_weight=args.nll_weight)
                progress["selection"].append({"update": update + 1, **scored})
                if scored["mean_selection_objective"] < best_objective:
                    best_objective = scored["mean_selection_objective"]
                    best_update = update + 1
                    best_parameter = parameter.detach().cpu().clone()
                atomic_json(root / "progress.json", progress)
        with torch.no_grad():
            parameter.copy_(best_parameter.to("cuda:0"))
        tensor_key = {"latent": "latent_fp32", "scale": "log_scales_fp32", "codes": "code_logits_fp32"}[
            args.parameterization
        ]
        filename = {"latent": "selected_latent.safetensors", "scale": "selected_scales.safetensors",
                    "codes": "selected_code_logits.safetensors"}[args.parameterization]
        best_path = root / filename
        save_file({tensor_key: best_parameter.contiguous()}, str(best_path))
        progress["best_update"] = best_update
        progress["selected_parameter_file"] = best_path.name
        progress["selected_parameter_sha256"] = sha256_file(best_path)
        progress["audit"] = score_rows(model, teacher_dir, audit, role="audit_selected", nll_weight=args.nll_weight)
        with torch.no_grad():
            parameter.copy_(initial_parameter)
        progress["audit_initial"] = score_rows(model, teacher_dir, audit, role="audit_initial", nll_weight=args.nll_weight)
        if args.parameterization == "latent":
            assert initial_latent is not None
            selected_latent = best_parameter.to("cuda:0")
            selected_hard, selected_codes, _ = nearest_g128_ternary(selected_latent)
            progress["selected_convergence"] = {
                "relative_rms": float(torch.linalg.vector_norm(selected_latent - selected_hard) / torch.linalg.vector_norm(selected_latent)),
                "code_flip_fraction_from_initial": float((selected_codes != initial_codes).float().mean()),
            }
        elif args.parameterization == "scale":
            progress["selected_convergence"] = {
                "relative_rms": 0.0,
                "code_flip_fraction_from_initial": 0.0,
                "scale_relative_rms_from_initial": float(
                    torch.linalg.vector_norm(best_parameter.to("cuda:0").exp() - wrapper.initial_scales)
                    / torch.linalg.vector_norm(wrapper.initial_scales).clamp_min(1e-8)
                ),
            }
        else:
            progress["selected_convergence"] = {
                "code_flip_fraction_from_initial": float(
                    (hard_logit_codes(best_parameter) != initial_codes.cpu()).float().mean()
                ),
                "code_domain": [-1, 0, 1],
            }
        progress["status"] = {
            "latent": "COMPLETE_LATENT_ONLY_NO_EXPORT",
            "scale": "COMPLETE_SCALE_ONLY_NO_EXPORT",
            "codes": "COMPLETE_CODES_PROBE_ONLY_NO_EXPORT",
        }[args.parameterization]
    except Exception as exc:
        progress["status"] = "FAILED"
        progress["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        atomic_json(root / "progress.json", progress)


if __name__ == "__main__":
    main()
