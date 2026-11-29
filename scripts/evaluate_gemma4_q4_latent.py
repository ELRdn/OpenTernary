"""Score in-memory Q4-trained latents on frozen BOS new-dev IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors import safe_open

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark.quality import score_responses
from openternary.benchmark.runner import _run_single_prompt
from openternary.config.loader import load_config
from openternary.research.catq_quality_trace import quality_with_token_trace
from openternary.research.global_ternary.contracts import quality_gate, sha256_file
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.research.q4_ternary_fit import FixedTritScaleLinear, FrozenHardLayerFitLinear, LayerFitLinear
from openternary.services.identity import snapshot_identity


def checked_ids(ids_path: Path, manifest_path: Path) -> tuple[str, list[list[int]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    language = ids_path.stem.removeprefix("ids_")
    if (
        manifest.get("status") != "FROZEN"
        or manifest.get("split") != "validation"
        or manifest.get("final_test") != "SEALED_NOT_ACCESSED"
        or language not in {"en", "ja"}
        or hashlib.sha256(ids_path.read_bytes()).hexdigest()
        != manifest["languages"][language]["ids_sha256"]
    ):
        raise ValueError("new-dev token provenance mismatch")
    rows = [[int(token) for token in line.split()] for line in ids_path.read_text(encoding="ascii").splitlines()]
    if (
        len(rows) != manifest["languages"][language]["document_count"]
        or any(len(row) < 3 or len(row) > 512 or row[0] != 2 for row in rows)
        or sum(len(row) - 2 for row in rows) != manifest["languages"][language]["scored_tokens"]
    ):
        raise ValueError("new-dev token coverage mismatch")
    return language, rows


def candidate_metadata(candidates: list[tuple[str, str, int, Path, str, str]]) -> list[dict[str, object]]:
    """Keep legacy seed-42 provenance stable while identifying alternate bases."""
    return [
        {
            "module": name,
            "rotation": rotation,
            **({"rotation_seed": seed} if seed != 42 else {}),
            "progress_sha256": progress_hash,
            "latent_sha256": latent_hash,
        }
        for name, rotation, seed, _, progress_hash, latent_hash in candidates
    ]


def parse_per_run_indices(raw: list[str] | None, run_count: int) -> list[set[int]] | None:
    """Select explicit target indices from each local fit before merging runs."""
    if raw is None:
        return None
    if len(raw) != run_count:
        raise ValueError("per-run target index lists must match local fit runs")
    selections = []
    for entry in raw:
        parts = entry.split(",")
        if not parts or any(not part.isdecimal() for part in parts):
            raise ValueError("invalid per-run target index list")
        indices = [int(part) for part in parts]
        if len(set(indices)) != len(indices) or any(index >= 205 for index in indices):
            raise ValueError("invalid per-run target index list")
        selections.append(set(indices))
    return selections


def checked_q4_base(gguf: Path | None, package_dir: Path | None, cache: dict) -> Path | None:
    """Require the candidate's intact text weights to match the Q4 teacher."""
    if gguf is None:
        if package_dir is not None:
            raise ValueError("GGUF package path requires a Q4 base GGUF")
        return None
    if not isinstance(cache.get("teacher_gguf_sha256"), str) or len(cache["teacher_gguf_sha256"]) != 64:
        raise ValueError("Q4 teacher cache has no valid GGUF SHA")
    return gguf.resolve(strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--q4-base-gguf", type=Path)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--local-fit-run-dirs", type=Path, nargs="+")
    parser.add_argument("--local-fit-cache-dirs", type=Path, nargs="+")
    parser.add_argument("--local-fit-target-indices-per-run", nargs="+")
    parser.add_argument("--scale-fit-run-dir", type=Path)
    parser.add_argument("--scale-teacher-cache-dir", type=Path)
    parser.add_argument("--exclude-modules", nargs="*", default=[])
    parser.add_argument("--replace-modules", nargs="*", default=[])
    parser.add_argument("--select-target-indices", type=int, nargs="+")
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--token-manifest", type=Path)
    parser.add_argument("--quality-data", type=Path)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--ablate-case-ids", nargs="+")
    parser.add_argument("--prior-quality-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quality_mode = args.quality_data is not None
    if (args.run_dir is None) == (args.local_fit_run_dirs is None):
        raise ValueError("choose one latent candidate source")
    if args.local_fit_cache_dirs is not None and (
        args.local_fit_run_dirs is None or len(args.local_fit_cache_dirs) != len(args.local_fit_run_dirs)
    ):
        raise ValueError("local fit cache directories must match local fit runs")
    if args.local_fit_target_indices_per_run is not None and args.local_fit_run_dirs is None:
        raise ValueError("per-run target selection requires local fit runs")
    if bool(args.scale_fit_run_dir) != bool(args.scale_teacher_cache_dir) or (
        args.scale_fit_run_dir and args.ablate_case_ids
    ):
        raise ValueError("scale fit requires its Q4 teacher cache and no ablation")
    per_run_indices = parse_per_run_indices(
        args.local_fit_target_indices_per_run, len(args.local_fit_run_dirs or [])
    )
    if per_run_indices is not None and args.select_target_indices is not None and any(
        not indices <= set(args.select_target_indices) for indices in per_run_indices
    ):
        raise ValueError("per-run target selection exceeds final target selection")
    if bool(args.ablate_case_ids) != bool(args.prior_quality_report):
        raise ValueError("ablation cases and prior quality report are required together")
    if args.ablate_case_ids and not quality_mode:
        raise ValueError("ablation requires opened validation quality data")
    if args.select_target_indices is not None and (args.run_dir or args.exclude_modules):
        raise ValueError("target-index selection requires local fits without exclusions")
    if args.output.exists() or (quality_mode and (args.ids or args.token_manifest or not args.baseline_report)) or (
        not quality_mode and (not args.ids or not args.token_manifest or args.baseline_report)
    ):
        raise ValueError("invalid evaluation mode or output already exists")
    source, cache_dir = (path.resolve(strict=True) for path in (args.source, args.cache_dir))
    if not quality_mode:
        language, rows = checked_ids(args.ids.resolve(strict=True), args.token_manifest.resolve(strict=True))
    cache_manifest = cache_dir / "manifest.json"
    cached = json.loads(cache_manifest.read_text(encoding="utf-8"))
    if cached.get("split") != "train" or cached.get("source_identity") != snapshot_identity(source):
        raise ValueError("Q4 teacher cache provenance mismatch")
    q4_gguf = checked_q4_base(args.q4_base_gguf, args.gguf_package_dir, cached)
    candidates = []
    roots = [args.run_dir] if args.run_dir else args.local_fit_run_dirs
    for run_index, run in enumerate(roots):
        run_dir = run.resolve(strict=True)
        progress_path = run_dir / "progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        local_cache_manifest = cache_manifest
        if args.local_fit_cache_dirs is not None:
            local_cache_dir = args.local_fit_cache_dirs[run_index].resolve(strict=True)
            local_cache_manifest = local_cache_dir / "manifest.json"
            local_cached = json.loads(local_cache_manifest.read_text(encoding="utf-8"))
            if (
                local_cached.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
                or local_cached.get("split") != "train"
                or local_cached.get("source_identity") != snapshot_identity(source)
                or local_cached.get("target_count") != 205
                or local_cached.get("targets") != cached.get("targets")
            ):
                raise ValueError("local fit cache provenance or target order mismatch")
        if args.run_dir:
            identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
            if (
                identity.get("source_identity") != snapshot_identity(source)
                or identity.get("cache_manifest_sha256") != sha256_file(cache_manifest)
                or identity.get("module") != cached.get("module")
                or progress.get("status") != "COMPLETE_LATENT_ONLY"
                or progress.get("convergence", {}).get("converged") is not True
            ):
                raise ValueError("full-KL latent provenance mismatch")
            selected = [(identity["module"], identity["rotation"], 42, progress["updates"][-1]["latent_file"], progress["updates"][-1]["latent_sha256"])]
        else:
            if (
                cached.get("status") != "COMPLETE_PROJECTION_CACHE_ONLY"
                or cached.get("target_count") != 205
                or progress.get("status") != "COMPLETE_LATENT_ONLY"
                or progress.get("source_identity") != snapshot_identity(source)
                or progress.get("cache_manifest_sha256") != sha256_file(local_cache_manifest)
            ):
                raise ValueError("all-projection latent provenance mismatch")
            seed = progress.get("rotation_seed", 42)
            if not isinstance(seed, int) or seed < 0:
                raise ValueError("invalid local fit rotation seed")
            selected = []
            selected_indices = set()
            for target in progress["targets"]:
                if per_run_indices is not None and target.get("index") not in per_run_indices[run_index]:
                    continue
                if (
                    args.select_target_indices is not None
                    and target.get("index") not in args.select_target_indices
                ):
                    continue
                if (
                    target.get("status") != "STRICT_CONVERGED_LATENT_ONLY"
                    or target["module"] != cached["targets"][target["index"]]
                    or not target.get("selected_latent_file")
                ):
                    raise ValueError("nonconverged or misindexed local fit")
                selected.append((target["module"], target["selected_rotation"], seed, target["selected_latent_file"], target["selected_latent_sha256"]))
                selected_indices.add(target["index"])
            if per_run_indices is not None and selected_indices != per_run_indices[run_index]:
                raise ValueError("per-run target selection missing from local fit")
        for name, rotation, seed, filename, digest in selected:
            latent_path = run_dir / filename
            if latent_path.resolve().parent != run_dir or sha256_file(latent_path) != digest:
                raise ValueError("latent hash mismatch")
            candidates.append((name, rotation, seed, latent_path, sha256_file(progress_path), digest))
    seen = set()
    duplicates = set()
    for item in candidates:
        if item[0] in seen:
            duplicates.add(item[0])
        seen.add(item[0])
    if not candidates or duplicates != set(args.replace_modules) or len(args.replace_modules) != len(duplicates):
        raise ValueError("duplicate latent candidates require explicit replacement")
    by_name = {item[0]: item for item in candidates}
    candidates = list(by_name.values())
    if args.select_target_indices is not None:
        indices = args.select_target_indices
        if len(set(indices)) != len(indices) or any(not 0 <= index < 205 for index in indices):
            raise ValueError("invalid selected target indices")
        selected_names = {cached["targets"][index] for index in indices}
        if not selected_names <= set(by_name):
            raise ValueError("selected target latent missing")
        candidates = [item for item in candidates if item[0] in selected_names]
    if len(set(args.exclude_modules)) != len(args.exclude_modules) or not set(args.exclude_modules) <= {
        item[0] for item in candidates
    }:
        raise ValueError("invalid candidate exclusion")
    candidates = [item for item in candidates if item[0] not in args.exclude_modules]
    if not candidates:
        raise ValueError("cannot exclude every candidate")
    scale_override = None
    if args.scale_fit_run_dir:
        scale_dir = args.scale_fit_run_dir.resolve(strict=True)
        teacher_dir = args.scale_teacher_cache_dir.resolve(strict=True)
        teacher_path = teacher_dir / "manifest.json"
        teacher_manifest = json.loads(teacher_path.read_text(encoding="utf-8"))
        identity_path = scale_dir / "identity.json"
        progress_path = scale_dir / "progress.json"
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        by_candidate = {item[0]: item for item in candidates}
        target_name = identity.get("target_module")
        target = by_candidate.get(target_name)
        expected_base = {
            cached["targets"][item["index"]]: item["latent_sha256"] for item in identity.get("base", [])
        }
        if (
            progress.get("status") != "COMPLETE_SCALE_ONLY_NO_EXPORT"
            or identity.get("parameterization") != "scale"
            or identity.get("base_text_weights", "source_qat_bf16")
            != ("gguf_q4_restored" if q4_gguf is not None else "source_qat_bf16")
            or identity.get("source_identity") != snapshot_identity(source)
            or identity.get("projection_cache_manifest_sha256") != sha256_file(cache_manifest)
            or identity.get("teacher_cache_manifest_sha256") != sha256_file(teacher_path)
            or teacher_manifest.get("teacher_gguf_sha256") != cached.get("teacher_gguf_sha256")
            or target is None
            or identity.get("target_index") not in (args.select_target_indices or [])
            or target[1] != identity.get("target_rotation")
            or target[2] != identity.get("target_rotation_seed")
            or target[5] != identity.get("target_latent_sha256")
            or expected_base != {name: item[5] for name, item in by_candidate.items() if name != target_name}
            or progress.get("selected_convergence", {}).get("code_flip_fraction_from_initial") != 0.0
            or progress.get("selected_convergence", {}).get("relative_rms") != 0.0
        ):
            raise ValueError("scale fit provenance mismatch")
        scale_path = scale_dir / progress["selected_parameter_file"]
        if scale_path.resolve().parent != scale_dir or sha256_file(scale_path) != progress["selected_parameter_sha256"]:
            raise ValueError("scale parameter SHA mismatch")
        with safe_open(str(scale_path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"log_scales_fp32"}:
                raise ValueError("unexpected scale parameter contents")
            log_scales = handle.get_tensor("log_scales_fp32")
        if log_scales.dtype != torch.float32 or not bool(torch.isfinite(log_scales).all()):
            raise ValueError("invalid fitted log scales")
        scale_override = (target_name, log_scales, {
            "parameterization": "fixed_trit_scale",
            "scale_fit_identity_sha256": sha256_file(identity_path),
            "scale_fit_progress_sha256": sha256_file(progress_path),
            "scale_parameter_sha256": progress["selected_parameter_sha256"],
        })
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    if args.gguf_package_dir is not None:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    base_bridge = (
        load_q4_text_weights(model, q4_gguf, expected_sha256=cached["teacher_gguf_sha256"])
        if q4_gguf is not None else None
    )
    base_text_weights = "gguf_q4_restored" if base_bridge is not None else "source_qat_bf16"
    originals = {}
    installed = {}
    for name, rotation, seed, latent_path, _, digest in candidates:
        original = model.get_submodule(name)
        if not isinstance(original, torch.nn.Linear):
            raise ValueError("candidate module is not Linear")
        if sha256_file(latent_path) != digest:
            raise ValueError("latent changed during evaluation setup")
        with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"latent_fp32"}:
                raise ValueError("unexpected latent contents")
            latent = handle.get_tensor("latent_fp32")
        if latent.shape != original.weight.shape or not torch.isfinite(latent).all():
            raise ValueError("latent shape or values mismatch")
        if scale_override is not None and name == scale_override[0]:
            wrapper = FixedTritScaleLinear(latent.to("cuda:0"), name=name, rotation=rotation, seed=seed).to("cuda:0")
            if wrapper.log_scales.shape != scale_override[1].shape:
                raise ValueError("scale parameter shape mismatch")
            with torch.no_grad():
                wrapper.log_scales.copy_(scale_override[1].to("cuda:0"))
            wrapper.eval()
        elif args.ablate_case_ids:
            wrapper = LayerFitLinear(original.weight.detach().float(), name=name, rotation=rotation, seed=seed).to("cuda:0")
            with torch.no_grad():
                wrapper.latent.copy_(latent.to("cuda:0"))
            wrapper.hardness = 1.0
            wrapper.eval()
            wrapper.cache_hard_for_inference()
            originals[name] = original
        else:
            wrapper = FrozenHardLayerFitLinear(latent.to("cuda:0"), name=name, rotation=rotation, seed=seed).eval()
        parent, role = name.rsplit(".", 1)
        model.get_submodule(parent).set_submodule(role, wrapper)
        installed[name] = wrapper
    candidate_provenance = candidate_metadata(candidates)
    if scale_override is not None:
        for entry in candidate_provenance:
            if entry["module"] == scale_override[0]:
                entry.update(scale_override[2])
    if args.ablate_case_ids:
        data = args.quality_data.resolve(strict=True)
        prior_path = args.prior_quality_report.resolve(strict=True)
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        payload = json.loads(data.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 1
            or prior.get("split") != "validation"
            or prior.get("data_sha256") != sha256_file(data)
            or prior.get("candidates") != candidate_provenance
            or len(set(args.ablate_case_ids)) != len(args.ablate_case_ids)
        ):
            raise ValueError("ablation validation provenance mismatch")
        cases_by_id = {case["id"]: case for case in payload["instruction_cases"]["validation"]}
        if not set(args.ablate_case_ids) <= set(cases_by_id):
            raise ValueError("ablation case outside opened validation")
        cases = [cases_by_id[case_id] for case_id in args.ablate_case_ids]
        processor = load_processor(config, source)
        generation = config.benchmark.generation
        kwargs = {
            "do_sample": generation.do_sample,
            "num_beams": generation.num_beams,
            "max_new_tokens": generation.max_new_tokens,
        }

        def generate_selected() -> dict[str, str]:
            return {
                case["id"]: str(
                    _run_single_prompt(
                        processor=processor,
                        model=model,
                        prompt=case["prompt"],
                        thinking=config.benchmark.thinking,
                        generation_kwargs=kwargs,
                    )["parsed_output_text"]
                )
                for case in cases
            }

        baseline = score_responses(cases, generate_selected())
        prior_cases = {row["id"]: row for row in prior["quality"]["instructions"]["results"]}
        if any(
            row["response_sha256"] != prior_cases[row["id"]]["response_sha256"]
            for row in baseline["results"]
        ):
            raise ValueError("ablation baseline differs from full quality run")
        ablations = []
        for name in installed:
            parent, role = name.rsplit(".", 1)
            model.get_submodule(parent).set_submodule(role, originals[name])
            try:
                scored = score_responses(cases, generate_selected())
            finally:
                model.get_submodule(parent).set_submodule(role, installed[name])
            ablations.append({"removed_module": name, "scored": scored})
            print(json.dumps({"removed": name, "accuracy": scored["exact_match_accuracy"]}), flush=True)
        report = {
            "status": "OPENED_NEW_DEV_DIAGNOSTIC_ABLATION_ONLY",
            "base_text_weights": base_text_weights,
            "base_bridge": base_bridge,
            "data_sha256": sha256_file(data),
            "prior_quality_sha256": sha256_file(prior_path),
            "candidates": candidate_provenance,
            "excluded_modules": args.exclude_modules,
            "selected_target_indices": args.select_target_indices,
            "case_ids": args.ablate_case_ids,
            "baseline": baseline,
            "ablations": ablations,
        }
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    if quality_mode:
        data = args.quality_data.resolve(strict=True)
        baseline_path = args.baseline_report.resolve(strict=True)
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline.get("protocol", {}).get("split") != "validation":
            raise ValueError("matched validation baseline required")
        processor = load_processor(config, source)
        quality, trace = quality_with_token_trace(config, data, model=model, processor=processor)
        if (
            quality["dataset_fingerprint"] != baseline.get("dataset_fingerprint")
            or quality["protocol_fingerprint"] != baseline.get("protocol_fingerprint")
        ):
            raise ValueError("new-dev quality protocol mismatch")
        gate = quality_gate(baseline["summary"], quality["summary"])
        report = {
            "status": "IN_MEMORY_HARD_LATENT_NEW_DEV_QUALITY_ONLY_NO_EXPORT",
            "base_text_weights": base_text_weights,
            "base_bridge": base_bridge,
            "split": "validation",
            "data_sha256": sha256_file(data),
            "baseline_sha256": sha256_file(baseline_path),
            "candidates": candidate_provenance,
            "excluded_modules": args.exclude_modules,
            "selected_target_indices": args.select_target_indices,
            "quality": quality,
            "quality_gate": gate,
            "instruction_token_trace": trace,
            "ppl_note": "Use separate BOS full-document PPL reports; this quality protocol has historical windowed PPL.",
        }
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"summary": quality["summary"], "gate": gate}), flush=True)
        return
    documents = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            ids = torch.tensor(row, device="cuda:0", dtype=torch.long)
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits.float()
            loss = functional.cross_entropy(logits[0, 1:-1, :], ids[2:], reduction="sum")
            if not torch.isfinite(loss):
                raise ValueError("nonfinite new-dev NLL")
            documents.append({"scored_tokens": len(row) - 2, "nll_sum": float(loss)})
            print(json.dumps({"document": index + 1, **documents[-1]}), flush=True)
    total_nll = math.fsum(item["nll_sum"] for item in documents)
    total_tokens = sum(item["scored_tokens"] for item in documents)
    report = {
        "status": "IN_MEMORY_HARD_LATENT_NEW_DEV_PPL_ONLY_NO_EXPORT",
        "base_text_weights": base_text_weights,
        "base_bridge": base_bridge,
        "protocol": "bos-ppl-v3-full-document-raw-targets",
        "language": language,
        "ids_sha256": sha256_file(args.ids),
        "token_manifest_sha256": sha256_file(args.token_manifest),
        "candidates": candidate_provenance,
        "excluded_modules": args.exclude_modules,
        "selected_target_indices": args.select_target_indices,
        "document_count": len(documents),
        "scored_tokens": total_tokens,
        "nll_sum": total_nll,
        "ppl": math.exp(total_nll / total_tokens),
        "documents": documents,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "documents"}), flush=True)


if __name__ == "__main__":
    main()
