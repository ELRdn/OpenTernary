"""Compare the untouched QAT student with frozen full-vocabulary Q4 logits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import LayerFitLinear
from openternary.services.identity import snapshot_identity


def full_vocab_kl(teacher: torch.Tensor, student: torch.Tensor, *, temperature: float = 2.0) -> float:
    """Token-mean KL(T||S), with all vocabulary classes included."""
    if (
        teacher.shape != student.shape
        or teacher.ndim != 2
        or not math.isfinite(temperature)
        or temperature <= 0
        or not torch.isfinite(teacher).all()
        or not torch.isfinite(student).all()
    ):
        raise ValueError("invalid full-vocabulary logits")
    total = 0.0
    count = 0
    for start in range(0, teacher.shape[0], 8):
        t = (teacher[start : start + 8].to(student.device).float() / temperature).log_softmax(dim=-1)
        s = (student[start : start + 8].float() / temperature).log_softmax(dim=-1)
        total += float((t.exp() * (t - s)).sum(dim=-1).sum())
        count += t.shape[0]
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-report", type=Path)
    parser.add_argument("--fullkl-run-dir", type=Path)
    parser.add_argument("--candidate-hardness", type=float, default=0.0)
    parser.add_argument("--compare-hard", action="store_true")
    args = parser.parse_args()
    if (args.fit_report and args.fullkl_run_dir) or not 0 <= args.candidate_hardness <= 1:
        raise ValueError("choose one valid candidate source and hardness")
    if args.compare_hard and (args.candidate_hardness != 0 or not (args.fit_report or args.fullkl_run_dir)):
        raise ValueError("direct hard comparison requires one latent candidate at hardness zero")
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        args.output.exists()
        or manifest.get("status") != "COMPLETE"
        or manifest.get("source_identity") != snapshot_identity(source)
        or not manifest.get("full_vocab_logits_cached")
        or manifest.get("split") != "train"
    ):
        raise ValueError("invalid train-only Q4 logit cache")
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    candidate = None
    latent_path = None
    latent_sha256 = None
    candidate_report_sha256 = None
    candidate_name = None
    candidate_rotation = None
    candidate_parent = None
    wrapper = None
    if args.fit_report:
        fit_path = args.fit_report.resolve(strict=True)
        fit = json.loads(fit_path.read_text(encoding="utf-8"))
        if (
            fit.get("status") != "LOCAL_LAYER_FIT_ONLY_NO_TERNARY_EXPORT"
            or fit.get("source_identity") != snapshot_identity(source)
            or fit.get("cache_manifest_sha256") != sha256_file(manifest_path)
            or fit.get("module") != manifest.get("module")
            or not fit.get("rounds")
            or fit["rounds"][-1].get("convergence", {}).get("converged") is not True
        ):
            raise ValueError("fit report is not a converged candidate for this Q4 cache")
        candidate_name = fit["module"]
        candidate_rotation = fit["rotation"]
        last = fit["rounds"][-1]
        latent_path = fit_path.parent / last["latent_file"]
        latent_sha256 = last["latent_sha256"]
        candidate_report_sha256 = sha256_file(fit_path)
        candidate_parent = fit_path.parent
    if args.fullkl_run_dir:
        root = args.fullkl_run_dir.resolve(strict=True)
        identity_path = root / "identity.json"
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        progress_path = root / "progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            identity.get("source_identity") != snapshot_identity(source)
            or identity.get("cache_manifest_sha256") != sha256_file(manifest_path)
            or identity.get("module") != manifest.get("module")
            or progress.get("status") != "COMPLETE_LATENT_ONLY"
            or not progress.get("updates")
            or (args.candidate_hardness > 0 and progress.get("convergence", {}).get("converged") is not True)
        ):
            raise ValueError("full-KL candidate provenance or convergence mismatch")
        candidate_name = identity["module"]
        candidate_rotation = identity["rotation"]
        last = progress["updates"][-1]
        latent_path = root / last["latent_file"]
        latent_sha256 = last["latent_sha256"]
        candidate_report_sha256 = sha256_file(progress_path)
        candidate_parent = root
    if latent_path is not None:
        assert candidate_name is not None and candidate_rotation is not None and latent_sha256 is not None
        name = candidate_name
        original = model.get_submodule(name)
        if not isinstance(original, torch.nn.Linear):
            raise ValueError("candidate target is not a Linear projection")
        wrapper = LayerFitLinear(original.weight.detach().float(), name=name, rotation=candidate_rotation).to("cuda:0")
        if latent_path.resolve().parent != candidate_parent or sha256_file(latent_path) != latent_sha256:
            raise ValueError("candidate latent hash mismatch")
        with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"latent_fp32"}:
                raise ValueError("unexpected candidate latent contents")
            latent = handle.get_tensor("latent_fp32").to("cuda:0")
        if latent.shape != wrapper.latent.shape or not torch.isfinite(latent).all():
            raise ValueError("invalid candidate latent tensor")
        with torch.no_grad():
            wrapper.latent.copy_(latent)
        wrapper.hardness = args.candidate_hardness
        parent_name, role = name.rsplit(".", 1)
        model.get_submodule(parent_name).set_submodule(role, wrapper)
        candidate = {
            "candidate_report_sha256": candidate_report_sha256,
            "latent_sha256": latent_sha256,
            "hardness": args.candidate_hardness,
        }
    rows = []
    with torch.inference_mode():
        for entry in manifest["rows"]:
            path = cache_dir / entry["file"]
            if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
                raise ValueError("Q4 logit cache shard mismatch")
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                ids = handle.get_tensor("input_ids").to("cuda:0", dtype=torch.long)
                teacher = handle.get_tensor("logits_fp16").to("cuda:0")
            student = model(
                input_ids=ids.unsqueeze(0), attention_mask=torch.ones_like(ids).unsqueeze(0), use_cache=False
            ).logits[0]
            kl = full_vocab_kl(teacher, student)
            row = {
                "file": entry["file"],
                "language": entry["language"],
                "kind": entry["kind"],
                "tokens": int(ids.numel()),
                "full_vocab_kl_t2": kl,
            }
            if args.compare_hard:
                assert wrapper is not None
                soft_logits_cpu = student.detach().to("cpu", dtype=torch.float16)
                del student
                wrapper.hardness = 1.0
                hard_logits = model(
                    input_ids=ids.unsqueeze(0), attention_mask=torch.ones_like(ids).unsqueeze(0), use_cache=False
                ).logits[0]
                row["hard_q4_kl_t2"] = full_vocab_kl(teacher, hard_logits)
                row["soft_hard_kl_t2"] = full_vocab_kl(soft_logits_cpu, hard_logits)
                wrapper.hardness = 0.0
            rows.append(row)
            print(json.dumps(rows[-1]), flush=True)
    report = {
        "status": "IN_MEMORY_LATENT_Q4_TRAIN_DIAGNOSTIC_ONLY" if candidate else "QAT_Q4_TRAIN_DIAGNOSTIC_ONLY",
        "source_identity": snapshot_identity(source),
        "cache_manifest_sha256": sha256_file(manifest_path),
        "temperature": 2.0,
        "token_policy": "all cached input positions including prompt; no validation or final test",
        "candidate": candidate,
        "direct_soft_hard_comparison": args.compare_hard,
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
