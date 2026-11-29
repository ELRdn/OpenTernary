"""Small fixed train probe for full-vocabulary versus coarse teacher KL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import install_bundle
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    manifest = args.manifest.resolve()
    cache = args.teacher_cache.resolve()
    bundle = args.bundle.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if (
        cache_manifest.get("status") != "COMPLETE"
        or cache_manifest.get("source_identity") != snapshot_identity(source)
        or cache_manifest.get("temperature") != 2.0
        or cache_manifest.get("top_k") != 64
        or cache_manifest.get("attention") != "eager"
    ):
        raise ValueError("teacher cache mismatch")
    entries = cache_manifest["entries"]["train"][:4]
    if [(row["language"], row["kind"]) for row in entries] != [
        ("en", "text"),
        ("ja", "text"),
        ("en", "qa"),
        ("ja", "qa"),
    ]:
        raise ValueError("unexpected fixed train probe composition")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    model.eval()
    probes: list[tuple[dict[str, Any], dict[str, torch.Tensor], torch.Tensor]] = []
    with torch.no_grad():
        for entry in entries:
            shard = cache / entry["file"]
            if sha256_file(shard) != entry["sha256"]:
                raise ValueError("teacher shard hash mismatch")
            tensors = load_file(str(shard), device="cpu")
            logits = (
                model(
                    input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
                    attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
                    use_cache=False,
                )
                .logits.float()
                .cpu()
            )
            probes.append((entry, tensors, logits))
        installed = install_bundle(model, bundle, source=source, rotation_manifest=manifest)
        if len(installed) != 205:
            raise ValueError("incomplete bundle")
        rows: list[dict[str, Any]] = []
        for entry, tensors, teacher_logits in probes:
            student_logits = (
                model(
                    input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
                    attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
                    use_cache=False,
                )
                .logits.float()
                .cpu()
            )
            teacher_logp = functional.log_softmax(teacher_logits / 2.0, dim=-1)
            student_logq = functional.log_softmax(student_logits / 2.0, dim=-1)
            teacher_p = teacher_logp.exp()
            mask = tensors["loss_mask"].bool().unsqueeze(0)
            full_per_token = (teacher_p * (teacher_logp - student_logq)).sum(dim=-1) * 4.0
            full = float(full_per_token[mask].mean())
            coarse = float(
                coarse_kl(
                    student_logits,
                    tensors["teacher_top_ids"].long().unsqueeze(0),
                    tensors["teacher_top_probs"].unsqueeze(0),
                    tensors["teacher_tail_prob"].unsqueeze(0),
                    temperature=2,
                    mask=mask.float(),
                )
            )
            top_ids = tensors["teacher_top_ids"].long().unsqueeze(0)
            max_teacher_cache_delta = float(
                (teacher_p.gather(-1, top_ids) - tensors["teacher_top_probs"].unsqueeze(0)).abs()[mask].max()
            )
            rows.append(
                {
                    "row_id": entry["row_id"],
                    "language": entry["language"],
                    "kind": entry["kind"],
                    "scored_tokens": int(mask.sum()),
                    "mean_top64_mass": float((1 - tensors["teacher_tail_prob"].unsqueeze(0))[mask].mean()),
                    "full_kl_t2": full,
                    "coarse_kl_t2": coarse,
                    "omitted_tail_conditional_kl_t2": full - coarse,
                    "max_teacher_cache_top_probability_delta": max_teacher_cache_delta,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    report = {
        "status": "PROBE_COMPLETE",
        "scope": "four fixed train rows; candidate hard bundle only; no dev or final_test access",
        "source_identity": snapshot_identity(source),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "bundle_manifest_sha256": sha256_file(bundle / "manifest.json"),
        "rows": rows,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
