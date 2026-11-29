"""Fresh-process hard-only reload of the 28-target canary artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import ExportedCatQLinear
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--canary-teacher", type=Path, required=True)
    parser.add_argument("--canary-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, manifest, cache, teacher_root, run = (
        args.source.resolve(),
        args.manifest.resolve(),
        args.teacher_cache.resolve(),
        args.canary_teacher.resolve(),
        args.canary_run.resolve(),
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    names = canonical_target_names(manifest, source)
    selected = tuple(
        name for name in names if any(name.startswith(f"model.language_model.layers.{i}.") for i in range(4))
    )
    if (
        report.get("status") != "CANARY_COMPLETE_NOT_ALL205_ACCEPTED"
        or report.get("target_count") != 28
        or report.get("source_identity") != snapshot_identity(source)
        or report.get("canonical_manifest_sha256") != sha256_file(manifest)
        or report.get("hard_28_sha256") != sha256_file(run / "canary_hard_28.safetensors")
    ):
        raise ValueError("canary hard artifact identity mismatch")
    tensors = load_file(str(run / "canary_hard_28.safetensors"), device="cpu")
    if set(tensors) != {name + "." + part for name in selected for part in ("codes", "scales")}:
        raise ValueError("canary hard tensor set mismatch")
    for name in selected:
        codes, scales = tensors[name + ".codes"], tensors[name + ".scales"]
        if (
            codes.dtype != torch.int8
            or scales.dtype != torch.float32
            or codes.ndim != 2
            or codes.shape[1] % 128
            or list(scales.shape) != [codes.shape[0], codes.shape[1] // 128]
            or not torch.all((codes >= -1) & (codes <= 1))
            or not torch.isfinite(scales).all()
            or (scales <= 0).any()
        ):
            raise ValueError(f"invalid ternary tensor: {name}")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    untargeted_name = "model.language_model.layers.4.self_attn.q_proj"
    untargeted_before = tensor_hash(model.get_submodule(untargeted_name).weight)
    for name in selected:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        original = getattr(parent, child)
        if not isinstance(original, torch.nn.Linear):
            raise TypeError(f"expected Linear: {name}")
        setattr(parent, child, ExportedCatQLinear(original, tensors[name + ".codes"], tensors[name + ".scales"]))
    untargeted_after = tensor_hash(model.get_submodule(untargeted_name).weight)
    if untargeted_before != untargeted_after:
        raise ValueError("untargeted BF16 weight changed")
    teacher = json.loads((teacher_root / "manifest.json").read_text(encoding="utf-8"))
    if report["canary_teacher_manifest_sha256"] != sha256_file(teacher_root / "manifest.json"):
        raise ValueError("canary teacher manifest changed")
    captured: dict[str, torch.Tensor] = {}

    def capture(_module: torch.nn.Module, _input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["output"] = output

    hook = model.get_submodule("model.language_model.layers.3").register_forward_hook(capture)
    mse = []
    probe = None
    with torch.no_grad():
        for index in range(8, 12):
            row = teacher["rows"][index]
            shard = cache / row["source_shard"]
            if sha256_file(shard) != row["source_shard_sha256"]:
                raise ValueError("source shard changed")
            sample = load_file(str(shard), device="cpu")
            target = load_file(str(teacher_root / row["file"]), device="cpu")["output"].to("cuda:0").float()
            captured.clear()
            ids = sample["input_ids"].long().unsqueeze(0).to("cuda:0")
            logits = model(
                input_ids=ids, attention_mask=sample["attention_mask"].long().unsqueeze(0).to("cuda:0"), use_cache=False
            ).logits.float()
            if set(captured) != {"output"}:
                raise ValueError("missing layer-3 output")
            output = captured["output"].float()
            mse.append(float(((output - target).square().mean() / target.square().mean()).item()))
            if index == 8:
                mask = sample["loss_mask"].float().unsqueeze(0).to("cuda:0")
                kl = coarse_kl(
                    logits,
                    sample["teacher_top_ids"].long().unsqueeze(0).to("cuda:0"),
                    sample["teacher_top_probs"].unsqueeze(0).to("cuda:0"),
                    sample["teacher_tail_prob"].unsqueeze(0).to("cuda:0"),
                    temperature=2,
                    mask=mask,
                )
                ce_items = functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
                )
                ce = (ce_items * mask[:, :-1].reshape(-1)).sum() / mask.sum()
                probe = {"coarse_kl": float(kl.item()), "next_token_ce": float(ce.item())}
    hook.remove()
    held = sum(mse) / len(mse)
    if (
        probe is None
        or abs(held - report["final_held_output_relative_mse"]) > 1e-7
        or any(abs(probe[key] - report["final_hard_full_model_probe"][key]) > 1e-6 for key in probe)
    ):
        raise ValueError("fresh hard canary values differ from training process")
    result = {
        "status": "PASS_FRESH_RELOAD_28_ONLY",
        "arm": report["arm"],
        "target_count": 28,
        "hard_28_sha256": sha256_file(run / "canary_hard_28.safetensors"),
        "untargeted_weight_sha256": untargeted_after,
        "held_output_relative_mse": held,
        "hard_full_model_probe": probe,
        "uses_training_variables": False,
        "native_packed_inference": False,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
