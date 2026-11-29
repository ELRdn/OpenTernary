"""Capture the canonical 205 Q4 projection activations on verified train IDs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.services.identity import snapshot_identity


def checked_train_cache(source: Path, cache_dir: Path, gguf_sha256: str) -> dict[str, object]:
    path = cache_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("teacher_gguf_sha256") != gguf_sha256
        or manifest.get("full_vocab_logits_cached") is not True
        or len(manifest.get("rows", [])) < 4
    ):
        raise ValueError("verified Q4 train cache with at least four rows required")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--base-cache-dir", type=Path, required=True)
    parser.add_argument("--rotation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cache-bytes", type=int, default=40_000_000_000)
    parser.add_argument("--held-rows", type=int, default=1)
    args = parser.parse_args()
    if args.output_dir.exists() or args.max_cache_bytes <= 0:
        raise ValueError("existing output or invalid cache budget")
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    source = args.source.resolve(strict=True)
    cache_dir = args.base_cache_dir.resolve(strict=True)
    gguf = args.gguf.resolve(strict=True)
    names = canonical_target_names(args.rotation_manifest.resolve(strict=True), source)
    base = checked_train_cache(source, cache_dir, args.gguf_sha256)
    if not 1 <= args.held_rows < len(base["rows"]):
        raise ValueError("invalid held training row count")
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, gguf, expected_sha256=args.gguf_sha256)
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles = []

    def hook_for(name: str):
        def capture(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            if name in captured or not inputs or not isinstance(output, torch.Tensor):
                raise ValueError(f"projection capture repeated or malformed: {name}")
            captured[name] = (
                inputs[0].detach().float().cpu().reshape(-1, inputs[0].shape[-1]).contiguous(),
                output.detach().float().cpu().reshape(-1, output.shape[-1]).contiguous(),
            )

        return capture

    for name in names:
        module = model.get_submodule(name)
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"canonical target is not Linear: {name}")
        handles.append(module.register_forward_hook(hook_for(name)))
    root = args.output_dir
    root.mkdir(parents=False)
    manifest: dict[str, object] = {
        "status": "IN_PROGRESS",
        "split": "train",
        "source_identity": snapshot_identity(source),
        "teacher_gguf_sha256": bridge["gguf_sha256"],
        "base_cache_manifest_sha256": sha256_file(cache_dir / "manifest.json"),
        "rotation_manifest_sha256": sha256_file(args.rotation_manifest),
        "target_count": len(names),
        "targets": list(names),
        "held_row_count": args.held_rows,
        "max_cache_bytes": args.max_cache_bytes,
        "rows": [],
    }
    used = 0
    try:
        for row_index, base_row in enumerate(base["rows"]):
            path = cache_dir / base_row["file"]
            if path.resolve().parent != cache_dir or sha256_file(path) != base_row["sha256"]:
                raise ValueError("Q4 base cache shard hash mismatch")
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                if not {"input_ids", "logits_fp16"} <= set(handle.keys()):
                    raise ValueError("Q4 base cache lacks token IDs or logits")
                ids = handle.get_tensor("input_ids").long().to("cuda:0")
                expected_logits = handle.get_tensor("logits_fp16")
            captured.clear()
            with torch.inference_mode():
                logits = model(
                    input_ids=ids.unsqueeze(0), attention_mask=torch.ones_like(ids).unsqueeze(0), use_cache=False
                ).logits[0]
            if set(captured) != set(names):
                raise ValueError(f"incomplete 205 projection capture: {len(captured)}")
            difference = (logits.detach().to("cpu", dtype=torch.float16).float() - expected_logits.float()).abs()
            max_logit_abs = float(difference.max())
            if max_logit_abs > 0.01:
                raise ValueError(f"Q4 teacher logits changed from verified base cache: {max_logit_abs}")
            row_report = {
                "base_file": base_row["file"],
                "base_sha256": base_row["sha256"],
                "language": base_row["language"],
                "kind": base_row["kind"],
                "tokens": int(ids.numel()),
                "max_logit_abs": max_logit_abs,
                "projections": [],
            }
            for target_index, name in enumerate(names):
                inputs, outputs = captured.pop(name)
                if inputs.shape[0] != ids.numel() or outputs.shape[0] != ids.numel():
                    raise ValueError(f"projection token count mismatch: {name}")
                byte_count = inputs.numel() * inputs.element_size() + outputs.numel() * outputs.element_size() + 1024
                if used + byte_count > args.max_cache_bytes:
                    raise ValueError("205-projection cache capacity exceeded")
                file_name = f"row-{row_index:04d}-target-{target_index:03d}.safetensors"
                output_path = root / file_name
                save_file({"input": inputs, "output": outputs}, str(output_path))
                used += output_path.stat().st_size
                row_report["projections"].append(  # type: ignore[union-attr]
                    {"module": name, "file": file_name, "sha256": sha256_file(output_path)}
                )
            manifest["rows"].append(row_report)  # type: ignore[union-attr]
            manifest["cache_bytes"] = used
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"row": row_index + 1, "targets": len(names), "bytes": used}), flush=True)
        manifest["status"] = "COMPLETE_PROJECTION_CACHE_ONLY"
    except Exception:
        manifest["status"] = "FAILED"
        raise
    finally:
        for handle in handles:
            handle.remove()
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
