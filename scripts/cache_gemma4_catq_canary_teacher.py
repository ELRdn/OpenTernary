"""Cache BF16 layer-3 outputs for a fixed train-only four-layer canary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--all-windows", action="store_true")
    args = parser.parse_args()
    source, cache, root = args.source.resolve(), args.teacher_cache.resolve(), args.output_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    old = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if old.get("status") != "COMPLETE" or old.get("source_identity") != snapshot_identity(source):
        raise ValueError("teacher cache identity mismatch")
    entries = old["entries"]["train"][:12]
    if len(entries) != 12:
        raise ValueError("need 8 train and 4 train-held rows")
    root.mkdir(parents=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    ends = list(range(3, 34, 2)) + [34] if args.all_windows else [3]
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for layer_index in ends:

        def capture(
            _module: torch.nn.Module,
            _input: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            *,
            index: int = layer_index,
        ) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError("decoder layer must return tensor")
            captured[index] = output.detach().cpu().contiguous()

        hooks.append(model.get_submodule(f"model.language_model.layers.{layer_index}").register_forward_hook(capture))
    rows = []
    try:
        with torch.no_grad():
            for index, entry in enumerate(entries):
                shard = cache / entry["file"]
                if sha256_file(shard) != entry["sha256"]:
                    raise ValueError("teacher shard hash mismatch")
                tensors = load_file(str(shard), device="cpu")
                captured.clear()
                model(
                    input_ids=tensors["input_ids"].long().unsqueeze(0).to("cuda:0"),
                    attention_mask=tensors["attention_mask"].long().unsqueeze(0).to("cuda:0"),
                    use_cache=False,
                )
                if set(captured) != set(ends):
                    raise ValueError("missing window teacher output")
                filename = f"row-{index:02d}.safetensors"
                path = root / filename
                payload = (
                    {f"layer_{layer}": captured[layer] for layer in ends}
                    if args.all_windows
                    else {"output": captured[3]}
                )
                save_file(payload, str(path))
                rows.append(
                    {
                        "row_id": entry["row_id"],
                        "source_shard": entry["file"],
                        "source_shard_sha256": entry["sha256"],
                        "file": filename,
                        "sha256": sha256_file(path),
                        "split": "train" if index < 8 else "train_held",
                    }
                )
                print(f"[teacher] {index + 1}/12 {entry['row_id']}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    manifest = {
        "status": "COMPLETE",
        "source_identity": snapshot_identity(source),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "layer": 3,
        "captured_layer_ends": ends,
        "window_layers": [0, 1, 2, 3],
        "window_schedule": [[start, min(start + 3, 34)] for start in range(0, 35, 2)] if args.all_windows else [[0, 3]],
        "train_rows": 8,
        "held_rows": 4,
        "data_boundary": "first 12 existing train-cache rows only; no dev or final_test",
        "rows": rows,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
