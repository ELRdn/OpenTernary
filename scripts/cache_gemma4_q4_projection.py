"""Capture one Q4 teacher projection on frozen training rows only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.gguf_footprint import is_canonical_projection
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.global_ternary.data import token_windows
from openternary.research.q4_gguf_teacher import load_q4_text_weights
from openternary.services.identity import snapshot_identity


def selected_training_rows(
    data: dict[str, object],
    max_rows: int,
    processor: object | None = None,
    skipped_overlong_ids: list[str] | None = None,
    *,
    start_row: int = 0,
) -> list[dict[str, object]]:
    train = data.get("train")
    if not isinstance(train, list) or max_rows < 1 or start_row < 0 or not train:
        raise ValueError("invalid frozen train data")
    supported = {"text", "qa", "chat"}
    if any(
        not isinstance(row, dict)
        or row.get("language") not in {"en", "ja"}
        or row.get("kind") not in supported
        or not row.get("document_id", row.get("id"))
        for row in train
    ):
        raise ValueError("unsupported or unidentified training row")
    groups = [
        sorted(
            (row for row in train if row["language"] == language and row["kind"] == kind),
            key=lambda row: row.get("document_id", row.get("id")),
        )
        for language, kind in (("en", "text"), ("ja", "text"), ("en", "qa"), ("ja", "qa"), ("en", "chat"), ("ja", "chat"))
    ]
    active = [group for group in groups if group]
    if not active:
        raise ValueError("no supported training rows")
    if start_row % len(active):
        raise ValueError("start row must preserve balanced training groups")
    offsets = [0] * len(active)
    selected = []
    for index in range(start_row + max_rows):
        group_index = index % len(active)
        group = active[group_index]
        while offsets[group_index] < len(group):
            row = group[offsets[group_index]]
            offsets[group_index] += 1
            if processor is not None:
                try:
                    training_window(row, processor)
                except ValueError as exc:
                    if row["kind"] != "chat" or "outside 2..256 tokens" not in str(exc):
                        raise
                    if skipped_overlong_ids is not None:
                        skipped_overlong_ids.append(str(row.get("document_id", row.get("id"))))
                    continue
            selected.append(row)
            break
        else:
            raise ValueError("insufficient valid training rows for balanced selection")
    return selected[start_row:]


def training_window(row: dict[str, object], processor: object) -> torch.Tensor:
    if row["kind"] == "chat":
        ids = processor.apply_chat_template(  # type: ignore[attr-defined]
            [{"role": "user", "content": row["text"]}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )["input_ids"][0]
        if ids.numel() < 2 or ids.numel() > 256:
            raise ValueError(f"chat training window outside 2..256 tokens: {row.get('id')}")
        return ids
    windows = token_windows(row, processor, length=256, max_windows=1)
    if len(windows) != 1:
        raise ValueError(f"missing training window: {row.get('document_id', row.get('id'))}")
    return windows[0]["input_ids"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--parity-en", type=Path, required=True)
    parser.add_argument("--parity-ja", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=4)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--exclude-cache-dir", type=Path, action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-cache-bytes", type=int, default=120_000_000_000)
    parser.add_argument("--cache-logits", action="store_true")
    parser.add_argument("--cache-layer-replay", action="store_true")
    args = parser.parse_args()
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    if args.max_rows < 1 or args.max_cache_bytes < 1 or args.output_dir.exists():
        raise ValueError("invalid cache budget, row count, or existing output")
    if not is_canonical_projection(args.module + ".weight"):
        raise ValueError("pilot cache requires a canonical projection")
    source, data_path = args.source.resolve(strict=True), args.data.resolve(strict=True)
    parity_hashes = {}
    for language, path in (("en", args.parity_en), ("ja", args.parity_ja)):
        parity = json.loads(path.read_text(encoding="utf-8"))
        if (
            parity.get("status") != "PASS_PARITY"
            or parity.get("bridge", {}).get("gguf_sha256") != args.gguf_sha256
            or parity.get("document_count") != 32
        ):
            raise ValueError(f"Q4 {language} teacher parity not established")
        parity_hashes[language] = sha256_file(path)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("invalid frozen train data")
    config = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    processor = load_processor(config, source)
    skipped_overlong_ids: list[str] = []
    rows = selected_training_rows(
        data, args.max_rows, processor, skipped_overlong_ids, start_row=args.start_row
    )
    row_ids = [str(row.get("document_id", row.get("id"))) for row in rows]
    held_ids = {str(row.get("document_id", row.get("id"))) for row in data.get("held", [])}
    if len(set(row_ids)) != len(rows) or set(row_ids) & held_ids:
        raise ValueError("selected train rows duplicate or overlap frozen held data")
    excluded_cache_hashes = {}
    for exclude_dir in args.exclude_cache_dir:
        manifest_path = exclude_dir.resolve(strict=True) / "manifest.json"
        excluded = json.loads(manifest_path.read_text(encoding="utf-8"))
        excluded_ids = {row["id"] for row in excluded.get("rows", [])}
        if (
            excluded.get("status") != "COMPLETE" or excluded.get("split") != "train"
            or excluded.get("data_sha256") != sha256_file(data_path)
            or excluded.get("teacher_gguf_sha256") != args.gguf_sha256
            or set(row_ids) & excluded_ids
        ):
            raise ValueError("fresh train rows overlap or mismatch excluded teacher cache")
        excluded_cache_hashes[str(exclude_dir.resolve())] = sha256_file(manifest_path)
    if args.dry_run:
        print(json.dumps({"status": "PREFLIGHT_ONLY_NO_GPU_CACHE", "start_row": args.start_row,
                          "rows": row_ids, "excluded_cache_manifests": excluded_cache_hashes}))
        return
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(config, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, args.gguf, expected_sha256=args.gguf_sha256)
    module = model.get_submodule(args.module)
    if not isinstance(module, torch.nn.Linear):
        raise ValueError("target is not a Linear projection")
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    layer_captured: list[dict[str, torch.Tensor]] = []
    layer_name = args.module.rsplit(".", 2)[0]
    layer = model.get_submodule(layer_name)

    def capture(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured.append((inputs[0].detach().float().cpu(), output.detach().float().cpu()))

    handle = module.register_forward_hook(capture)
    layer_handles = []
    if args.cache_layer_replay:

        def capture_layer_input(
            _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], kwargs: dict[str, object]
        ) -> None:
            def cpu(value: torch.Tensor) -> torch.Tensor:
                return value.detach().cpu().contiguous()

            entry = {"layer_input": cpu(inputs[0])}
            per_layer_input = inputs[1] if len(inputs) > 1 else kwargs.get("per_layer_input")
            if isinstance(per_layer_input, torch.Tensor):
                entry["per_layer_input"] = cpu(per_layer_input)
            position_embeddings = kwargs.get("position_embeddings")
            if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
                raise ValueError("missing rotary embeddings for layer replay")
            entry["position_cos"] = cpu(position_embeddings[0])
            entry["position_sin"] = cpu(position_embeddings[1])
            for key in ("attention_mask", "position_ids"):
                value = kwargs.get(key)
                if isinstance(value, torch.Tensor):
                    entry[key] = cpu(value)
            shared = kwargs.get("shared_kv_states")
            if shared is not None:
                for kind, (key_state, value_state) in shared.items():
                    if kind not in {"full_attention", "sliding_attention"}:
                        raise ValueError("unknown shared KV kind")
                    entry[f"shared_{kind}_key"] = cpu(key_state)
                    entry[f"shared_{kind}_value"] = cpu(value_state)
            layer_captured.append(entry)

        def capture_layer_output(
            _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
        ) -> None:
            if len(layer_captured) != 1:
                raise ValueError("layer replay hook count mismatch")
            layer_captured[0]["layer_output"] = output.detach().cpu().contiguous()

        layer_handles = [
            layer.register_forward_pre_hook(capture_layer_input, with_kwargs=True),
            layer.register_forward_hook(capture_layer_output),
        ]
    root = args.output_dir
    root.mkdir(parents=False)
    manifest: dict[str, object] = {
        "status": "IN_PROGRESS",
        "split": "train",
        "source_identity": snapshot_identity(source),
        "data_sha256": sha256_file(data_path),
        "teacher_gguf_sha256": bridge["gguf_sha256"],
        "teacher_parity_sha256": parity_hashes,
        "module": args.module,
        "full_vocab_logits_cached": args.cache_logits,
        "layer_replay_cached": args.cache_layer_replay,
        "layer": layer_name,
        "max_cache_bytes": args.max_cache_bytes,
        "start_row": args.start_row,
        "excluded_cache_manifests": excluded_cache_hashes,
        "skipped_overlong_chat_ids": skipped_overlong_ids,
        "rows": [],
    }
    try:
        used = 0
        for index, row in enumerate(rows):
            ids = training_window(row, processor).unsqueeze(0).to("cuda:0")
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            if len(captured) != 1:
                raise ValueError("target projection hook did not fire exactly once")
            inputs, outputs = captured.pop()
            tensors = {
                "input": inputs.reshape(-1, inputs.shape[-1]).contiguous(),
                "output": outputs.reshape(-1, outputs.shape[-1]).contiguous(),
            }
            if args.cache_layer_replay:
                if len(layer_captured) != 1 or "layer_output" not in layer_captured[0]:
                    raise ValueError("layer replay capture incomplete")
                tensors.update(layer_captured.pop())
            if args.cache_logits:
                tensors["logits_fp16"] = logits[0].detach().to(dtype=torch.float16, device="cpu").contiguous()
                tensors["input_ids"] = ids[0].detach().to(dtype=torch.int32, device="cpu").contiguous()
            predicted_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
            if used + predicted_bytes + 1024 > args.max_cache_bytes:
                raise ValueError("teacher cache capacity exceeded")
            filename = f"train-{index:04d}.safetensors"
            path = root / filename
            save_file(tensors, str(path))
            used += path.stat().st_size
            manifest["rows"].append(  # type: ignore[union-attr]
                {
                    "id": row.get("document_id", row.get("id")),
                    "language": row["language"],
                    "kind": row["kind"],
                    "file": filename,
                    "sha256": sha256_file(path),
                    "tokens": tensors["input"].shape[0],
                }
            )
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"row": index + 1, "bytes": used}), flush=True)
        manifest["status"] = "COMPLETE"
        manifest["cache_bytes"] = used
    except Exception:
        manifest["status"] = "FAILED"
        raise
    finally:
        handle.remove()
        for layer_handle in layer_handles:
            layer_handle.remove()
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
