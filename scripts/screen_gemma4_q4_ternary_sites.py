"""Build a one-tensor hard-ternary GGUF screen from the saved Q4_K_M model.

Research only: the selected tensor is stored as F16 dequantized ternary values
for llama.cpp compatibility. Every other tensor retains its original GGUF bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def ternarize_g128(block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Last-dimension rowwise G128 AbsMean with ties-to-even rounding."""
    if block.ndim != 2 or not block.shape[0] or block.shape[1] % 128:
        raise ValueError("expected nonempty rows with input width divisible by 128")
    if not np.isfinite(block).all():
        raise ValueError("nonfinite Q4 dequantized weight")
    groups = block.astype(np.float32, copy=False).reshape(block.shape[0], -1, 128)
    scales = np.mean(np.abs(groups), axis=2, dtype=np.float32)
    divisor = np.where(scales == 0, np.float32(1), scales)
    codes = np.clip(np.rint(groups / divisor[..., None]), -1, 1).astype(np.int8)
    reconstructed = (codes.astype(np.float32) * scales[..., None]).reshape(block.shape)
    return reconstructed, codes, scales


def build(source: Path, destination: Path, tensor_name: str, gguf_py: Path, manifest: Path) -> None:
    sys.path.insert(0, str(gguf_py))
    import gguf

    if destination.exists() or manifest.exists():
        raise FileExistsError("output already exists")
    source = source.resolve(strict=True)
    expected_hash = "dfb09a6ba8c4d60fb8d088f059200e2ada7f43a22a8b3fdb831482e8974008b7"
    source_hasher = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            source_hasher.update(chunk)
    if source_hasher.hexdigest() != expected_hash:
        raise ValueError("Q4_K_M source hash differs from frozen baseline")
    reader = gguf.GGUFReader(source)
    selected = next((t for t in reader.tensors if t.name == tensor_name), None)
    if selected is None:
        raise ValueError(f"missing tensor: {tensor_name}")
    if len(selected.shape) != 2 or int(selected.shape[0]) % 128:
        raise ValueError("selected tensor does not meet G128 layout")
    if selected.tensor_type not in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
        raise ValueError(f"expected quantized Q4_K or Q6_K, got {selected.tensor_type}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_suffix(".ternary-f16.tmp")
    if scratch.exists():
        raise FileExistsError(scratch)
    row_count, width = int(selected.shape[1]), int(selected.shape[0])
    output = np.memmap(scratch, dtype=np.float16, mode="w+", shape=(row_count, width))
    code_hash = hashlib.sha256()
    scale_hash = hashlib.sha256()
    squared_error = 0.0
    squared_reference = 0.0
    zero_codes = 0
    try:
        for start in range(0, row_count, 32):
            end = min(start + 32, row_count)
            q4_values = gguf.quants.dequantize(selected.data[start:end], selected.tensor_type)
            q4_values = np.asarray(q4_values, dtype=np.float32).reshape(end - start, width)
            ternary, codes, scales = ternarize_g128(q4_values)
            output[start:end] = ternary.astype(np.float16)
            code_hash.update(codes.tobytes())
            scale_hash.update(scales.tobytes())
            zero_codes += int(np.count_nonzero(codes == 0))
            difference = q4_values.astype(np.float64) - ternary.astype(np.float64)
            squared_error += float(np.sum(difference * difference))
            squared_reference += float(np.sum(q4_values.astype(np.float64) ** 2))
            if start % 4096 == 0:
                print(json.dumps({"tensor": tensor_name, "rows_done": end, "rows_total": row_count}), flush=True)
        output.flush()

        writer = gguf.GGUFWriter(destination, arch=reader.fields["general.architecture"].contents())
        for key, field in reader.fields.items():
            if key.startswith("GGUF.") or key == "general.architecture":
                continue
            writer.add_key_value(key, field.contents(), field.types[0], field.types[-1] if len(field.types) > 1 else None)
        writer.add_string("openternary.screen.selected_tensor", tensor_name)
        writer.add_string("openternary.screen.recipe", "Q4_K_M dequantized to G128 AbsMean hard ternary; selected tensor F16")
        for tensor in reader.tensors:
            if tensor.name == tensor_name:
                writer.add_tensor(tensor.name, output)
            else:
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    finally:
        del output
        scratch.unlink(missing_ok=True)

    check = gguf.GGUFReader(destination)
    original_types = {t.name: t.tensor_type for t in reader.tensors}
    changed = [t.name for t in check.tensors if t.tensor_type != original_types[t.name]]
    if changed != [tensor_name] or len(check.tensors) != len(reader.tensors):
        raise AssertionError(f"unexpected tensor type changes: {changed}")
    manifest.write_text(json.dumps({
        "source": str(source),
        "source_sha256": source_hasher.hexdigest(),
        "destination": str(destination),
        "selected_tensor": tensor_name,
        "original_type": str(selected.tensor_type),
        "replacement_type": "F16 representation of hard ternary",
        "shape": [row_count, width],
        "group_size": 128,
        "grouping": "last-dim-rowwise",
        "scale": "FP32 AbsMean",
        "rounding": "nearest ties-to-even",
        "zero_code_fraction": zero_codes / (row_count * width),
        "relative_l2_error_from_q4": (squared_error / squared_reference) ** 0.5,
        "code_sha256": code_hash.hexdigest(),
        "scale_sha256": scale_hash.hexdigest(),
        "changed_tensor_types": changed,
        "tensor_count": len(check.tensors),
        "destination_size": destination.stat().st_size,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--gguf-py", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    build(args.source, args.destination, args.tensor, args.gguf_py, args.manifest)
