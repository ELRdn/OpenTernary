"""Verify that a single-site GGUF screen changes only its nominated tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_bytes(left: np.ndarray, right: np.ndarray) -> bool:
    if left.nbytes != right.nbytes:
        return False
    a = memoryview(left).cast("B")
    b = memoryview(right).cast("B")
    return all(a[pos : pos + 8_388_608] == b[pos : pos + 8_388_608] for pos in range(0, left.nbytes, 8_388_608))


def audit(source: Path, candidate: Path, manifest: Path, gguf_py: Path) -> dict[str, object]:
    sys.path.insert(0, str(gguf_py))
    import gguf

    record = json.loads(manifest.read_text(encoding="utf-8"))
    source_hash = sha256_file(source)
    if source_hash != record["source_sha256"]:
        raise AssertionError("Q4 source hash mismatch")
    a = gguf.GGUFReader(source)
    b = gguf.GGUFReader(candidate)
    if len(a.tensors) != len(b.tensors) or len(a.tensors) != record["tensor_count"]:
        raise AssertionError("tensor count differs")
    target = record["selected_tensor"]
    untouched = 0
    code_hash = hashlib.sha256()
    scale_hash = hashlib.sha256()
    for original, modified in zip(a.tensors, b.tensors, strict=True):
        if original.name != modified.name or not np.array_equal(original.shape, modified.shape):
            raise AssertionError("tensor name or shape differs")
        if original.name != target:
            if original.tensor_type != modified.tensor_type or not same_bytes(original.data, modified.data):
                raise AssertionError(f"untouched tensor changed: {original.name}")
            untouched += 1
            continue
        if modified.tensor_type != gguf.GGMLQuantizationType.F16:
            raise AssertionError("selected tensor is not F16 hard ternary screen")
        rows, width = int(original.shape[1]), int(original.shape[0])
        for start in range(0, rows, 32):
            end = min(start + 32, rows)
            values = np.asarray(gguf.quants.dequantize(original.data[start:end], original.tensor_type), dtype=np.float32)
            groups = values.reshape(end - start, -1, 128)
            scales = np.mean(np.abs(groups), axis=-1, dtype=np.float32)
            divisor = np.where(scales == 0, np.float32(1), scales)
            codes = np.clip(np.rint(groups / divisor[..., None]), -1, 1).astype(np.int8)
            expected = (codes.astype(np.float32) * scales[..., None]).reshape(end - start, width).astype(np.float16)
            if not np.array_equal(expected, modified.data[start:end]):
                raise AssertionError(f"selected tensor differs from hard ternary at row {start}")
            code_hash.update(codes.tobytes())
            scale_hash.update(scales.tobytes())
    if untouched != len(a.tensors) - 1:
        raise AssertionError("selected tensor missing")
    if code_hash.hexdigest() != record["code_sha256"] or scale_hash.hexdigest() != record["scale_sha256"]:
        raise AssertionError("hard ternary code or scale hash differs")
    return {
        "source_sha256": source_hash,
        "candidate_sha256": sha256_file(candidate),
        "selected_tensor": target,
        "unchanged_tensors_byte_identical": untouched,
        "selected_hard_ternary_f16_exact": True,
        "code_sha256": code_hash.hexdigest(),
        "scale_sha256": scale_hash.hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--gguf-py", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.source, args.candidate, args.manifest, args.gguf_py)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
