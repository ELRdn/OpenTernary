"""Byte accounting for a text GGUF and hypothetical single-plane G128 packing."""

from __future__ import annotations

from typing import Any

from openternary.research.q4_gguf_teacher import gguf_to_hf_text_name


def g128_two_bit_bytes(shape: tuple[int, ...]) -> int | None:
    """Payload for 2-bit trits and one FP16 scale per 128 input weights."""
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1 or shape[1] % 128:
        return None
    count = shape[0] * shape[1]
    return count // 4 + count // 128 * 2


def is_canonical_projection(hf_name: str) -> bool:
    parts = hf_name.split(".")
    if len(parts) != 7 or parts[:3] != ["model", "language_model", "layers"]:
        return False
    if not parts[3].isdigit() or not 0 <= int(parts[3]) < 35 or parts[-1] != "weight":
        return False
    role = ".".join(parts[4:6])
    if role in {"self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}:
        return True
    return int(parts[3]) < 15 and role in {"self_attn.k_proj", "self_attn.v_proj"}


def footprint_inventory(reader: Any, file_bytes: int) -> dict[str, object]:
    if file_bytes <= 0:
        raise ValueError("invalid file size")
    entries = []
    for tensor in reader.tensors:
        hf_name = gguf_to_hf_text_name(tensor.name)
        if hf_name is None:
            continue
        shape = tuple(int(value) for value in reversed(tensor.shape))
        count = 1
        for value in shape:
            count *= value
        possible = g128_two_bit_bytes(shape)
        entries.append(
            {
                "gguf_name": tensor.name,
                "hf_name": hf_name,
                "shape": list(shape),
                "parameters": count,
                "current_payload_bytes": int(tensor.data.nbytes),
                "g128_two_bit_payload_bytes": possible,
                "canonical_205": is_canonical_projection(hf_name),
            }
        )
    if len(entries) != 540 or sum(bool(item["canonical_205"]) for item in entries) != 205:
        raise ValueError("unexpected Gemma 4 text tensor inventory")
    total_parameters = sum(int(item["parameters"]) for item in entries)
    eligible_parameters = sum(
        int(item["parameters"]) for item in entries if item["g128_two_bit_payload_bytes"] is not None
    )
    current_payload = sum(int(item["current_payload_bytes"]) for item in entries)
    packed_payload = sum(int(item["g128_two_bit_payload_bytes"] or item["current_payload_bytes"]) for item in entries)
    # Header/metadata/alignment are a conservative carry-over, not an export measurement.
    overhead = max(0, file_bytes - current_payload)
    return {
        "tensor_count": len(entries),
        "canonical_targets": 205,
        "parameters": total_parameters,
        "g128_eligible_parameters": eligible_parameters,
        "current_file_bytes": file_bytes,
        "current_effective_bpw": file_bytes * 8 / total_parameters,
        "estimated_all_eligible_file_bytes": packed_payload + overhead,
        "estimated_all_eligible_bpw": (packed_payload + overhead) * 8 / total_parameters,
        "estimate_only": True,
        "largest_unconverted_by_bytes": sorted(
            (item for item in entries if not item["canonical_205"]),
            key=lambda item: int(item["current_payload_bytes"]),
            reverse=True,
        )[:25],
        "entries": entries,
    }
