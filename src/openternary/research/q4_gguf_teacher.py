"""Load the frozen text-only Gemma 4 Q4 GGUF into the matching HF model.

This is a research bridge for a Q4 teacher, not a GGUF inference backend.
Callers must compare its outputs with llama.cpp before using teacher targets.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

_GLOBAL_NAMES = {
    "output_norm.weight": "model.language_model.norm.weight",
    "per_layer_model_proj.weight": "model.language_model.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "model.language_model.per_layer_projection_norm.weight",
    "per_layer_token_embd.weight": "model.language_model.embed_tokens_per_layer.weight",
    "token_embd.weight": "model.language_model.embed_tokens.weight",
}
_BLOCK_NAMES = {
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "inp_gate.weight": "per_layer_input_gate.weight",
    "layer_output_scale.weight": "layer_scalar",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "post_norm.weight": "post_per_layer_input_norm.weight",
    "proj.weight": "per_layer_projection.weight",
}
_IGNORED = {"rope_freqs.weight"}


def gguf_to_hf_text_name(name: str) -> str | None:
    """Map every stored GGUF text tensor except derived RoPE frequencies."""
    if name in _IGNORED:
        return None
    if name in _GLOBAL_NAMES:
        return _GLOBAL_NAMES[name]
    parts = name.split(".", 2)
    if len(parts) != 3 or parts[0] != "blk" or not parts[1].isdigit():
        raise ValueError(f"unknown Gemma GGUF tensor: {name}")
    layer = int(parts[1])
    if layer not in range(35) or parts[2] not in _BLOCK_NAMES:
        raise ValueError(f"unknown Gemma GGUF tensor: {name}")
    return f"model.language_model.layers.{layer}.{_BLOCK_NAMES[parts[2]]}"


def text_tensor_plan(reader: Any, model: torch.nn.Module) -> list[tuple[Any, torch.Tensor]]:
    """Validate the complete text tensor inventory before changing any parameter."""
    expected = {
        name: tensor
        for name, tensor in model.state_dict(keep_vars=True).items()
        if name.startswith("model.language_model.")
    }
    plan: list[tuple[Any, torch.Tensor]] = []
    seen: set[str] = set()
    for tensor in reader.tensors:
        name = gguf_to_hf_text_name(tensor.name)
        if name is None:
            continue
        if name in seen or name not in expected:
            raise ValueError(f"duplicate or missing HF text parameter: {name}")
        gguf_shape = tuple(int(value) for value in reversed(tensor.shape))
        if gguf_shape != tuple(expected[name].shape):
            raise ValueError(f"shape mismatch: {tensor.name}: {gguf_shape} != {tuple(expected[name].shape)}")
        seen.add(name)
        plan.append((tensor, expected[name]))
    if seen != set(expected) or len(plan) != 540:
        missing = sorted(set(expected) - seen)
        raise ValueError(f"incomplete Gemma text mapping: {len(plan)} mapped, missing={missing[:8]}")
    return plan


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def load_q4_text_weights(
    model: torch.nn.Module,
    source: Path,
    *,
    expected_sha256: str,
    rows_per_chunk: int = 32,
) -> dict[str, object]:
    """Replace the HF text weights with values dequantized from an exact GGUF.

    Vision/audio weights remain as loaded. The returned manifest identifies the
    bridge; it does not assert numerical equivalence with llama.cpp.
    """
    if rows_per_chunk < 1 or len(expected_sha256) != 64:
        raise ValueError("invalid chunk size or source SHA-256")
    source = source.resolve(strict=True)
    actual_hash = sha256_file(source)
    if actual_hash != expected_sha256:
        raise ValueError("GGUF source hash mismatch")
    try:
        gguf = importlib.import_module("gguf")
    except ImportError as exc:
        raise RuntimeError("gguf Python package is required for the Q4 teacher bridge") from exc
    reader = gguf.GGUFReader(source)
    plan = text_tensor_plan(reader, model)
    copied = 0
    for tensor, parameter in plan:
        rows = int(parameter.shape[0]) if parameter.ndim == 2 else 1
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            raw = tensor.data[start:stop] if parameter.ndim == 2 else tensor.data
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                values = np.asarray(raw, dtype=np.float32)
            elif tensor.tensor_type == gguf.GGMLQuantizationType.F16:
                values = np.asarray(raw, dtype=np.float16)
            else:
                values = gguf.quants.dequantize(raw, tensor.tensor_type)
            values = np.asarray(values).reshape(
                (stop - start, *parameter.shape[1:]) if parameter.ndim == 2 else parameter.shape
            )
            destination = parameter[start:stop] if parameter.ndim == 2 else parameter
            destination.copy_(torch.from_numpy(values.copy()).to(device=parameter.device, dtype=parameter.dtype))
        copied += 1
    return {
        "gguf_sha256": actual_hash,
        "gguf_tensors": len(reader.tensors),
        "text_parameters_loaded": copied,
        "derived_rope_tensor_ignored": True,
        "bridge": "gguf-dequantize-to-HF-text-v1",
        "parity_with_llama_cpp": "UNVERIFIED",
    }
