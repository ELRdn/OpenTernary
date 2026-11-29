"""Restore actual GGUF values and mirror the pinned CPU's Q8_K activation path."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from openternary.quant.rotation import signed_hadamard_last_dim
from openternary.research.qwen_codec import TYPE_ID, dequantize
from openternary.research.qwen_ternary import projection_names


def activation_q8_k(values: torch.Tensor) -> torch.Tensor:
    if values.shape[-1] % 256:
        raise ValueError("Q8_K requires 256-aligned activations")
    x = values.float().reshape(*values.shape[:-1], -1, 256)
    with torch.no_grad():
        index = x.abs().argmax(dim=-1, keepdim=True)
        signed_max = x.gather(-1, index)
        inverse = torch.where(signed_max != 0, -127.0 / signed_max, 0)
        scale = torch.where(inverse != 0, 1.0 / inverse, 0)
        hard = torch.round(x * inverse).clamp(-128, 127) * scale
    return (x + (hard - x).detach()).reshape_as(values)


class DeployedLinear(torch.nn.Module):
    weight: torch.Tensor
    signs: torch.Tensor | None

    def __init__(self, weight: torch.Tensor, *, quantized_activations: bool = True, signs: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight.detach().float())
        self.quantized_activations = quantized_activations
        self.register_buffer("signs", signs)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        x = values.float()
        if self.signs is not None:
            x = signed_hadamard_last_dim(x, 128, self.signs)
        if self.quantized_activations:
            x = activation_q8_k(x)
        return F.linear(x, self.weight).to(values.dtype)


def restore_gguf(model: Qwen3ForCausalLM, path: Path) -> dict[str, str]:
    import gguf

    reader = gguf.GGUFReader(path)
    arithmetic = reader.fields.get("openternary.reference_f32")
    reference_f32 = arithmetic is not None and arithmetic.contents() == "v1"
    tensors = {t.name: t for t in reader.tensors}
    model.config.tie_word_embeddings = "output.weight" not in tensors
    mapping = projection_names(model.config.num_hidden_layers)
    mapping.update({"model.embed_tokens": "token_embd.weight", "model.norm": "output_norm.weight"})
    for layer in range(model.config.num_hidden_layers):
        for hf, native in (
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
        ):
            mapping[f"model.layers.{layer}.{hf}"] = f"blk.{layer}.{native}.weight"
    mapping["lm_head"] = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    expected = set(mapping.values())
    if set(tensors) != expected:
        raise ValueError(f"unhandled/missing deployed tensors: {set(tensors) ^ expected}")
    supported = {
        gguf.GGMLQuantizationType.IQ3_S,
        gguf.GGMLQuantizationType.IQ3_XXS,
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q6_K,
        gguf.GGMLQuantizationType.F32,
        gguf.GGMLQuantizationType(TYPE_ID),
    }
    types = {}
    for name, native in mapping.items():
        tensor = tensors[native]
        decoded = (
            dequantize(tensor.data)
            if tensor.tensor_type == TYPE_ID
            else gguf.dequantize(tensor.data, tensor.tensor_type)
        )
        values = torch.from_numpy(decoded.copy()).float()
        original = model.get_submodule(name)
        if tuple(values.shape) != tuple(original.get_parameter("weight").shape):
            raise ValueError(f"deployed shape mismatch: {name}")
        if (
            native.endswith(
                (
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "ffn_up.weight",
                    "ffn_gate.weight",
                    "ffn_down.weight",
                )
            )
            or name == "lm_head"
        ):
            if tensor.tensor_type not in supported:
                raise ValueError(f"unsupported protected CPU activation type: {name}/{tensor.tensor_type}")
            signs = None
            rotation = reader.fields.get(f"openternary.rotation.{native}")
            if rotation is not None:
                signs = torch.tensor(
                    [1 if int(char, 16) & (1 << bit) else -1 for char in rotation.contents() for bit in range(4)],
                    dtype=torch.int8,
                )
            quantized = not reference_f32 and tensor.tensor_type not in {
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType(TYPE_ID),
            }
            model.set_submodule(name, DeployedLinear(values, quantized_activations=quantized, signs=signs))
        else:
            original.weight = torch.nn.Parameter(values, requires_grad=False)
        types[name] = tensor.tensor_type.name
    return types
