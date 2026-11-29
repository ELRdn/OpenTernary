"""Qwen3 symmetric ternary fitting, deployment-aware linear, and direct GGUF export."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from openternary.quant.rotation import signed_hadamard_last_dim
from openternary.research.global_ternary.math import symmetric_hard_ste
from openternary.research.qwen_codec import pack

ROLES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def projection_names(layers: int) -> dict[str, str]:
    if layers <= 0:
        raise ValueError("positive layer count required")
    return {
        f"model.layers.{layer}.{role}": f"blk.{layer}.{name}.weight"
        for layer in range(layers)
        for role, name in ROLES.items()
    }


def signs_hex(signs: torch.Tensor) -> str:
    values = signs.detach().cpu().numpy()
    if values.ndim != 1 or len(values) % 128 or not np.isin(values, [-1, 1]).all():
        raise ValueError("require one signed H128 vector per input column")
    bits = (values > 0).astype(np.uint8).reshape(-1, 4)
    return "".join(f"{int(v):x}" for v in (bits * [1, 2, 4, 8]).sum(axis=1))


def weighted_fit(
    weight: torch.Tensor, importance: torch.Tensor, iterations: int = 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alternating weighted code/scale least squares, with deployable FP16 scales."""
    if weight.ndim != 2 or weight.shape[-1] % 128 or importance.shape != (weight.shape[-1],):
        raise ValueError("require matrix with G128 columns and per-column importance")
    if (
        iterations < 1
        or not torch.isfinite(weight).all()
        or not torch.isfinite(importance).all()
        or (importance < 0).any()
    ):
        raise ValueError("invalid fitting domain")
    x = weight.float().reshape(weight.shape[0], -1, 128)
    h = importance.float().reshape(1, -1, 128)
    if not (h.sum(dim=-1) > 0).all():
        raise ValueError("each group requires positive calibration importance")
    scale = (x.abs() * h).sum(-1) / h.sum(-1)
    for _ in range(iterations):
        codes = torch.round(x / scale.clamp_min(2**-24)[..., None]).clamp(-1, 1)
        denominator = (h * codes.square()).sum(-1)
        scale = torch.where(denominator > 0, (h * x * codes).sum(-1) / denominator.clamp_min(1e-30), 0)
    if (scale > 65504).any():
        raise ValueError("FP16 scale overflow")
    scale = scale.half().float()
    codes = torch.where(scale[..., None] > 0, torch.round(x / scale.clamp_min(2**-24)[..., None]).clamp(-1, 1), 0)
    return codes.reshape_as(weight).to(torch.int8), scale


def gptq_fit(
    weight: torch.Tensor, hessian: torch.Tensor, *, damping: float = 0.01, iterations: int = 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """G128 scale fitting with sequential GPTQ inverse-Cholesky error compensation."""
    columns = weight.shape[-1]
    if weight.ndim != 2 or columns % 128 or hessian.shape != (columns, columns) or not 0 < damping <= 1:
        raise ValueError("invalid GPTQ geometry/damping")
    if not torch.isfinite(hessian).all():
        raise ValueError("require finite symmetric activation Hessian")
    # FP32 Gram accumulation/rotation has tiny skew; judge it against the matrix scale.
    asymmetry = (hessian - hessian.T).abs().max()
    if asymmetry > 1e-6 * hessian.abs().max().clamp_min(torch.finfo(torch.float32).tiny):
        raise ValueError("require finite symmetric activation Hessian")
    work = weight.float().clone()
    h = ((hessian + hessian.T) * 0.5).float()
    diagonal = h.diagonal()
    dead = diagonal == 0
    if (diagonal < 0).any() or not (diagonal > 0).any():
        raise ValueError("invalid calibration Hessian diagonal")
    work[:, dead] = 0
    diagonal[dead] = 1
    importance = diagonal.clone()
    diagonal.add_(damping * diagonal.mean())
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    all_codes, all_scales = [], []
    for start in range(0, columns, 128):
        _, scales = weighted_fit(work[:, start : start + 128], importance[start : start + 128], iterations)
        scale = scales[:, 0]
        codes = torch.empty((weight.shape[0], 128), dtype=torch.int8, device=weight.device)
        for column in range(start, start + 128):
            current = work[:, column].clone()
            code = torch.where(scale > 0, torch.round(current / scale.clamp_min(2**-24)).clamp(-1, 1), 0)
            codes[:, column - start] = code.to(torch.int8)
            error = (current - code * scale) / inverse[column, column]
            work[:, column:] -= error[:, None] * inverse[column, column:][None, :]
        all_codes.append(codes)
        all_scales.append(scale)
    return torch.cat(all_codes, dim=1), torch.stack(all_scales, dim=1)


class TernaryLinear(torch.nn.Module):
    """Single-plane STE; hard forward uses FP16-rounded scales and fixed stored signs."""

    signs: torch.Tensor | None

    def __init__(
        self, weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, signs: torch.Tensor | None = None
    ):
        super().__init__()
        if weight.ndim != 2 or weight.shape != codes.shape or weight.shape[-1] % 256:
            raise ValueError("require matrix with 256-aligned columns")
        if scales.shape != (weight.shape[0], weight.shape[1] // 128):
            raise ValueError("scale shape mismatch")
        if not torch.isfinite(weight).all() or not torch.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("finite weights and nonnegative scales required")
        if not ((codes >= -1) & (codes <= 1) & (codes == codes.round())).all():
            raise ValueError("invalid ternary codes")
        # Project BF16-derived latent values into the fitted codes' rounding cells.
        unit = scales.float().clamp_min(2**-24)[..., None]
        z = weight.detach().float().reshape(*scales.shape, 128) / unit
        target = codes.reshape_as(z).float()
        latent = torch.maximum(target - 0.49, torch.minimum(target + 0.49, z)) * unit
        self.weight = torch.nn.Parameter(latent.reshape_as(weight).clone())
        self.log_scale = torch.nn.Parameter(scales.float().clamp_min(2**-24).log())
        self.register_buffer("signs", signs.detach().to(torch.int8) if signs is not None else None)
        self.hardness = 1.0

    def effective(self) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.log_scale.exp()
        rounded = raw.half().float()
        scale = raw + (rounded - raw).detach()
        latent = self.weight.reshape(*scale.shape, 128)
        codes = symmetric_hard_ste(latent / scale.clamp_min(2**-24)[..., None])
        hard = codes * scale[..., None]
        return ((1 - self.hardness) * latent + self.hardness * hard).reshape_as(self.weight), scale

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        x = values.float()
        if self.signs is not None:
            x = signed_hadamard_last_dim(x, 128, self.signs)
        weight, _ = self.effective()
        return F.linear(x, weight).to(values.dtype)

    @torch.no_grad()
    def hard_snapshot(self) -> dict[str, torch.Tensor]:
        scale = self.log_scale.exp().half()
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("invalid hard export scales")
        codes = torch.round(self.weight.reshape(*scale.shape, 128) / scale.float()[..., None]).clamp(-1, 1)
        return {
            "codes": codes.reshape_as(self.weight).to(torch.int8).cpu(),
            "scales": scale.cpu(),
            **({"signs": self.signs.cpu()} if self.signs is not None else {}),
        }


def copy_gguf(
    base: Path,
    output: Path,
    replacements: dict[str, tuple[np.ndarray, Any]],
    *,
    omit: set[str] | None = None,
    metadata: dict[str, str] | None = None,
) -> dict:
    """Write a standalone file atomically, preserving all untouched tensor bytes."""
    import gguf

    if output.exists() or output.resolve() == base.resolve():
        raise ValueError("require a fresh output GGUF")
    reader = gguf.GGUFReader(base)
    names = {t.name for t in reader.tensors}
    omit = omit or set()
    if not set(replacements) <= names or not omit <= names or set(replacements) & omit:
        raise ValueError("unknown or conflicting GGUF replacement")
    temporary = output.with_suffix(output.suffix + ".incomplete")
    if temporary.exists():
        temporary.rename(temporary.with_name(temporary.name + f".preserved-{time.time_ns()}"))
    writer = gguf.GGUFWriter(temporary, "qwen3", use_temp_file=True)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in (metadata or {}):
            continue
        writer.add_key_value(
            name,
            field.contents(),
            field.types[0],
            field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None,
        )
    for name, value in (metadata or {}).items():
        writer.add_string(name, value)
    payloads = {}
    shapes = {tensor.name: tensor.shape.tolist() for tensor in reader.tensors}
    for tensor in reader.tensors:
        if tensor.name in omit:
            continue
        data, dtype = replacements.get(tensor.name, (tensor.data, tensor.tensor_type))
        if np.asarray(data).size == 0:
            raise ValueError("empty tensor payload")
        writer.add_tensor(tensor.name, data, raw_dtype=dtype)
        payloads[tensor.name] = hashlib.sha256(data).hexdigest()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    check = gguf.GGUFReader(temporary)
    if any(tensor.shape.tolist() != shapes[tensor.name] for tensor in check.tensors):
        raise ValueError("GGUF replacement changed a tensor shape")
    if {t.name: hashlib.sha256(t.data).hexdigest() for t in check.tensors} != payloads:
        raise ValueError("GGUF payload roundtrip failed")
    # Close Windows memmaps before the atomic rename.
    del check
    temporary.replace(output)
    return {"file_bytes": output.stat().st_size, "payload_sha256": payloads}


def export_snapshots(base: Path, output: Path, snapshots: dict[str, dict[str, torch.Tensor]]) -> dict:
    import gguf

    replacements, metadata = {}, {"openternary.codec": "OT_TQ1_G128/v1;56B/256;G128;H128-normalized"}
    for name, snapshot in snapshots.items():
        replacements[name] = (
            pack(snapshot["codes"].numpy(), snapshot["scales"].numpy()),
            gguf.GGMLQuantizationType.OT_TQ1_G128,
        )
        if "signs" in snapshot:
            metadata[f"openternary.rotation.{name}"] = signs_hex(snapshot["signs"])
    return copy_gguf(base, output, replacements, metadata=metadata)
