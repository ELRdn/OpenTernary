"""Research-only, low-memory symmetric ternary Linear modules."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import cast

import torch
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint

from openternary.quant.grouping import quantize_groupwise
from openternary.research.global_ternary.math import rotate_last_dim, rotate_last_dim_stable, symmetric_hard_ste


class LRQATTernaryLinear(torch.nn.Module):
    """Learn a low-rank correction inside hard rounding, never as runtime residual."""

    cayley: torch.Tensor
    initial_scale: torch.Tensor

    def __init__(
        self,
        source: torch.nn.Linear,
        cayley: torch.Tensor,
        *,
        name: str,
        rank: int,
        seed: int,
        stable_rotation: bool = False,
    ) -> None:
        super().__init__()
        if rank < 0 or not name or source.in_features % 128 or cayley.shape != (128, 128):
            raise ValueError("invalid LR-QAT rank, target name, shape, or rotation")
        source.requires_grad_(False)
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.bias = source.bias
        self.name = name
        self.rank = rank
        self.stable_rotation = stable_rotation
        self.lambda_mix = 1.0
        self.register_buffer("cayley", cayley.detach().to(source.weight.device, dtype=torch.float32).clone())
        with torch.no_grad():
            rotated = rotate_last_dim(source.weight, self.cayley)
            # Keep the exact FP32 frozen basis on CPU. It is not a registered
            # buffer, so a later model.to(cuda) cannot silently move all 205
            # dense bases into the limited GPU memory.
            self._rotated_cpu = rotated.detach().cpu().contiguous()
            quantized = quantize_groupwise(rotated, 128)
            initial_scale = quantized.scales.reshape(source.out_features, source.in_features // 128)
            initial_codes = quantized.codes
            safe_scale = initial_scale.repeat_interleave(128, dim=-1).clamp_min(1e-30)
            initial_hard = torch.round(rotated / safe_scale).clamp(-1, 1).to(torch.int8)
            initial_hard = torch.where(initial_scale.repeat_interleave(128, dim=-1) > 0, initial_hard, 0)
            if not torch.equal(initial_hard, initial_codes):
                raise ValueError(f"initial hard code mismatch: {name}")
        self.register_buffer("initial_scale", initial_scale.detach().clone())
        self.log_scale = torch.nn.Parameter(torch.where(initial_scale > 0, initial_scale.clamp_min(1e-30).log(), 0))
        if rank:
            digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
            generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little"))
            self.adapter_a = torch.nn.Parameter(
                torch.randn(rank, source.in_features, generator=generator, dtype=torch.float32).to(source.weight.device)
                * 0.01
            )
            self.adapter_b = torch.nn.Parameter(
                torch.zeros(source.out_features, rank, dtype=torch.float32, device=source.weight.device)
            )
        else:
            self.register_parameter("adapter_a", None)
            self.register_parameter("adapter_b", None)

    def _weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rotated = self._rotated_cpu.to(self.cayley.device, non_blocking=True)
        safe_initial = self.initial_scale.repeat_interleave(128, dim=-1).clamp_min(1e-30)
        normalized = rotated / safe_initial
        if self.rank:
            assert self.adapter_a is not None and self.adapter_b is not None
            normalized = normalized + self.adapter_b @ self.adapter_a
        codes = symmetric_hard_ste(normalized)
        scales = torch.where(self.initial_scale > 0, self.log_scale.exp(), 0)
        hard = codes * scales.repeat_interleave(128, dim=-1)
        return rotated, hard, scales

    def _forward_impl(self, values: torch.Tensor) -> torch.Tensor:
        rotated, hard, _ = self._weights()
        effective = (1 - self.lambda_mix) * rotated + self.lambda_mix * hard
        rotate = rotate_last_dim_stable if self.stable_rotation else rotate_last_dim
        mapped = rotate(values, self.cayley).to(values.dtype)
        return functional.linear(mapped, effective.to(values.dtype), self.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return cast(torch.Tensor, checkpoint(self._forward_impl, values, use_reentrant=False))
        return self._forward_impl(values)

    @torch.no_grad()
    def hard_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Canonical GPU-selected symbols and FP32 scales for a detached export."""
        _, hard, scales = self._weights()
        codes = symmetric_hard_ste(
            self._rotated_cpu.to(self.cayley.device)
            / self.initial_scale.repeat_interleave(128, dim=-1).clamp_min(1e-30)
            + (self.adapter_b @ self.adapter_a if self.rank else 0)
        ).to(torch.int8)
        if not torch.allclose(hard, codes.float() * scales.repeat_interleave(128, dim=-1), atol=0, rtol=0):
            raise ValueError(f"hard snapshot mismatch: {self.name}")
        if not torch.isfinite(scales).all() or (scales < 0).any() or not torch.all((codes >= -1) & (codes <= 1)):
            raise ValueError(f"invalid ternary snapshot: {self.name}")
        return codes.cpu(), scales.cpu()


def install_global_ternary(
    model: torch.nn.Module,
    rotations: Mapping[str, torch.Tensor],
    *,
    rank: int,
    seed: int,
    stable_rotation: bool = False,
) -> dict[str, LRQATTernaryLinear]:
    """Replace exactly the supplied Linear targets; caller verifies canonical names."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules: dict[str, LRQATTernaryLinear] = {}
    for name, cayley in sorted(rotations.items()):
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        source = getattr(parent, child_name)
        if not isinstance(source, torch.nn.Linear):
            raise TypeError(f"expected Linear target: {name}")
        replacement = LRQATTernaryLinear(
            source, cayley, name=name, rank=rank, seed=seed, stable_rotation=stable_rotation
        )
        setattr(parent, child_name, replacement)
        modules[name] = replacement
    return modules
