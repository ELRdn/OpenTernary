"""Fail-closed validation of the v1 arithmetic; preserve the archived v1 implementation."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as functional

from openternary.research.catq_no_rotation import CatQTernaryLinear, grouped_quantize, install_catq_targets


def checked_grouped_quantize(
    values: torch.Tensor,
    mu: torch.Tensor,
    scale: torch.Tensor,
    threshold: torch.Tensor,
    *,
    hard: bool,
    sharpness: float,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same finite-domain forward/backward; reject nonrepresentable exp and outputs."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    for factor in (scale, threshold):
        transformed = factor.detach().exp()
        if not torch.isfinite(transformed).all() or (transformed <= 0).any():
            raise ValueError("factor exponential overflow or underflow")
    actual_threshold = 0.5 * threshold.detach().exp()
    if not torch.isfinite(actual_threshold).all() or (actual_threshold <= 0).any():
        raise ValueError("effective threshold overflow or underflow")
    result = grouped_quantize(values, mu, scale, threshold, hard=hard, sharpness=sharpness, epsilon=epsilon)
    if not torch.isfinite(result[0]).all() or not torch.isfinite(result[2]).all() or (result[2] <= 0).any():
        raise ValueError("nonrepresentable effective weight or scale")
    return result


class CheckedCatQLinear(CatQTernaryLinear):
    """V1 parameterization with finite-range checks for new follow-up runs."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            return super().forward(values)
        weight, _, _ = checked_grouped_quantize(
            self._values(),
            self.mu_factor,
            self.log_scale_factor,
            self.log_threshold_factor,
            hard=self.hard,
            sharpness=self.sharpness,
        )
        return functional.linear(values, weight.to(values.dtype), self.bias)


def install_checked_targets(
    model: torch.nn.Module, names: tuple[str, ...], **kwargs: Any
) -> dict[str, CatQTernaryLinear]:
    modules = install_catq_targets(model, names, **kwargs)
    # No tensors, RNG, arithmetic or parameter names change; only the forward guard differs.
    for module in modules.values():
        module.__class__ = CheckedCatQLinear
    return modules


def rank0_scale_threshold(source: torch.nn.Linear, *, name: str) -> CheckedCatQLinear:
    """Explicit rank0 ablation: fixed centre, train scale and threshold only."""
    module = CheckedCatQLinear(source, name=name, rank=0, seed=42)
    module.mu_factor.requires_grad_(False)
    return module
