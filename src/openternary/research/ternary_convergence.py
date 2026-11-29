"""Exact single-plane G128 proximity and checkpoint stability metrics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConvergenceLimits:
    relative_rms: float = 0.05
    code_flip_fraction: float = 0.001


DEFAULT_LIMITS = ConvergenceLimits()


def nearest_g128_ternary(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find the least-squares symmetric scale and trits for each 128-value group.

    For a fixed number k of nonzero codes, the best assignment uses the k
    largest absolute values and their mean magnitude as scale. Exhaustively
    evaluating k=1..128 therefore finds the global per-group minimum.
    """
    if weight.ndim != 2 or weight.shape[1] % 128 or weight.dtype != torch.float32:
        raise ValueError("expected FP32 rows with width divisible by 128")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("nonfinite weight")
    groups = weight.reshape(-1, 128)
    magnitude, order = torch.sort(groups.abs(), dim=-1, descending=True, stable=True)
    cumulative = magnitude.cumsum(dim=-1)
    sizes = torch.arange(1, 129, device=weight.device, dtype=torch.float32)
    gain = cumulative.square() / sizes
    count = gain.argmax(dim=-1) + 1
    scale = cumulative.gather(1, (count - 1).unsqueeze(-1)).squeeze(-1) / count
    rank = torch.empty_like(order)
    positions = torch.arange(128, device=weight.device).expand_as(order)
    rank.scatter_(1, order, positions)
    codes = torch.where(rank < count.unsqueeze(-1), groups.sign(), 0).to(torch.int8)
    reconstruction = codes.to(torch.float32) * scale.unsqueeze(-1)
    return reconstruction.reshape_as(weight), codes.reshape_as(weight), scale.reshape(weight.shape[0], -1)


def convergence_report(
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    limits: ConvergenceLimits = DEFAULT_LIMITS,
) -> dict[str, float | bool]:
    """Require distance and code stability across three successive snapshots."""
    if limits.relative_rms <= 0 or not 0 <= limits.code_flip_fraction < 1:
        raise ValueError("invalid convergence limits")
    if len(weights) != 3 or any(item.shape != weights[0].shape for item in weights):
        raise ValueError("three same-shaped checkpoints required")
    reconstructions = []
    codes = []
    for weight in weights:
        reconstructed, trits, _ = nearest_g128_ternary(weight)
        reconstructions.append(reconstructed)
        codes.append(trits)
    latest = weights[-1]
    denominator = torch.linalg.vector_norm(latest)
    distance = (
        float(torch.linalg.vector_norm(latest - reconstructions[-1]) / denominator) if denominator > 0 else float("inf")
    )
    first_flip = float((codes[0] != codes[1]).to(torch.float32).mean())
    second_flip = float((codes[1] != codes[2]).to(torch.float32).mean())
    nonzero_fraction = float((codes[-1] != 0).to(torch.float32).mean())
    converged = (
        distance <= limits.relative_rms
        and first_flip <= limits.code_flip_fraction
        and second_flip <= limits.code_flip_fraction
        and nonzero_fraction > 0
    )
    return {
        "converged": converged,
        "relative_rms": distance,
        "first_code_flip_fraction": first_flip,
        "second_code_flip_fraction": second_flip,
        "nonzero_fraction": nonzero_fraction,
    }
