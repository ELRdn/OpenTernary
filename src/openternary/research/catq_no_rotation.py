"""Research-only symmetric G128 CAT-Q-inspired quantization, with no rotation.

This is an independent Gemma adaptation, not the unpublished CAT-Q trainer.
The learned centre affects code assignment only; deployment is scale * trit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import cast

import torch
import torch.nn.functional as functional

GROUP_SIZE = 128
RECIPE_VERSION = "catq-inspired-no-rotation-g128-v1"


def soft_trits(z: torch.Tensor, threshold: torch.Tensor, sharpness: float) -> torch.Tensor:
    """Continuous proxy; the s=0 limit is exactly z."""
    if not 0 <= sharpness <= 30:
        raise ValueError("sharpness must be between 0 and 30")
    if sharpness < 1e-5:
        return z
    s = torch.as_tensor(sharpness, dtype=z.dtype, device=z.device)
    return (torch.tanh(s * (z - threshold)) + torch.tanh(s * (z + threshold))) / (2 * torch.tanh(s))


def hard_trits(z: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Strict boundaries produce zero at exactly +/- threshold."""
    return torch.where(z > threshold, 1, torch.where(z < -threshold, -1, 0)).to(z.dtype)


def grouped_quantize(
    values: torch.Tensor,
    mu_factor: torch.Tensor,
    log_scale_factor: torch.Tensor,
    log_threshold_factor: torch.Tensor,
    *,
    hard: bool,
    sharpness: float,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return effective weights, integer codes, FP32 scales.

    Statistics remain in the autograd graph. All factors are shaped [rows, cols/128].
    The hard path uses the soft proxy only in backward. No centre is restored.
    """
    if values.ndim != 2 or values.shape[1] % GROUP_SIZE or values.dtype != torch.float32:
        raise ValueError("values must be FP32 row-major G128 weights")
    if epsilon <= 0 or not torch.isfinite(values).all():
        raise ValueError("invalid epsilon or nonfinite weights")
    shape = (values.shape[0], values.shape[1] // GROUP_SIZE)
    if any(
        t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in (mu_factor, log_scale_factor, log_threshold_factor)
    ):
        raise ValueError("invalid factor shape/dtype/value")
    grouped = values.reshape(*shape, GROUP_SIZE)
    mu0 = grouped.mean(dim=-1)
    alpha0 = (grouped - mu0.unsqueeze(-1)).abs().mean(dim=-1) + epsilon
    mu = mu0 + torch.tanh(mu_factor) * alpha0
    alpha = log_scale_factor.exp() * alpha0
    threshold = 0.5 * log_threshold_factor.exp()
    z = (grouped - mu.unsqueeze(-1)) / alpha.unsqueeze(-1)
    codes = hard_trits(z, threshold.unsqueeze(-1)).to(torch.int8)
    smooth = soft_trits(z, threshold.unsqueeze(-1), sharpness)
    used = codes.to(torch.float32) + (smooth - smooth.detach()) if hard else smooth
    return (used * alpha.unsqueeze(-1)).reshape_as(values), codes.reshape_as(values), alpha


class CatQTernaryLinear(torch.nn.Module):
    """One frozen source Linear plus optional low-rank correction inside quantization."""

    def __init__(
        self,
        source: torch.nn.Linear,
        *,
        name: str,
        rank: int,
        seed: int,
        stable_lowrank_cpu: bool = False,
        stable_lowrank_outer: bool = False,
    ) -> None:
        super().__init__()
        if not name or rank < 0 or source.in_features % GROUP_SIZE or source.weight.ndim != 2:
            raise ValueError("invalid name, rank or G128 target")
        if source.bias is not None:
            source.bias.requires_grad_(False)
        self.name = name
        self.rank = rank
        self.stable_lowrank_cpu = stable_lowrank_cpu
        self.stable_lowrank_outer = stable_lowrank_outer
        if stable_lowrank_cpu and stable_lowrank_outer:
            raise ValueError("choose one low-rank diagnostic operator")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.bias = source.bias
        self.hard = False
        self.sharpness = 1.0
        self.quant_enabled = True
        self._weight_cpu = source.weight.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        groups = (source.out_features, source.in_features // GROUP_SIZE)
        device = source.weight.device
        self.mu_factor = torch.nn.Parameter(torch.zeros(groups, device=device, dtype=torch.float32))
        self.log_scale_factor = torch.nn.Parameter(torch.zeros(groups, device=device, dtype=torch.float32))
        self.log_threshold_factor = torch.nn.Parameter(torch.zeros(groups, device=device, dtype=torch.float32))
        if rank:
            digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
            generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little"))
            self.adapter_a = torch.nn.Parameter(
                0.01 * torch.randn(rank, source.in_features, generator=generator, dtype=torch.float32).to(device)
            )
            self.adapter_b = torch.nn.Parameter(
                torch.zeros(source.out_features, rank, device=device, dtype=torch.float32)
            )
        else:
            self.register_parameter("adapter_a", None)
            self.register_parameter("adapter_b", None)

    def _values(self) -> torch.Tensor:
        weight = self._weight_cpu.to(self.mu_factor.device)
        if self.rank:
            assert self.adapter_a is not None and self.adapter_b is not None
            if self.stable_lowrank_cpu:
                correction = (self.adapter_b.cpu() @ self.adapter_a.cpu()).to(weight.device)
            elif self.stable_lowrank_outer:
                correction = torch.zeros_like(weight)
                for index in range(self.rank):
                    correction = correction + self.adapter_b[:, index, None] * self.adapter_a[index, None, :]
            else:
                correction = self.adapter_b @ self.adapter_a
            weight = weight + correction / self.rank
        return weight

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.quant_enabled:
            weight, _, _ = grouped_quantize(
                self._values(),
                self.mu_factor,
                self.log_scale_factor,
                self.log_threshold_factor,
                hard=self.hard,
                sharpness=self.sharpness,
            )
        else:
            weight = self._weight_cpu.to(self.mu_factor.device)
        return functional.linear(values, weight.to(values.dtype), self.bias)

    @torch.no_grad()
    def hard_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, codes, scales = grouped_quantize(
            self._values(),
            self.mu_factor,
            self.log_scale_factor,
            self.log_threshold_factor,
            hard=True,
            sharpness=self.sharpness,
        )
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f"invalid hard scales: {self.name}")
        return codes.cpu().contiguous(), scales.cpu().contiguous()


class AbsMeanNoRotationLinear(CatQTernaryLinear):
    """Ablation A: raw AbsMean G128 with old-style normalized rank correction."""

    def __init__(self, source: torch.nn.Linear, *, name: str, seed: int) -> None:
        super().__init__(source, name=name, rank=8, seed=seed, stable_lowrank_outer=True)
        with torch.no_grad():
            initial = self._weight_cpu.reshape(self.out_features, -1, GROUP_SIZE).abs().mean(dim=-1)
        self.register_buffer("initial_absmean", initial.to(source.weight.device).clamp_min(1e-6))
        self.mu_factor.requires_grad_(False)
        self.log_threshold_factor.requires_grad_(False)
        self.hard = True

    def _absmean_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.adapter_a is not None and self.adapter_b is not None
        initial = cast(torch.Tensor, self.initial_absmean)
        normalized = self._weight_cpu.to(initial.device) / initial.repeat_interleave(GROUP_SIZE, -1)
        for index in range(self.rank):
            normalized = normalized + self.adapter_b[:, index, None] * self.adapter_a[index, None, :]
        codes = torch.round(normalized).clamp(-1, 1)
        proxy = normalized.clamp(-1, 1)
        used = codes + (proxy - proxy.detach())
        scales = initial * self.log_scale_factor.exp()
        return used * scales.repeat_interleave(GROUP_SIZE, -1), codes.to(torch.int8), scales

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        weights, _, _ = self._absmean_weights()
        return functional.linear(values, weights.to(values.dtype), self.bias)

    @torch.no_grad()
    def hard_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, codes, scales = self._absmean_weights()
        return codes.cpu().contiguous(), scales.cpu().contiguous()


def install_catq_targets(
    model: torch.nn.Module,
    names: tuple[str, ...],
    *,
    rank: int,
    seed: int,
    stable_lowrank_cpu: bool = False,
    stable_lowrank_outer: bool = False,
) -> dict[str, CatQTernaryLinear]:
    """Install an explicit canonical subset. Caller checks names against the manifest."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    installed: dict[str, CatQTernaryLinear] = {}
    for name in names:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        source = getattr(parent, child)
        if not isinstance(source, torch.nn.Linear):
            raise TypeError(f"expected Linear: {name}")
        replacement = CatQTernaryLinear(
            source,
            name=name,
            rank=rank,
            seed=seed,
            stable_lowrank_cpu=stable_lowrank_cpu,
            stable_lowrank_outer=stable_lowrank_outer,
        )
        setattr(parent, child, replacement)
        installed[name] = replacement
    return installed


def trainable_registry(modules: Mapping[str, CatQTernaryLinear]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for name, module in sorted(modules.items()):
        for part, tensor in module.named_parameters():
            if tensor.requires_grad:
                result.append(
                    {
                        "name": f"{name}.{part}",
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                        "bytes": tensor.numel() * tensor.element_size(),
                    }
                )
    return result
