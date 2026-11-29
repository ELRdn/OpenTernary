"""Local Q4-teacher projection fitting before any ternary export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as functional

from openternary.quant.logit_ste import hard_logit_codes, ste_logit_codes
from openternary.quant.rotation import fixed_signs_for_module, signed_hadamard_last_dim
from openternary.research.ternary_convergence import convergence_report, nearest_g128_ternary


@dataclass(frozen=True)
class FitConfig:
    steps: int = 120
    learning_rate: float = 2e-4
    proximity_weight: float = 0.1
    rotation: str = "identity"
    seed: int = 42


DEFAULT_FIT_CONFIG = FitConfig()


def rotate_pair(
    inputs: torch.Tensor, weight: torch.Tensor, *, method: str, name: str, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same orthogonal feature transform to inputs and weights."""
    if method == "identity":
        return inputs, weight
    if method not in {"signed_hadamard_128", "signed_hadamard_1024"}:
        raise ValueError(f"unknown rotation: {method}")
    signs = fixed_signs_for_module(name, weight.shape[-1], seed, weight.device)
    block_size = 128 if method == "signed_hadamard_128" else 1024
    return (
        signed_hadamard_last_dim(inputs, block_size, signs),
        signed_hadamard_last_dim(weight, block_size, signs),
    )


class LayerFitLinear(torch.nn.Module):
    """Research-only trainable latent projection for a frozen Q4 layer replay."""

    def __init__(self, qat_weight: torch.Tensor, *, name: str, rotation: str, seed: int = 42) -> None:
        super().__init__()
        if qat_weight.ndim != 2 or qat_weight.shape[1] % 128 or qat_weight.dtype != torch.float32:
            raise ValueError("expected FP32 G128 QAT projection")
        if rotation not in {"identity", "signed_hadamard_128", "signed_hadamard_1024"}:
            raise ValueError("unsupported layer fit rotation")
        self.name = name
        self.rotation = rotation
        self.seed = seed
        _, initial = rotate_pair(
            torch.zeros(1, qat_weight.shape[1], device=qat_weight.device),
            qat_weight,
            method=rotation,
            name=name,
            seed=seed,
        )
        self.latent = torch.nn.Parameter(initial.detach().clone())
        self.hardness = 0.0
        self.last_output: torch.Tensor | None = None
        self._cached_hard: torch.Tensor | None = None
        self._cached_hard_version = -1

    @torch.no_grad()
    def cache_hard_for_inference(self, dtype: torch.dtype = torch.bfloat16) -> None:
        """Cache a hard forward weight while the latent stays unchanged."""
        if self.training or self.hardness != 1.0 or dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError("hard inference cache requires an eval-mode hard wrapper")
        hard, _, _ = nearest_g128_ternary(self.latent.detach())
        self._cached_hard = hard.to(dtype)
        self._cached_hard_version = self.latent._version

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.rotation != "identity":
            signs = fixed_signs_for_module(self.name, self.latent.shape[-1], self.seed, values.device)
            block_size = 128 if self.rotation == "signed_hadamard_128" else 1024
            values = signed_hadamard_last_dim(values, block_size, signs)
        if (
            self._cached_hard is not None
            and not self.training
            and self.hardness == 1.0
            and not torch.is_grad_enabled()
            and self._cached_hard_version == self.latent._version
            and self._cached_hard.dtype == values.dtype
        ):
            effective = self._cached_hard
        else:
            with torch.no_grad():
                hard, _, _ = nearest_g128_ternary(self.latent.detach())
            effective = self.latent + self.hardness * (hard - self.latent).detach()
        output = functional.linear(values, effective.to(values.dtype))
        self.last_output = output
        return output


class FrozenHardLayerFitLinear(torch.nn.Module):
    """Inference-only in-memory hard projection without a resident FP32 latent."""

    hard_weight: torch.Tensor

    def __init__(self, latent: torch.Tensor, *, name: str, rotation: str, seed: int = 42) -> None:
        super().__init__()
        if not name or latent.ndim != 2 or latent.dtype != torch.float32 or latent.shape[1] % 128:
            raise ValueError("expected FP32 G128 latent and module name")
        if rotation not in {"identity", "signed_hadamard_128", "signed_hadamard_1024"}:
            raise ValueError("unsupported frozen hard rotation")
        self.name = name
        self.rotation = rotation
        self.seed = seed
        hard, _, _ = nearest_g128_ternary(latent.detach())
        self.register_buffer("hard_weight", hard.to(torch.bfloat16).contiguous())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.rotation != "identity":
            signs = fixed_signs_for_module(self.name, self.hard_weight.shape[-1], self.seed, values.device)
            block_size = 128 if self.rotation == "signed_hadamard_128" else 1024
            values = signed_hadamard_last_dim(values, block_size, signs)
        return functional.linear(values, self.hard_weight.to(values.dtype))


class FrozenTritCodeLinear(FrozenHardLayerFitLinear):
    """Inference-only hard weight reconstructed from saved code logits."""

    def __init__(
        self, latent: torch.Tensor, code_logits: torch.Tensor, *, name: str, rotation: str, seed: int = 42
    ) -> None:
        if (
            code_logits.shape != latent.shape
            or code_logits.dtype != torch.float32
            or not bool(torch.isfinite(code_logits).all())
        ):
            raise ValueError("invalid saved code logits for frozen reconstruction")
        super().__init__(latent, name=name, rotation=rotation, seed=seed)
        with torch.no_grad():
            _, _, scales = nearest_g128_ternary(latent.detach())
            codes = hard_logit_codes(code_logits)
            hard = (codes.reshape(codes.shape[0], -1, 128) * scales[..., None]).reshape_as(codes)
            self.hard_weight.copy_(hard.to(torch.bfloat16))


class FixedTritScaleLinear(torch.nn.Module):
    """Train positive G128 scales while keeping every in-memory trit fixed."""

    codes: torch.Tensor
    initial_scales: torch.Tensor

    def __init__(self, latent: torch.Tensor, *, name: str, rotation: str, seed: int = 42) -> None:
        super().__init__()
        if not name or latent.ndim != 2 or latent.dtype != torch.float32 or latent.shape[1] % 128:
            raise ValueError("expected FP32 G128 latent and module name")
        if rotation not in {"identity", "signed_hadamard_128", "signed_hadamard_1024"}:
            raise ValueError("unsupported fixed-trit rotation")
        if not bool(torch.isfinite(latent).all()):
            raise ValueError("nonfinite fixed-trit latent")
        self.name = name
        self.rotation = rotation
        self.seed = seed
        _, codes, scales = nearest_g128_ternary(latent.detach())
        self.register_buffer("codes", codes.contiguous())
        self.register_buffer("initial_scales", scales.contiguous())
        self.log_scales = torch.nn.Parameter(scales.clamp_min(1e-8).log())

    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    def scale_deviation(self) -> torch.Tensor:
        scales = self.scales()
        return (scales - self.initial_scales).square().mean() / self.initial_scales.square().mean().clamp_min(1e-8)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.rotation != "identity":
            signs = fixed_signs_for_module(self.name, self.codes.shape[-1], self.seed, values.device)
            block_size = 128 if self.rotation == "signed_hadamard_128" else 1024
            values = signed_hadamard_last_dim(values, block_size, signs)
        weight = (self.codes.reshape(self.codes.shape[0], -1, 128).float() * self.scales()[..., None]).reshape_as(
            self.codes
        )
        return functional.linear(values, weight.to(values.dtype))


class TrainableTritCodeLinear(torch.nn.Module):
    """Train hard-forward trit assignments with fixed G128 scales in memory."""

    initial_codes: torch.Tensor
    scales: torch.Tensor
    initial_logits: torch.Tensor

    def __init__(
        self, latent: torch.Tensor, *, name: str, rotation: str, seed: int = 42, initial_margin: float
    ) -> None:
        super().__init__()
        if not name or latent.ndim != 2 or latent.dtype != torch.float32 or latent.shape[1] % 128:
            raise ValueError("expected FP32 G128 latent and module name")
        if rotation not in {"identity", "signed_hadamard_128", "signed_hadamard_1024"}:
            raise ValueError("unsupported trit-code rotation")
        if not 0.5 < initial_margin < 1 or not bool(torch.isfinite(latent).all()):
            raise ValueError("invalid trit-code initialization")
        self.name = name
        self.rotation = rotation
        self.seed = seed
        _, codes, scales = nearest_g128_ternary(latent.detach())
        self.register_buffer("initial_codes", codes.contiguous())
        self.register_buffer("scales", scales.contiguous())
        initial = codes.float() * initial_margin
        self.register_buffer("initial_logits", initial)
        self.code_logits = torch.nn.Parameter(initial.clone())

    def hard_codes(self) -> torch.Tensor:
        return hard_logit_codes(self.code_logits)

    def logit_deviation(self) -> torch.Tensor:
        return (self.code_logits - self.initial_logits).square().mean()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.rotation != "identity":
            signs = fixed_signs_for_module(self.name, self.code_logits.shape[-1], self.seed, values.device)
            block_size = 128 if self.rotation == "signed_hadamard_128" else 1024
            values = signed_hadamard_last_dim(values, block_size, signs)
        codes = ste_logit_codes(self.code_logits)
        weight = (codes.reshape(codes.shape[0], -1, 128) * self.scales[..., None]).reshape_as(codes)
        return functional.linear(values, weight.to(values.dtype))


@torch.no_grad()
def pull_latent_toward_g128(latent: torch.Tensor, fraction: float) -> None:
    """Take a partial proximal step toward the nearest G128 trit manifold."""
    if latent.dtype != torch.float32 or latent.ndim != 2 or not 0 <= fraction < 1:
        raise ValueError("invalid G128 proximal step")
    if fraction == 0:
        return
    hard, _, _ = nearest_g128_ternary(latent)
    latent.lerp_(hard, fraction)


def greedy_g128_planes(weight: torch.Tensor, plane_count: int) -> tuple[torch.Tensor, ...]:
    """Approximate a rotated FP32 weight with successive G128 trit planes.

    This is an in-memory research diagnostic. It does not save or export codes.
    """
    if not 1 <= plane_count <= 4:
        raise ValueError("plane_count must be in 1..4")
    if weight.ndim != 2 or weight.dtype != torch.float32 or weight.shape[1] % 128:
        raise ValueError("expected FP32 G128 weight")
    if not torch.isfinite(weight).all():
        raise ValueError("nonfinite G128 weight")
    residual = weight.detach().clone()
    planes = []
    for _ in range(plane_count):
        plane, _, _ = nearest_g128_ternary(residual)
        planes.append(plane)
        residual = residual - plane
    return tuple(planes)


@torch.no_grad()
def refit_g128_scales(
    codes: torch.Tensor,
    initial_scales: torch.Tensor,
    inputs: torch.Tensor,
    teacher_outputs: torch.Tensor,
    *,
    ridge_strength: float,
    output_chunk: int = 64,
) -> torch.Tensor:
    """Fit positive G128 scales to teacher activations with fixed trit codes.

    The ridge penalty anchors scales to the weight-space least-squares fit.
    Only training activations may be passed here; callers own the data split.
    """
    if (
        codes.ndim != 2
        or codes.dtype != torch.int8
        or codes.shape[1] % 128
        or initial_scales.shape != (codes.shape[0], codes.shape[1] // 128)
        or inputs.ndim != 2
        or inputs.shape[1] != codes.shape[1]
        or teacher_outputs.shape != (inputs.shape[0], codes.shape[0])
        or inputs.shape[0] == 0
        or any(t.dtype != torch.float32 for t in (initial_scales, inputs, teacher_outputs))
        or any(t.device != codes.device for t in (initial_scales, inputs, teacher_outputs))
        or not torch.isfinite(torch.tensor(ridge_strength))
        or ridge_strength <= 0
        or output_chunk < 1
    ):
        raise ValueError("invalid G128 scale refit inputs")
    if (
        not bool(((codes >= -1) & (codes <= 1)).all())
        or not bool(torch.isfinite(initial_scales).all())
        or not bool(torch.isfinite(inputs).all())
        or not bool(torch.isfinite(teacher_outputs).all())
        or bool((initial_scales < 0).any())
    ):
        raise ValueError("nonfinite or invalid G128 scale refit values")
    rows, groups = codes.shape[0], codes.shape[1] // 128
    blocked_inputs = inputs.reshape(inputs.shape[0], groups, 128)
    result = torch.empty_like(initial_scales)
    identity = torch.eye(groups, dtype=torch.float32, device=codes.device)
    for start in range(0, rows, output_chunk):
        stop = min(start + output_chunk, rows)
        block_codes = codes[start:stop].reshape(stop - start, groups, 128).float()
        features = torch.einsum("ngk,ogk->nog", blocked_inputs, block_codes)
        anchor = initial_scales[start:stop]
        residual = teacher_outputs[:, start:stop] - torch.einsum("nog,og->no", features, anchor)
        gram = torch.einsum("nog,noh->ogh", features, features)
        right = torch.einsum("nog,no->og", features, residual)
        ridge = ridge_strength * gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-8)
        delta = torch.linalg.solve(gram + ridge[:, None, None] * identity, right.unsqueeze(-1)).squeeze(-1)
        result[start:stop] = (anchor + delta).clamp_min(0)
    return result


@torch.no_grad()
def improve_g128_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    inputs: torch.Tensor,
    teacher_outputs: torch.Tensor,
    *,
    sweeps: int,
) -> tuple[torch.Tensor, list[float]]:
    """Greedily change one trit per output row and G128 group in each sweep.

    Every accepted coordinate change has strictly negative exact training loss
    delta with scales fixed. This is an in-memory optimization diagnostic.
    """
    if (
        codes.ndim != 2
        or codes.dtype != torch.int8
        or codes.shape[1] % 128
        or scales.shape != (codes.shape[0], codes.shape[1] // 128)
        or inputs.ndim != 2
        or inputs.shape[1] != codes.shape[1]
        or teacher_outputs.shape != (inputs.shape[0], codes.shape[0])
        or inputs.shape[0] == 0
        or any(t.dtype != torch.float32 for t in (scales, inputs, teacher_outputs))
        or any(t.device != codes.device for t in (scales, inputs, teacher_outputs))
        or sweeps < 1
    ):
        raise ValueError("invalid G128 code search inputs")
    if (
        not bool(((codes >= -1) & (codes <= 1)).all())
        or not bool(torch.isfinite(scales).all())
        or not bool(torch.isfinite(inputs).all())
        or not bool(torch.isfinite(teacher_outputs).all())
        or bool((scales < 0).any())
    ):
        raise ValueError("nonfinite or invalid G128 code search values")
    result = codes.clone()
    rows, groups = codes.shape[0], codes.shape[1] // 128
    row_indices = torch.arange(rows, device=codes.device)
    possible = torch.tensor((-1, 0, 1), device=codes.device, dtype=torch.float32)
    weight = (result.reshape(rows, groups, 128).float() * scales[:, :, None]).reshape(rows, codes.shape[1])
    residual = torch.nn.functional.linear(inputs, weight) - teacher_outputs
    losses = [float(residual.square().mean())]
    for _ in range(sweeps):
        changes = 0
        for group in range(groups):
            offset = group * 128
            block = inputs[:, offset : offset + 128]
            current = result[:, offset : offset + 128].float()
            scale = scales[:, group]
            correlation = residual.T @ block
            norm = block.square().sum(dim=0)
            delta = possible[None, None, :] - current[:, :, None]
            effect = scale[:, None, None] * delta
            cost = 2 * effect * correlation[:, :, None] + effect.square() * norm[None, :, None]
            best_cost_per_coordinate, best_target_per_coordinate = cost.min(dim=-1)
            best_cost, best_coordinate = best_cost_per_coordinate.min(dim=-1)
            chosen_target = best_target_per_coordinate.gather(1, best_coordinate[:, None]).squeeze(1)
            active = best_cost < -1e-8
            old_code = result[row_indices, offset + best_coordinate].float()
            new_code = torch.where(active, possible[chosen_target], old_code)
            result[row_indices, offset + best_coordinate] = new_code.to(torch.int8)
            residual += block[:, best_coordinate] * (scale * (new_code - old_code))[None, :]
            changes += int(active.sum())
        losses.append(float(residual.square().mean()))
        if changes == 0:
            break
    return result, losses


def fit_projection(
    qat_weight: torch.Tensor,
    teacher_inputs: torch.Tensor,
    teacher_outputs: torch.Tensor,
    *,
    name: str,
    config: FitConfig = DEFAULT_FIT_CONFIG,
    initial_latent: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Fit a latent FP32 weight with a gradually hardened G128 forward pass.

    This returns a *latent* weight, never a deployable ternary tensor. A
    three-snapshot convergence gate is evaluated separately from output loss.
    """
    if (
        not name
        or config.steps < 3
        or config.learning_rate <= 0
        or config.proximity_weight < 0
        or qat_weight.ndim != 2
        or qat_weight.dtype != torch.float32
        or qat_weight.shape[1] % 128
        or teacher_inputs.ndim != 2
        or teacher_outputs.ndim != 2
        or teacher_inputs.shape[1] != qat_weight.shape[1]
        or teacher_outputs.shape != (teacher_inputs.shape[0], qat_weight.shape[0])
        or teacher_inputs.shape[0] < 1
    ):
        raise ValueError("invalid projection fit shape or configuration")
    if not all(torch.isfinite(item).all() for item in (qat_weight, teacher_inputs, teacher_outputs)):
        raise ValueError("nonfinite fit input")
    inputs, initial = rotate_pair(teacher_inputs, qat_weight, method=config.rotation, name=name, seed=config.seed)
    if initial_latent is not None:
        if initial_latent.shape != initial.shape or not torch.isfinite(initial_latent).all():
            raise ValueError("invalid starting latent")
        initial = initial_latent
    latent = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.AdamW([latent], lr=config.learning_rate, weight_decay=0)
    snapshots: list[torch.Tensor] = []
    losses: list[float] = []
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            hard, _, _ = nearest_g128_ternary(latent.detach())
        hardness = min(1.0, (step + 1) / max(1, config.steps // 2))
        effective = latent + hardness * (hard - latent).detach()
        prediction = functional.linear(inputs, effective)
        scale = teacher_outputs.square().mean().clamp_min(1e-8)
        output_loss = (prediction - teacher_outputs).square().mean() / scale
        proximity = (latent - hard).square().mean() / latent.detach().square().mean().clamp_min(1e-8)
        loss = output_loss + config.proximity_weight * proximity
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite fit loss at step {step}")
        loss.backward()
        optimizer.step()
        losses.append(float(output_loss.detach()))
        if step in {config.steps - 3, config.steps - 2, config.steps - 1}:
            snapshots.append(latent.detach().cpu().clone())
    with torch.no_grad():
        hard, _, _ = nearest_g128_ternary(latent)
        hard_output_loss = float(((functional.linear(inputs, hard) - teacher_outputs).square().mean() / scale).item())
    report: dict[str, object] = {
        "module": name,
        "rotation": config.rotation,
        "steps": config.steps,
        "initial_to_final_output_loss": [losses[0], losses[-1]],
        "hard_output_loss": hard_output_loss,
        "convergence": convergence_report(cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple(snapshots))),
        "status": "LATENT_ONLY_NO_TERNARY_EXPORT",
    }
    return latent.detach(), report
