"""Small, testable pieces of symmetric G128 global ternary training."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from openternary.quant.rotation import apply_block_rotation, hadamard_last_dim


def rotate_last_dim(values: torch.Tensor, cayley: torch.Tensor) -> torch.Tensor:
    """The frozen 128-wide normalized Hadamard followed by a Cayley block."""
    work = values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
    return apply_block_rotation(hadamard_last_dim(work, 128), cayley.to(dtype=work.dtype, device=work.device))


def rotate_last_dim_stable(values: torch.Tensor, cayley: torch.Tensor) -> torch.Tensor:
    """Use FP64 for the small Cayley product when ROCm FP32 GEMM varies with autograd."""
    work = values.float()
    hadamard = hadamard_last_dim(work, 128)
    return apply_block_rotation(hadamard.double(), cayley.to(device=work.device, dtype=torch.float64)).float()


def symmetric_hard_ste(z: torch.Tensor) -> torch.Tensor:
    """Ties-to-even hard forward, clipped straight-through surrogate backward."""
    if not z.is_floating_point():
        raise TypeError("normalized ternary values must be floating point")
    clipped = z.clamp(-1, 1)
    hard = torch.round(z).clamp(-1, 1)
    return hard + (clipped - clipped.detach())


def coarse_teacher_distribution(
    logits: torch.Tensor, top_k: int = 64, temperature: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teacher top-k and tail probabilities under the full-vocabulary softmax."""
    if logits.ndim < 2 or not 1 <= top_k < logits.shape[-1] or temperature <= 0:
        raise ValueError("invalid teacher logits/top-k/temperature")
    log_probs = functional.log_softmax(logits.float() / temperature, dim=-1)
    top_log_probs, indices = log_probs.topk(top_k, dim=-1)
    top_probs = top_log_probs.exp()
    tail = (1 - top_probs.sum(dim=-1)).clamp_min(0)
    return indices, top_probs, tail


def coarse_kl(
    student_logits: torch.Tensor,
    indices: torch.Tensor,
    teacher_top: torch.Tensor,
    teacher_tail: torch.Tensor,
    *,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL over teacher top-k symbols plus one aggregated tail symbol."""
    if temperature <= 0 or indices.shape != teacher_top.shape or teacher_tail.shape != indices.shape[:-1]:
        raise ValueError("coarse KL input mismatch")
    log_q = functional.log_softmax(student_logits.float() / temperature, dim=-1)
    q_top = log_q.gather(-1, indices).exp()
    q_tail = (1 - q_top.sum(dim=-1)).clamp_min(0)
    p_top = teacher_top.float()
    p_tail = teacher_tail.float()
    top_term = torch.where(
        p_top > 0,
        p_top * (p_top.clamp_min(1e-30).log() - q_top.clamp_min(1e-30).log()),
        torch.zeros_like(p_top),
    ).sum(dim=-1)
    tail_term = torch.where(
        p_tail > 0,
        p_tail * (p_tail.clamp_min(1e-30).log() - q_tail.clamp_min(1e-30).log()),
        torch.zeros_like(p_tail),
    )
    per_token = (top_term + tail_term) * temperature**2
    if mask is None:
        return per_token.mean()
    if mask.shape != per_token.shape or not mask.any():
        raise ValueError("coarse KL requires a matching nonempty mask")
    return (per_token * mask).sum() / mask.sum()


def independent_next_token_nll(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reference NLL for a single non-windowed teacher-forced sequence."""
    if logits.shape[:-1] != ids.shape or ids.shape != mask.shape or ids.shape[-1] < 2:
        raise ValueError("next-token tensors must have matching batch and sequence axes")
    shifted = functional.log_softmax(logits[..., :-1, :].float(), dim=-1)
    token_nll = -shifted.gather(-1, ids[..., 1:].unsqueeze(-1)).squeeze(-1)
    valid = mask[..., 1:].float()
    if not valid.any():
        raise ValueError("no scored next tokens")
    return (token_nll * valid).sum() / valid.sum()
