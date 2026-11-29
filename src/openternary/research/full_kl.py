"""Chunked full-vocabulary distillation loss for bounded research probes."""

from __future__ import annotations

import torch


def causal_nll(student_logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Mean next-token NLL for an already tokenized sequence."""
    if (
        student_logits.ndim != 3
        or input_ids.ndim != 2
        or student_logits.shape[:2] != input_ids.shape
        or input_ids.shape[1] < 2
        or not torch.is_floating_point(student_logits)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not bool(((input_ids >= 0) & (input_ids < student_logits.shape[-1])).all())
    ):
        raise ValueError("invalid causal NLL inputs")
    shifted = student_logits[:, :-1].float()
    labels = input_ids[:, 1:].unsqueeze(-1)
    logz = torch.logsumexp(shifted, dim=-1)
    correct = shifted.gather(-1, labels).squeeze(-1)
    return (logz - correct).mean()


def full_kl_chunked(
    student_logits: torch.Tensor,
    teacher_logits_cpu: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float = 2.0,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Compute T^2 KL(teacher || student) without a full probability tensor."""
    if (
        student_logits.shape != teacher_logits_cpu.shape
        or mask.shape != student_logits.shape[:-1]
        or temperature <= 0
        or chunk_size <= 0
        or not mask.any()
    ):
        raise ValueError("invalid full KL inputs")
    teacher_logz = torch.logsumexp(teacher_logits_cpu / temperature, dim=-1).to(student_logits.device)
    student_logz = torch.logsumexp(student_logits / temperature, dim=-1)
    per_token = torch.zeros_like(student_logz)
    for start in range(0, student_logits.shape[-1], chunk_size):
        stop = min(start + chunk_size, student_logits.shape[-1])
        logp = teacher_logits_cpu[..., start:stop].to(student_logits.device) / temperature - teacher_logz.unsqueeze(-1)
        logq = student_logits[..., start:stop] / temperature - student_logz.unsqueeze(-1)
        per_token = per_token + (logp.exp() * (logp - logq)).sum(dim=-1)
    return ((per_token * temperature**2) * mask).sum() / mask.sum()
