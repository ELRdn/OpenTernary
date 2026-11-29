"""Loss masks and token accounting for Gemma 4 response repair."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from openternary.research.full_kl import full_kl_chunked


def response_mask(prompt_length: int, sequence_length: int) -> torch.Tensor:
    """Mark logits predicting generated response tokens, including actual EOS."""
    if not 1 < prompt_length < sequence_length <= 512:
        raise ValueError("invalid prompt/completion boundary")
    mask = torch.zeros(sequence_length, dtype=torch.bool)
    mask[prompt_length - 1 : sequence_length - 1] = True
    if int(mask.sum()) != sequence_length - prompt_length:
        raise AssertionError("response loss mask off by one")
    return mask


def masked_ce(student: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if student.ndim != 3 or ids.shape != mask.shape or student.shape[:2] != ids.shape:
        raise ValueError("CE shape mismatch")
    if not bool(mask[:, :-1].any()) or bool(mask[:, -1].any()):
        raise ValueError("empty or terminal loss mask")
    per_position = functional.cross_entropy(
        student[:, :-1].reshape(-1, student.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
    ).reshape_as(mask[:, :-1])
    return (per_position * mask[:, :-1]).sum() / mask[:, :-1].sum()


def region_loss(
    student: torch.Tensor,
    teacher_cpu: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    response: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-example (batch 1) full-vocabulary T2 KL and exact shifted CE."""
    if student.shape[0] != 1:
        raise ValueError("one example per region is required for equal example weighting")
    kl = full_kl_chunked(student, teacher_cpu, mask.float(), temperature=2.0)
    ce = masked_ce(student, ids, mask)
    loss = ce + 0.5 * kl if response else kl + 0.1 * ce
    return loss, kl, ce
