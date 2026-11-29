from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as functional

from openternary.benchmark.quality import evaluate_perplexity
from openternary.research.global_ternary.contracts import quality_gate
from openternary.research.global_ternary.math import (
    coarse_kl,
    coarse_teacher_distribution,
    independent_next_token_nll,
    rotate_last_dim,
    rotate_last_dim_stable,
    symmetric_hard_ste,
)


@pytest.mark.parametrize("dimension", [128, 1536, 2048, 4096, 6144, 12288])
def test_rotation_preserves_linear_function(dimension: int) -> None:
    generator = torch.Generator().manual_seed(dimension)
    x = torch.randn(2, 3, dimension, generator=generator, dtype=torch.float64)
    w = torch.randn(4, dimension, generator=generator, dtype=torch.float64)
    rotation = torch.eye(128, dtype=torch.float64)
    actual = functional.linear(rotate_last_dim(x, rotation), rotate_last_dim(w, rotation))
    expected = functional.linear(x, w)
    assert torch.allclose(actual, expected, atol=2e-4, rtol=2e-5)


def test_rotation_handles_noncontiguous_batch() -> None:
    x = torch.randn(2, 3, 128).transpose(0, 1)
    assert not x.is_contiguous()
    assert torch.allclose(rotate_last_dim(x, torch.eye(128)), rotate_last_dim(x.contiguous(), torch.eye(128)))


def test_stable_rotation_preserves_values_and_gradients() -> None:
    generator = torch.Generator().manual_seed(42)
    values = torch.randn(2, 3, 256, generator=generator, requires_grad=True)
    matrix = torch.linalg.qr(torch.randn(128, 128, generator=generator)).Q
    actual = rotate_last_dim_stable(values, matrix)
    expected = rotate_last_dim(values.detach().double(), matrix.double()).float()
    assert torch.allclose(actual, expected, atol=2e-6, rtol=2e-6)
    actual.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_hard_ternary_forward_and_clipped_surrogate() -> None:
    z = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    codes = symmetric_hard_ste(z)
    assert codes.tolist() == [-1, 0, 0, 0, 1]
    codes.sum().backward()
    assert z.grad is not None
    assert z.grad.tolist() == [0, 1, 1, 1, 0]


def test_coarse_kl_preserves_tail_and_matches_full_kl_when_tail_singleton() -> None:
    teacher = torch.tensor([[[2.0, 1.0, 0.5, -0.25]]])
    student = torch.tensor([[[1.5, 0.8, 0.2, -0.1]]], requires_grad=True)
    indices, top, tail = coarse_teacher_distribution(teacher, 3, 2)
    assert tail.item() > 0
    actual = coarse_kl(student, indices, top, tail, temperature=2)
    p = functional.softmax(teacher / 2, dim=-1)
    q = functional.log_softmax(student / 2, dim=-1)
    reference = (p * (p.log() - q)).sum() * 4
    assert torch.allclose(actual, reference, atol=1e-6)
    actual.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_nll_reference_scores_next_token_once() -> None:
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]]])
    ids = torch.tensor([[0, 0, 1]])
    mask = torch.ones_like(ids)
    expected = (
        functional.cross_entropy(logits[:, 0], ids[:, 1]) + functional.cross_entropy(logits[:, 1], ids[:, 2])
    ) / 2
    assert torch.allclose(independent_next_token_nll(logits, ids, mask), expected)


def test_windowed_runner_matches_independent_nll_for_context_free_logits() -> None:
    class ContextFreeModel(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            logits = functional.one_hot((input_ids + 1) % 5, num_classes=5).float() * 3
            return SimpleNamespace(logits=logits)

    ids = torch.arange(19) % 5
    model = ContextFreeModel()
    reference = independent_next_token_nll(model(ids.unsqueeze(0)).logits, ids.unsqueeze(0), torch.ones(1, 19))
    result = evaluate_perplexity(model, [ids], max_length=8, stride=4)
    assert result["scored_tokens"] == 18
    assert math.isclose(result["mean_nll"], reference.item(), rel_tol=1e-6)


def test_instruction_gate_does_not_round_two_case_regression() -> None:
    base = {"general_ppl": 10.0, "japanese_ppl": 10.0, "instruction_score": 50.0, "collapse_count": 0}
    candidate = {"general_ppl": 9.0, "japanese_ppl": 9.0, "instruction_score": 50 - 2 * 100 / 64, "collapse_count": 0}
    result = quality_gate(base, candidate)
    assert math.isclose(result["instruction_delta_points"], -3.125)
    assert result["passed"] is False
