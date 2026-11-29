"""Full-vocabulary KL must retain the tail and its student gradient."""

import pytest
import torch
import torch.nn.functional as functional

from openternary.research.full_kl import full_kl_chunked


def test_chunked_full_kl_matches_direct_value_and_gradient() -> None:
    generator = torch.Generator().manual_seed(42)
    teacher = torch.randn(1, 4, 19, generator=generator)
    student = torch.randn(1, 4, 19, generator=generator, requires_grad=True)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    actual = full_kl_chunked(student, teacher, mask, chunk_size=5)
    direct_per_token = functional.kl_div(
        functional.log_softmax(student / 2, dim=-1),
        functional.softmax(teacher / 2, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    expected = (direct_per_token * mask).sum() / mask.sum() * 4
    expected_grad = torch.autograd.grad(expected, student, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(actual, student)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-6)


def test_chunked_full_kl_rejects_invalid_mask() -> None:
    logits = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="invalid full KL inputs"):
        full_kl_chunked(logits, logits, torch.zeros(1, 2))
