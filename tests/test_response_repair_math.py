"""Small checks of the response region's actual next-token contract."""

import torch

from openternary.research.response_repair import masked_ce, region_loss, response_mask


def test_response_mask_includes_first_answer_and_real_stop() -> None:
    mask = response_mask(3, 6)
    assert mask.tolist() == [False, False, True, True, True, False]
    ids = torch.tensor([[11, 12, 13, 21, 22, 106]])
    logits = torch.zeros(1, 6, 128)
    logits[0, 2, 21] = 10
    logits[0, 3, 22] = 10
    logits[0, 4, 106] = 10
    assert masked_ce(logits, ids, mask.unsqueeze(0)) < 0.01


def test_response_region_uses_full_vocab_and_keeps_gradient() -> None:
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = response_mask(2, 4).unsqueeze(0)
    student = torch.randn(1, 4, 8, requires_grad=True)
    teacher = torch.randn(1, 4, 8)
    loss, kl, ce = region_loss(student, teacher, ids, mask, response=True)
    assert torch.allclose(loss, ce + 0.5 * kl)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad[0, 1:3].abs().sum() > 0
    assert student.grad[0, [0, 3]].abs().sum() == 0
