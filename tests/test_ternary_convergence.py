"""Check the numerical meaning of the preregistered convergence gate."""

from __future__ import annotations

import pytest
import torch

from openternary.research.ternary_convergence import convergence_report, nearest_g128_ternary


def test_exact_best_group_and_stable_convergence() -> None:
    weight = torch.zeros((1, 128), dtype=torch.float32)
    weight[0, :4] = torch.tensor([-2.0, 2.0, -2.0, 2.0])
    reconstructed, codes, scales = nearest_g128_ternary(weight)
    assert torch.equal(reconstructed, weight)
    assert codes[0, :4].tolist() == [-1, 1, -1, 1]
    assert scales.item() == 2.0
    report = convergence_report((weight, weight.clone(), weight.clone()))
    assert report["converged"] is True
    assert report["relative_rms"] == 0


def test_best_scale_is_not_abs_mean_of_entire_group() -> None:
    weight = torch.zeros((1, 128), dtype=torch.float32)
    weight[0, :2] = torch.tensor([3.0, -3.0])
    _, codes, scales = nearest_g128_ternary(weight)
    assert scales.item() == 3.0
    assert torch.count_nonzero(codes).item() == 2


def test_flip_and_distance_fail_closed() -> None:
    weight = torch.ones((1, 128), dtype=torch.float32)
    changed = weight.clone()
    changed[0, 0] = -1
    assert convergence_report((weight, changed, changed))["converged"] is False
    assert convergence_report((changed, changed, weight))["converged"] is False
    assert convergence_report((torch.zeros_like(weight),) * 3)["converged"] is False
    irregular = torch.linspace(-1, 1, 128, dtype=torch.float32).reshape(1, 128)
    assert convergence_report((irregular,) * 3)["converged"] is False
    with pytest.raises(ValueError, match="nonfinite"):
        nearest_g128_ternary(torch.full_like(weight, float("nan")))
