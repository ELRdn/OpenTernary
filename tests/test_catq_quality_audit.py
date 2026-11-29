"""Analytic check for the independent NLL observer across overlapping windows."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from openternary.research.catq_quality_audit import audit_perplexity_reference


class CyclicPredictor(torch.nn.Module):
    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        logits = torch.zeros(*input_ids.shape, 7)
        logits.scatter_(-1, ((input_ids + 1) % 7).unsqueeze(-1), 3.0)
        return SimpleNamespace(logits=logits)


def test_reference_matches_analytic_causal_nll_and_overlapping_token_coverage() -> None:
    model = CyclicPredictor()
    report = audit_perplexity_reference(model, torch.arange(17) % 7, max_length=5, stride=3, device="cpu")
    assert report["passed"]
    assert report["reference_mean_nll_fp64"] == pytest.approx(math.log(math.exp(3) + 6) - 3, abs=1e-12)
    assert report["production"]["scored_tokens"] == 16
    assert [window["newly_scored"] for window in report["windows"]] == [4, 3, 3, 3, 3]
    assert model.training
