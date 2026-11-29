"""Independent FP64 NLL reference for fixed BF16 sliding-window probes."""

from __future__ import annotations

import math
from typing import Any

import torch

from openternary.benchmark.quality import evaluate_perplexity


def audit_perplexity_reference(
    model: Any,
    sequence: torch.Tensor,
    *,
    max_length: int = 128,
    stride: int = 64,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Cross-check production CE using per-position logsumexp minus target logits.

    The observer consumes the actual model outputs, so this checks scoring and
    coverage independently without adding a second, potentially different forward.
    It is a numerical scoring audit, not an independent model implementation.
    """
    observed: dict[int, float] = {}
    windows: list[dict[str, int]] = []

    def observe(_module: Any, _args: Any, kwargs: Any, output: Any) -> None:
        ids = kwargs["input_ids"][0].detach().cpu()
        start = len(windows) * stride
        if not torch.equal(ids, sequence[start : start + ids.numel()].cpu()):
            raise ValueError("unexpected window input or document boundary")
        local_positions = [offset for offset in range(1, ids.numel()) if start + offset not in observed]
        rows = output.logits[0, [offset - 1 for offset in local_positions]].detach().cpu().double()
        labels = ids[local_positions].long()
        nll = torch.logsumexp(rows, dim=-1) - rows.gather(1, labels[:, None]).squeeze(1)
        if not torch.isfinite(nll).all():
            raise ValueError("nonfinite reference NLL")
        observed.update((start + offset, float(value)) for offset, value in zip(local_positions, nll, strict=True))
        windows.append({"start": start, "length": ids.numel(), "newly_scored": len(local_positions)})

    handle = model.register_forward_hook(observe, with_kwargs=True)
    try:
        production = evaluate_perplexity(model, [sequence], max_length=max_length, stride=stride, device=device)
    finally:
        handle.remove()
    expected_positions = set(range(1, sequence.numel()))
    coverage_exact = set(observed) == expected_positions and production["scored_tokens"] == len(expected_positions)
    reference_sum = math.fsum(observed.values())
    reference_mean = reference_sum / len(expected_positions)
    delta = abs(production["mean_nll"] - reference_mean)
    # FP32 CE sums and FP64 reference reduction need not be bitwise identical.
    passed = coverage_exact and delta <= 1e-5
    return {
        "passed": passed,
        "production": production,
        "reference_nll_sum_fp64": reference_sum,
        "reference_mean_nll_fp64": reference_mean,
        "reference_perplexity": math.exp(reference_mean),
        "absolute_mean_nll_delta": delta,
        "absolute_mean_nll_tolerance": 1e-5,
        "each_noninitial_token_scored_once": coverage_exact,
        "sequence_tokens": sequence.numel(),
        "first_token_id": int(sequence[0]),
        "windows": windows,
        "logit_source": "model output.logits after model final softcap; no additional softcap",
    }
