"""Full-vocabulary Q4 logit comparisons include the complete probability tail."""

from __future__ import annotations

import pytest
import torch

from scripts.probe_gemma4_qat_q4_logits import full_vocab_kl


def test_full_vocab_kl_is_zero_for_identical_logits_and_positive_for_tail_change() -> None:
    logits = torch.tensor([[3.0, 1.0, -2.0], [0.0, 0.0, 0.0]])
    assert abs(full_vocab_kl(logits, logits)) < 1e-7
    changed = logits.clone()
    changed[0, 2] = 3.0
    assert full_vocab_kl(logits, changed) > 0.05
    with pytest.raises(ValueError, match="invalid"):
        full_vocab_kl(logits, changed[:, :2])
