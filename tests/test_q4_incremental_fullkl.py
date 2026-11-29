"""The incremental Q4 experiment must keep its teacher splits disjoint."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as functional

from openternary.research.full_kl import causal_nll
from scripts.train_gemma4_q4_incremental_fullkl import checked_partition


def fixture_partition() -> tuple[dict, dict]:
    preflight = {
        "status": "PREFLIGHT_ONLY_NO_GPU_CACHE",
        "data_sha256": "fixed-data",
        "train": [{"id": "train-a"}, {"id": "train-b"}],
        "selection": [{"id": "selection-a"}],
        "audit": [{"id": "audit-a"}],
    }
    manifest = {
        "status": "COMPLETE",
        "split": "train",
        "full_vocab_logits_cached": True,
        "data_sha256": "fixed-data",
        "rows": [
            {"id": "train-a"}, {"id": "train-b"}, {"id": "selection-a"}, {"id": "audit-a"}
        ],
    }
    return manifest, preflight


def test_partition_preserves_frozen_order_and_roles() -> None:
    manifest, preflight = fixture_partition()
    train, selection, audit = checked_partition(manifest, preflight, 2, 1)
    assert [row["id"] for row in train] == ["train-a", "train-b"]
    assert [row["id"] for row in selection] == ["selection-a"]
    assert [row["id"] for row in audit] == ["audit-a"]


@pytest.mark.parametrize("mutation", ["duplicate", "reorder", "data", "no_logits"])
def test_partition_fails_closed_on_data_or_split_drift(mutation: str) -> None:
    manifest, preflight = fixture_partition()
    manifest = copy.deepcopy(manifest)
    if mutation == "duplicate":
        manifest["rows"][3]["id"] = "train-a"
    elif mutation == "reorder":
        manifest["rows"][1], manifest["rows"][2] = manifest["rows"][2], manifest["rows"][1]
    elif mutation == "data":
        manifest["data_sha256"] = "different-data"
    else:
        manifest["full_vocab_logits_cached"] = False
    with pytest.raises(ValueError, match="partition mismatch"):
        checked_partition(manifest, preflight, 2, 1)


def test_causal_nll_preserves_bos_shift_and_gradient() -> None:
    logits = torch.tensor([[[4.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 4.0, 0.0]]], requires_grad=True)
    ids = torch.tensor([[0, 2, 1]])
    actual = causal_nll(logits, ids)
    expected = functional.cross_entropy(logits[:, :-1].reshape(-1, 3), ids[:, 1:].reshape(-1))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[:, 2]) == 0


@pytest.mark.parametrize("ids", [torch.tensor([[0]]), torch.tensor([[0, 3]]), torch.tensor([[0, -1]])])
def test_causal_nll_rejects_invalid_ids(ids: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="invalid causal NLL"):
        causal_nll(torch.zeros(1, ids.shape[1], 3), ids)
