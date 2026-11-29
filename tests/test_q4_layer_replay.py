"""The Q4 layer replay cache passes captured arguments without dropping KV."""

from __future__ import annotations

import pytest
import torch

from openternary.research.q4_layer_replay import replay_cached_layer


class ProbeLayer(torch.nn.Module):
    def forward(self, hidden_states, **kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["per_layer_input"].shape == hidden_states.shape
        assert kwargs["position_embeddings"][0].shape == hidden_states.shape
        assert kwargs["shared_kv_states"]["sliding_attention"][0].shape == hidden_states.shape
        return hidden_states + kwargs["per_layer_input"]


def test_replay_passes_layer_inputs_and_shared_kv() -> None:
    shard = {
        "layer_input": torch.ones(1, 2, 3),
        "layer_output": torch.full((1, 2, 3), 3.0),
        "per_layer_input": torch.full((1, 2, 3), 2.0),
        "position_cos": torch.ones(1, 2, 3),
        "position_sin": torch.zeros(1, 2, 3),
        "shared_sliding_attention_key": torch.ones(1, 2, 3),
        "shared_sliding_attention_value": torch.ones(1, 2, 3),
    }
    result = replay_cached_layer(ProbeLayer(), shard, torch.device("cpu"))
    assert torch.equal(result, shard["layer_output"])
    del shard["shared_sliding_attention_value"]
    with pytest.raises(ValueError, match="incomplete shared KV"):
        replay_cached_layer(ProbeLayer(), shard, torch.device("cpu"))
