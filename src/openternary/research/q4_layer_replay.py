"""Replay a frozen Gemma text layer from a verified Q4 teacher cache."""

from __future__ import annotations

from typing import cast

import torch


def replay_cached_layer(layer: torch.nn.Module, shard: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Return a layer output using its captured positional and shared-KV inputs."""
    required = {"layer_input", "layer_output", "position_cos", "position_sin"}
    if not required <= shard.keys():
        raise ValueError("incomplete layer replay shard")
    shared: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for kind in ("full_attention", "sliding_attention"):
        key, value = f"shared_{kind}_key", f"shared_{kind}_value"
        if (key in shard) != (value in shard):
            raise ValueError("incomplete shared KV pair")
        if key in shard:
            shared[kind] = (shard[key].to(device), shard[value].to(device))
    kwargs = {
        "per_layer_input": shard["per_layer_input"].to(device) if "per_layer_input" in shard else None,
        "position_embeddings": (shard["position_cos"].to(device), shard["position_sin"].to(device)),
        "attention_mask": shard["attention_mask"].to(device) if "attention_mask" in shard else None,
        "position_ids": shard["position_ids"].to(device) if "position_ids" in shard else None,
        "shared_kv_states": shared,
        "past_key_values": None,
    }
    return cast(torch.Tensor, layer(shard["layer_input"].to(device).clone(), **kwargs))
