"""Layer rescue ranking requires exactly the canonical projection layout."""

from __future__ import annotations

import pytest

from scripts.screen_gemma4_q4_all205_layer_rescue import layer_groups


def test_layer_groups_rejects_missing_and_noncanonical_targets() -> None:
    names = [
        f"model.language_model.layers.{layer}.{role}.{projection}"
        for layer in range(35)
        for role, projection in (
            ("mlp", "down_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "o_proj"),
            ("self_attn", "q_proj"),
        )
    ][:205]
    # A synthetic 205-site inventory with every layer represented.
    groups = layer_groups(names)
    assert len(groups) == 35
    assert sum(map(len, groups.values())) == 205
    with pytest.raises(ValueError, match="incomplete"):
        layer_groups(names[:-1])
    invalid = names.copy()
    invalid[0] = "model.language_model.layers.0.vision.q_proj"
    with pytest.raises(ValueError, match="noncanonical"):
        layer_groups(invalid)
