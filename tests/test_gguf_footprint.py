"""Packed-size estimates must count scales and reject incompatible shapes."""

from __future__ import annotations

from openternary.research.gguf_footprint import g128_two_bit_bytes, is_canonical_projection


def test_g128_two_bit_payload() -> None:
    assert g128_two_bit_bytes((1, 128)) == 34
    assert g128_two_bit_bytes((2, 256)) == 136
    assert g128_two_bit_bytes((2, 127)) is None
    assert g128_two_bit_bytes((128,)) is None


def test_canonical_roles_are_distinct_from_large_remaining_weights() -> None:
    assert is_canonical_projection("model.language_model.layers.4.self_attn.v_proj.weight")
    assert is_canonical_projection("model.language_model.layers.34.mlp.down_proj.weight")
    assert not is_canonical_projection("model.language_model.layers.34.self_attn.k_proj.weight")
    assert not is_canonical_projection("model.language_model.embed_tokens_per_layer.weight")
    assert not is_canonical_projection("model.language_model.layers.4.per_layer_projection.weight")
