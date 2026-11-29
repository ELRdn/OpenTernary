"""The Q4 bridge must reject any incomplete or ambiguous text mapping."""

from __future__ import annotations

import pytest

from openternary.research.q4_gguf_teacher import gguf_to_hf_text_name


@pytest.mark.parametrize(
    ("gguf_name", "hf_name"),
    [
        ("token_embd.weight", "model.language_model.embed_tokens.weight"),
        ("per_layer_token_embd.weight", "model.language_model.embed_tokens_per_layer.weight"),
        ("per_layer_model_proj.weight", "model.language_model.per_layer_model_projection.weight"),
        ("blk.4.attn_v.weight", "model.language_model.layers.4.self_attn.v_proj.weight"),
        ("blk.34.ffn_down.weight", "model.language_model.layers.34.mlp.down_proj.weight"),
        ("blk.0.post_norm.weight", "model.language_model.layers.0.post_per_layer_input_norm.weight"),
        ("blk.0.layer_output_scale.weight", "model.language_model.layers.0.layer_scalar"),
    ],
)
def test_known_text_names(gguf_name: str, hf_name: str) -> None:
    assert gguf_to_hf_text_name(gguf_name) == hf_name


def test_derived_rope_is_the_only_ignored_name() -> None:
    assert gguf_to_hf_text_name("rope_freqs.weight") is None
    with pytest.raises(ValueError, match="unknown"):
        gguf_to_hf_text_name("vision_tower.weight")
    with pytest.raises(ValueError, match="unknown"):
        gguf_to_hf_text_name("blk.35.attn_q.weight")
    with pytest.raises(ValueError, match="unknown"):
        gguf_to_hf_text_name("blk.4.unexpected.weight")
