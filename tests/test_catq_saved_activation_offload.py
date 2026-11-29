"""Legacy K/V metadata support must not mask dependency or numerical changes."""

import copy

import pytest

from openternary.research.catq_saved_activation_offload import shared_kv_equal


def records():
    old = {
        "window_layers": [12, 13, 14, 15],
        "shared_kv_producers": {"sliding_attention": 13, "full_attention": 14},
        "shared_kv_observations": [
            {"same_student_objects": True, "grad_enabled": True, "key_requires_grad": True, "value_requires_grad": True}
        ],
    }
    new = copy.deepcopy(old)
    new["shared_kv_observations"][0].update(consumer_layer=15, producer_layer=13, producer_inside_window=True)
    return old, new


def test_legacy_schema_adds_only_verified_layer_metadata():
    old, new = records()
    assert shared_kv_equal(old, new)
    assert shared_kv_equal(new, new)
    assert "consumer_layer" not in old["shared_kv_observations"][0]


@pytest.mark.parametrize(
    "field,value", [("same_student_objects", False), ("key_requires_grad", False), ("producer_layer", 14)]
)
def test_dependency_differences_are_not_ignored(field, value):
    old, new = records()
    new["shared_kv_observations"][0][field] = value
    assert not shared_kv_equal(old, new)


def test_unknown_legacy_scope_fails_closed():
    old, new = records()
    old["window_layers"] = [16, 17, 18, 19]
    with pytest.raises(ValueError, match="unknown legacy"):
        shared_kv_equal(old, new)
