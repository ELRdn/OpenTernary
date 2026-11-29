import pytest

from openternary.research.qwen_budget import choose_upgrades


def test_precision_budget_cannot_remove_ternary_or_exceed_bytes():
    rows = [
        {"name": "a", "bytes": 8, "gain": 8},
        {"name": "b", "bytes": 5, "gain": 3},
        {"name": "c", "bytes": 2, "gain": 1},
        {"name": "d", "bytes": 1, "gain": 0},
    ]
    selected = choose_upgrades(rows, 10)
    assert selected == ["a", "c"]
    assert sum(r["bytes"] for r in rows if r["name"] in selected) <= 10
    assert choose_upgrades(rows, 0) == []
    with pytest.raises(ValueError):
        choose_upgrades(rows, -1)
