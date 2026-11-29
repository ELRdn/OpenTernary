"""Math contract for the Q4-derived one-tensor G128 sensitivity screen."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _screen_module():
    path = Path(__file__).parents[1] / "scripts" / "screen_gemma4_q4_ternary_sites.py"
    spec = importlib.util.spec_from_file_location("q4_site_screen", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zero_group_and_signed_codes() -> None:
    values = np.zeros((2, 128), dtype=np.float32)
    values[1, :64] = -1
    values[1, 64:] = 1
    reconstructed, codes, scales = _screen_module().ternarize_g128(values)
    assert np.array_equal(scales, np.array([[0.0], [1.0]], dtype=np.float32))
    assert np.array_equal(codes[0, 0], np.zeros(128, dtype=np.int8))
    assert np.array_equal(reconstructed, values)


def test_rowwise_groups_and_nonfinite_rejected() -> None:
    values = np.zeros((1, 256), dtype=np.float32)
    values[0, :128] = 2
    values[0, 128:] = -3
    reconstructed, codes, scales = _screen_module().ternarize_g128(values)
    assert scales.tolist() == [[2.0, 3.0]]
    assert set(np.unique(codes).tolist()) == {-1, 1}
    assert np.array_equal(reconstructed, values)
    values[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _screen_module().ternarize_g128(values)
