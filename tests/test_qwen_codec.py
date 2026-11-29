"""Wire-format boundary tests independent of the native implementation."""

import itertools

import numpy as np
import pytest

from openternary.research.qwen_codec import dequantize, pack, unpack


def test_exhaustive_five_trit_words_and_both_scale_groups():
    words = np.array(list(itertools.product([-1, 0, 1], repeat=5)), dtype=np.int8)
    codes = np.zeros((243, 256), dtype=np.int8)
    codes[:, :160] = np.tile(words[:, :, None], (1, 1, 32)).reshape(-1, 160)
    codes[:, 160:240] = np.tile(words[:, :, None], (1, 1, 16)).reshape(-1, 80)
    codes[:, 240:] = np.tile(words[:, :4, None], (1, 1, 4)).reshape(-1, 16)
    scales = np.tile([0.125, 7.5], (243, 1))
    encoded = pack(codes, scales)
    actual, rounded = unpack(encoded)
    np.testing.assert_array_equal(actual, codes)
    np.testing.assert_array_equal(rounded, scales)
    np.testing.assert_array_equal(dequantize(encoded), codes * np.repeat(scales, 128, axis=-1))
    assert encoded.shape == (243, 56)


def test_multiple_blocks_zero_and_fp16_boundaries():
    codes = np.zeros((2, 512), dtype=np.int8)
    codes[1] = 1
    scales = np.array([[0, 0, 0, 0], [2**-24, 65504, 1, 2]])
    encoded = pack(codes, scales)
    np.testing.assert_array_equal(unpack(encoded)[0], codes)
    np.testing.assert_array_equal(unpack(encoded)[1], scales)
    assert encoded.nbytes == 4 * 56


@pytest.mark.parametrize("scale", [np.nan, np.inf, -1, 65505, 1e-30, 0])
def test_invalid_scales_fail_closed(scale):
    with pytest.raises(ValueError):
        pack(np.ones(256), np.array([scale, 1]))


def test_bad_codes_shapes_and_corrupt_scale():
    for codes in (np.full(256, 2), np.zeros(128), np.full(256, np.nan)):
        with pytest.raises(ValueError):
            pack(codes, np.ones(2))
    with pytest.raises(ValueError):
        pack(np.zeros(256), np.ones(1))
    data = pack(np.zeros(256), np.zeros(2))
    data[52:54] = np.array([np.nan], dtype="<f2").view(np.uint8)
    with pytest.raises(ValueError):
        unpack(data)
