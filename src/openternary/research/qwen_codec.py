"""Private OT_TQ1_G128 wire format: TQ1_0 trit layout, two FP16 G128 scales."""

from __future__ import annotations

from typing import cast

import numpy as np

TYPE_ID = 43
BLOCK_WEIGHTS = 256
BLOCK_BYTES = 56


def pack(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack hard codes directly; never infer codes from reconstructed floats."""
    codes = np.asarray(codes)
    if codes.ndim < 1 or codes.shape[-1] % 256 or not np.isin(codes, [-1, 0, 1]).all():
        raise ValueError("codes require ternary values and a final dimension divisible by 256")
    shape = (*codes.shape[:-1], codes.shape[-1] // 256, 56)
    groups = codes.reshape(-1, 2, 128)
    scales = np.asarray(scales)
    if scales.size != groups.shape[0] * 2:
        raise ValueError("require one scale per 128 codes")
    if not np.isfinite(scales).all() or (scales < 0).any() or (scales > 65504).any():
        raise ValueError("scales must be finite nonnegative FP16 values")
    rounded = scales.astype("<f2").reshape(-1, 2)
    if ((rounded == 0) & (groups != 0).any(axis=-1)).any():
        raise ValueError("nonzero code group requires positive representable scale")
    trits = codes.reshape(-1, 256).astype(np.uint16) + 1
    out = np.empty((trits.shape[0], 56), dtype=np.uint8)
    for start, width, offset, count in ((0, 32, 0, 5), (160, 16, 32, 5), (240, 4, 48, 4)):
        values = trits[:, start : start + width * count].reshape(-1, count, width)
        q = np.zeros((len(trits), width), dtype=np.uint16)
        for i in range(count):
            q = q * 3 + values[:, i]
        if count == 4:
            q *= 3
        out[:, offset : offset + width] = ((q * 256 + 242) // 243).astype(np.uint8)
    out[:, 52:] = rounded.view(np.uint8).reshape(-1, 4)
    return out.reshape(shape).reshape(*codes.shape[:-1], codes.shape[-1] // 256 * 56)


def unpack(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode including the original TQ1_0's interleaved 32/16/4 trit order."""
    data = np.asarray(data)
    if data.dtype != np.uint8 or data.ndim < 1 or data.shape[-1] % 56:
        raise ValueError("require uint8 blocks of 56 bytes")
    rows = data.reshape(-1, 56)
    scales = rows[:, 52:].copy().view("<f2").reshape(-1, 2)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("invalid encoded scale")
    codes = np.empty((len(rows), 256), dtype=np.int8)
    for start, width, offset, count in ((0, 32, 0, 5), (160, 16, 32, 5), (240, 4, 48, 4)):
        for n in range(count):
            q = (rows[:, offset : offset + width].astype(np.uint16) * 3**n) & 255
            codes[:, start + n * width : start + (n + 1) * width] = ((q * 3) >> 8).astype(np.int8) - 1
    if ((scales == 0) & (codes.reshape(-1, 2, 128) != 0).any(axis=-1)).any():
        raise ValueError("zero scale for nonzero codes")
    shape = (*data.shape[:-1], data.shape[-1] // 56 * 256)
    return codes.reshape(shape), scales.reshape(*shape[:-1], shape[-1] // 128)


def dequantize(data: np.ndarray) -> np.ndarray:
    codes, scales = unpack(data)
    return cast(
        np.ndarray,
        (codes.reshape(*codes.shape[:-1], -1, 128).astype(np.float32) * scales[..., None]).reshape(codes.shape),
    )
