"""Spend spare GGUF bytes on calibrated protected-weight precision, without removing ternary."""

from __future__ import annotations

import math


def choose_upgrades(rows: list[dict], available_bytes: int) -> list[str]:
    if available_bytes < 0 or any(r["bytes"] <= 0 or not math.isfinite(r["gain"]) or r["gain"] < 0 for r in rows):
        raise ValueError("invalid protection budget or cost/gain")
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("duplicate protection candidate")
    chosen = []
    for row in sorted(rows, key=lambda r: (-r["gain"] / r["bytes"], r["name"])):
        if row["gain"] > 0 and row["bytes"] <= available_bytes:
            chosen.append(row["name"])
            available_bytes -= row["bytes"]
    return chosen
