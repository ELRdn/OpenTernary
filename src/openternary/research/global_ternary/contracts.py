"""Fail-closed target and budget contracts for the global ternary campaign."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GROUP_SIZE = 128
TARGET_COUNT = 205
REFERENCE_MANIFEST_SHA256 = "6bbcb65083ce84de6593a36536b64d01d5a66a799991cdb762f75664965954af"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_target_names(manifest: Path, source: Path) -> tuple[str, ...]:
    """Use the frozen manifest as authority, then independently check its topology."""
    if sha256_file(manifest) != REFERENCE_MANIFEST_SHA256:
        raise ValueError("canonical rotation manifest hash changed")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or Path(payload.get("source", "")).resolve() != source.resolve():
        raise ValueError("rotation manifest source/schema mismatch")
    rotations = payload.get("rotations")
    if not isinstance(rotations, dict) or len(rotations) != TARGET_COUNT:
        raise ValueError("canonical manifest must contain exactly 205 rotations")
    names = tuple(sorted(rotations))
    roles = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    for layer in range(35):
        expected = {f"model.language_model.layers.{layer}.{role}" for role in roles}
        if layer < 15:
            expected.update(f"model.language_model.layers.{layer}.self_attn.{role}" for role in ("k_proj", "v_proj"))
        found = {name for name in names if name.startswith(f"model.language_model.layers.{layer}.")}
        if found != expected:
            raise ValueError(f"canonical target mismatch in layer {layer}")
    return names


def quality_gate(base: dict[str, float], candidate: dict[str, float]) -> dict[str, float | bool]:
    """Mirror the frozen gate without rounding instruction-case differences."""
    en = (candidate["general_ppl"] - base["general_ppl"]) / base["general_ppl"]
    ja = (candidate["japanese_ppl"] - base["japanese_ppl"]) / base["japanese_ppl"]
    instruction_delta = candidate["instruction_score"] - base["instruction_score"]
    composite = -0.35 * en - 0.35 * ja + 0.30 * instruction_delta / 100
    return {
        "english_relative_ppl": en,
        "japanese_relative_ppl": ja,
        "instruction_delta_points": instruction_delta,
        "composite": composite,
        "passed": en <= 0.02
        and ja <= 0.02
        and instruction_delta >= -2
        and composite > 0
        and candidate["collapse_count"] == 0,
    }
