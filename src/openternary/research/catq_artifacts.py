"""Code/scale-only no-rotation research artifact; no training state is loaded."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from openternary.research.catq_no_rotation import GROUP_SIZE, RECIPE_VERSION, CatQTernaryLinear
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


@torch.no_grad()
def untargeted_parameter_fingerprint(model: torch.nn.Module, names: tuple[str, ...]) -> dict[str, Any]:
    """Hash every parameter outside the canonical target weights in bounded chunks."""
    excluded = {name + ".weight" for name in names}
    digest = hashlib.sha256()
    count, elements = 0, 0
    for name, parameter in sorted(model.named_parameters()):
        if name in excluded:
            continue
        metadata = json.dumps([name, list(parameter.shape), str(parameter.dtype)], separators=(",", ":")).encode()
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        flattened = parameter.detach().contiguous().reshape(-1)
        for start in range(0, flattened.numel(), 4 * 1024 * 1024):
            digest.update(flattened[start : start + 4 * 1024 * 1024].cpu().view(torch.uint8).numpy().tobytes())
        count += 1
        elements += flattened.numel()
    return {"sha256": digest.hexdigest(), "parameter_count": count, "parameter_elements": elements}


class ExportedCatQLinear(torch.nn.Module):
    """Inference uses only a dense cache derived from verified hard codes/scales."""

    def __init__(self, source: torch.nn.Linear, codes: torch.Tensor, scales: torch.Tensor) -> None:
        super().__init__()
        if codes.dtype != torch.int8 or codes.shape != source.weight.shape or scales.dtype != torch.float32:
            raise ValueError("bad code/scale/source shape or dtype")
        self.bias = source.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)
        weight = codes.float() * scales.repeat_interleave(GROUP_SIZE, dim=-1)
        self.register_buffer("weight", weight.to(device=source.weight.device, dtype=source.weight.dtype))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return functional.linear(values, cast(torch.Tensor, self.weight), self.bias)


def export_bundle(
    root: Path,
    modules: dict[str, CatQTernaryLinear],
    *,
    source: Path,
    rotation_manifest: Path,
) -> Path:
    """Publish a complete 205-target bundle atomically after each file is hashed."""
    names = canonical_target_names(rotation_manifest, source)
    if set(modules) != set(names) or any(not module.hard for module in modules.values()):
        raise ValueError("all canonical targets must be in hard stage")
    if root.exists() or root.with_name(root.name + ".tmp").exists():
        raise FileExistsError(root)
    temporary = root.with_name(root.name + ".tmp")
    temporary.mkdir(parents=False)
    entries: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(names):
        codes, scales = modules[name].hard_snapshot()
        filename = f"target-{index:03d}.safetensors"
        path = temporary / filename
        save_file({"codes": codes, "scales": scales}, str(path))
        entries[name] = {
            "file": filename,
            "sha256": sha256_file(path),
            "shape": list(codes.shape),
            "group_count": scales.numel(),
        }
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "recipe": RECIPE_VERSION,
        "source_identity": snapshot_identity(source),
        "canonical_manifest_sha256": sha256_file(rotation_manifest),
        "target_count": 205,
        "group_size": GROUP_SIZE,
        "code_alphabet": [-1, 0, 1],
        "scale_dtype": "float32",
        "rotation": "identity",
        "runtime_type": "bf16_fake_quant_no_rotation",
        "native_packed_inference": False,
        "entries": entries,
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root)
    return root / "manifest.json"


def verify_bundle(root: Path, *, source: Path, rotation_manifest: Path) -> dict[str, Any]:
    names = canonical_target_names(rotation_manifest, source)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "COMPLETE"
        or manifest.get("recipe") != RECIPE_VERSION
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("canonical_manifest_sha256") != sha256_file(rotation_manifest)
        or manifest.get("target_count") != 205
        or manifest.get("group_size") != GROUP_SIZE
        or manifest.get("code_alphabet") != [-1, 0, 1]
        or manifest.get("scale_dtype") != "float32"
        or manifest.get("rotation") != "identity"
        or manifest.get("runtime_type") != "bf16_fake_quant_no_rotation"
        or manifest.get("native_packed_inference") is not False
        or set(manifest.get("entries", {})) != set(names)
    ):
        raise ValueError("no-rotation artifact contract mismatch")
    for name in names:
        entry = manifest["entries"][name]
        path = root / entry["file"]
        if path.resolve().parent != root.resolve() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"artifact path or hash mismatch: {name}")
        tensors = load_file(str(path), device="cpu")
        if set(tensors) != {"codes", "scales"}:
            raise ValueError(f"artifact contains unexpected tensors: {name}")
        codes, scales = tensors["codes"], tensors["scales"]
        if (
            codes.dtype != torch.int8
            or codes.ndim != 2
            or codes.shape[1] % GROUP_SIZE
            or list(codes.shape) != entry["shape"]
            or scales.dtype != torch.float32
            or list(scales.shape) != [codes.shape[0], codes.shape[1] // GROUP_SIZE]
            or scales.numel() != entry["group_count"]
            or not torch.isfinite(scales).all()
            or (scales <= 0).any()
            or not torch.all((codes >= -1) & (codes <= 1))
        ):
            raise ValueError(f"invalid hard ternary tensor: {name}")
    return cast(dict[str, Any], manifest)


def install_bundle(
    model: torch.nn.Module,
    root: Path,
    *,
    source: Path,
    rotation_manifest: Path,
) -> dict[str, ExportedCatQLinear]:
    manifest = verify_bundle(root, source=source, rotation_manifest=rotation_manifest)
    installed: dict[str, ExportedCatQLinear] = {}
    for name, entry in manifest["entries"].items():
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        original = getattr(parent, child)
        if not isinstance(original, torch.nn.Linear):
            raise TypeError(f"expected Linear target: {name}")
        tensors = load_file(str(root / entry["file"]), device="cpu")
        replacement = ExportedCatQLinear(original, tensors["codes"], tensors["scales"])
        setattr(parent, child, replacement)
        installed[name] = replacement
    return installed
