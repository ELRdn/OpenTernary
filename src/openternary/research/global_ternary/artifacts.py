"""Code/scale/rotation-only research bundle with strict fresh reload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import load_file, save_file

from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.lrqat_linear import LRQATTernaryLinear
from openternary.research.global_ternary.math import rotate_last_dim
from openternary.services.identity import snapshot_identity


def export_bundle(
    root: Path,
    modules: dict[str, LRQATTernaryLinear],
    *,
    source: Path,
    rotation_manifest: Path,
) -> Path:
    """Atomically write one file per module, then publish the complete manifest."""
    names = canonical_target_names(rotation_manifest, source)
    if set(modules) != set(names) or any(module.lambda_mix != 1 for module in modules.values()):
        raise ValueError("export requires all 205 hard targets at lambda=1")
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=False)
    entries: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(names):
        module = modules[name]
        codes, scales = module.hard_snapshot()
        payload = {
            "codes": codes.contiguous(),
            "scales": scales.contiguous(),
            "cayley_rotation": module.cayley.detach().cpu().contiguous(),
        }
        filename = f"target-{index:03d}.safetensors"
        temporary = root / f"{filename}.tmp"
        final = root / filename
        save_file(payload, str(temporary))
        temporary.replace(final)
        entries[name] = {
            "file": filename,
            "sha256": sha256_file(final),
            "shape": list(codes.shape),
            "group_count": scales.numel(),
            "code_bytes": codes.numel(),
            "scale_bytes": scales.numel() * 4,
        }
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "source_identity": snapshot_identity(source),
        "rotation_manifest_sha256": sha256_file(rotation_manifest),
        "target_count": len(names),
        "group_size": 128,
        "code_alphabet": [-1, 0, 1],
        "scale_dtype": "float32",
        "rotation": "normalized-hadamard-128-then-cayley-128",
        "runtime_type": "bf16_fake_quant_with_input_rotation",
        "native_packed_inference": False,
        "entries": entries,
    }
    manifest_path = root / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest_path


def verify_bundle(root: Path, *, source: Path, rotation_manifest: Path) -> dict[str, Any]:
    names = canonical_target_names(rotation_manifest, source)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "COMPLETE"
        or manifest.get("source_identity") != snapshot_identity(source)
        or manifest.get("rotation_manifest_sha256") != sha256_file(rotation_manifest)
        or manifest.get("target_count") != 205
        or manifest.get("group_size") != 128
        or manifest.get("code_alphabet") != [-1, 0, 1]
        or manifest.get("scale_dtype") != "float32"
        or manifest.get("rotation") != "normalized-hadamard-128-then-cayley-128"
        or manifest.get("runtime_type") != "bf16_fake_quant_with_input_rotation"
        or manifest.get("native_packed_inference") is not False
        or set(manifest.get("entries", {})) != set(names)
    ):
        raise ValueError("ternary bundle manifest contract mismatch")
    for name in names:
        entry = manifest["entries"][name]
        path = root / entry["file"]
        if path.resolve().parent != root.resolve() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"artifact path/hash mismatch: {name}")
        tensors = load_file(str(path), device="cpu")
        if set(tensors) != {"codes", "scales", "cayley_rotation"}:
            raise ValueError(f"artifact tensor set mismatch: {name}")
        codes, scales, rotation = tensors["codes"], tensors["scales"], tensors["cayley_rotation"]
        if (
            codes.dtype != torch.int8
            or codes.ndim != 2
            or codes.shape[-1] % 128
            or list(codes.shape) != entry["shape"]
            or scales.dtype != torch.float32
            or scales.numel() != entry["group_count"]
            or scales.numel() != codes.numel() // 128
            or rotation.dtype != torch.float32
            or rotation.shape != (128, 128)
            or not torch.all((codes >= -1) & (codes <= 1))
            or not torch.isfinite(scales).all()
            or not torch.isfinite(rotation).all()
            or (scales < 0).any()
            or not torch.allclose(rotation.T @ rotation, torch.eye(128), atol=1e-4, rtol=1e-4)
        ):
            raise ValueError(f"invalid hard symmetric ternary artifact: {name}")
    return cast(dict[str, Any], manifest)


class ExportedTernaryLinear(torch.nn.Module):
    """Only a BF16 cache derived from audited codes/scales is used in forward."""

    cayley: torch.Tensor

    def __init__(
        self, source: torch.nn.Linear, codes: torch.Tensor, scales: torch.Tensor, cayley: torch.Tensor
    ) -> None:
        super().__init__()
        if source.weight.shape != codes.shape:
            raise ValueError("source target shape mismatch")
        self.source = source
        self.source.requires_grad_(False)
        self.register_buffer("cayley", cayley.to(source.weight.device))
        with torch.no_grad():
            derived = codes.float() * scales.reshape(source.out_features, source.in_features // 128).repeat_interleave(
                128, -1
            )
            self.source.weight.copy_(derived.to(source.weight.device, dtype=source.weight.dtype))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.source(rotate_last_dim(values, self.cayley).to(values.dtype)))


def install_exported_bundle(
    model: torch.nn.Module, root: Path, *, source: Path, rotation_manifest: Path
) -> dict[str, ExportedTernaryLinear]:
    """Replace every target with a code-derived BF16 cache and input rotation."""
    manifest = verify_bundle(root, source=source, rotation_manifest=rotation_manifest)
    installed = {}
    for name, entry in manifest["entries"].items():
        tensors = load_file(str(root / entry["file"]), device="cpu")
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        original = getattr(parent, child_name)
        if not isinstance(original, torch.nn.Linear):
            raise TypeError(f"expected source Linear: {name}")
        replacement = ExportedTernaryLinear(original, tensors["codes"], tensors["scales"], tensors["cayley_rotation"])
        setattr(parent, child_name, replacement)
        installed[name] = replacement
    return installed
