"""Recover hard artifacts one target at a time from completed trainable state."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from openternary.research.catq_artifacts import verify_bundle
from openternary.research.catq_no_rotation import GROUP_SIZE, RECIPE_VERSION, CatQTernaryLinear
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.services.identity import snapshot_identity


def snapshot_joint_checkpoint(*, run: Path, initial_trainables: Path, output: Path) -> dict[str, Any]:
    """Extract an immutable export input from a committed intermediate checkpoint."""
    run, initial_trainables, output = (path.resolve() for path in (run, initial_trainables, output))
    if output.exists():
        raise FileExistsError(output)
    identity_path = run / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if sha256_file(initial_trainables) != identity.get("initial_trainables_sha256"):
        raise ValueError("initial checkpoint changed")
    pointer = json.loads((run / "checkpoint_latest.json").read_text(encoding="utf-8"))
    checkpoint = run / pointer["file"]
    if checkpoint.resolve().parent != run or sha256_file(checkpoint) != pointer["sha256"]:
        raise ValueError("checkpoint path/hash mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cursor = state["cursor"]
    if state["identity"] != identity or cursor != pointer["cursor"] or len(state["progress"]["updates"]) != cursor:
        raise ValueError("checkpoint identity/cursor mismatch")
    saved = load_file(str(initial_trainables), device="cpu")
    if not set(state["parameters"]) <= set(saved):
        raise ValueError("checkpoint has unknown trainable names")
    for name, parameter in state["parameters"].items():
        if (
            parameter.shape != saved[name].shape
            or parameter.dtype != torch.float32
            or not torch.isfinite(parameter).all()
        ):
            raise ValueError(f"checkpoint parameter mismatch: {name}")
        saved[name] = parameter.contiguous()
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    temporary.mkdir(parents=False)
    save_file(saved, str(temporary / "trainables.safetensors"))
    snapshot_identity_record = {
        **identity,
        "max_updates": cursor,
        "snapshot_parent_identity_sha256": sha256_file(identity_path),
        "snapshot_parent_max_updates": identity["max_updates"],
        "snapshot_parent_checkpoint_sha256": pointer["sha256"],
        "snapshot_note": "Export input for this committed update; parent training budget is unchanged.",
    }
    progress = {
        **state["progress"],
        "status": "CHECKPOINT_SNAPSHOT_FOR_EXPORT",
        "trainables_sha256": sha256_file(temporary / "trainables.safetensors"),
    }
    for filename, payload in (("identity.json", snapshot_identity_record), ("progress.json", progress)):
        (temporary / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return {
        "status": "CHECKPOINT_SNAPSHOT_FOR_EXPORT",
        "cursor": cursor,
        "trainables_sha256": progress["trainables_sha256"],
    }


@torch.no_grad()
def recover_hard_bundle(
    *, source: Path, canonical_manifest: Path, completed_run: Path, output: Path, memory_fraction: float = 0.75
) -> dict[str, Any]:
    """Recreate codes/scales on the original GPU recipe with bounded residency."""
    if not 0 < memory_fraction <= 0.8:
        raise ValueError("recovery memory fraction must be in (0, 0.8]")
    source, canonical_manifest, completed_run, output = (
        path.resolve() for path in (source, canonical_manifest, completed_run, output)
    )
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(output)
    identity = json.loads((completed_run / "identity.json").read_text(encoding="utf-8"))
    progress = json.loads((completed_run / "progress.json").read_text(encoding="utf-8"))
    source_id = snapshot_identity(source)
    names = canonical_target_names(canonical_manifest, source)
    if (
        identity.get("source_identity") != source_id
        or identity.get("canonical_manifest_sha256") != sha256_file(canonical_manifest)
        or identity.get("target_count") != len(names)
        or identity.get("hard") is not True
        or identity.get("stable_lowrank_outer") is not True
        or len(progress.get("updates", [])) != identity.get("max_updates")
        or [row["update"] for row in progress["updates"]] != list(range(1, identity["max_updates"] + 1))
    ):
        raise ValueError("completed hard training identity/cursor mismatch")
    checkpoint = completed_run / "trainables.safetensors"
    checkpoint_hash = sha256_file(checkpoint)
    if progress.get("trainables_sha256") is not None and progress["trainables_sha256"] != checkpoint_hash:
        raise ValueError("completed trainables hash mismatch")
    saved = load_file(str(checkpoint), device="cpu")
    parts = ("adapter_a", "adapter_b", "mu_factor", "log_scale_factor", "log_threshold_factor")
    expected = {f"{name}.{part}" for name in names for part in parts}
    if set(saved) != expected or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in saved.values()):
        raise ValueError("checkpoint parameter set/dtype/finiteness mismatch")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    torch.cuda.reset_peak_memory_stats()
    entries: dict[str, dict[str, Any]] = {}
    partial_matches: list[str] = []
    partial_unreadable: list[str] = []
    started = time.monotonic()
    temporary.mkdir(parents=False)
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as original:
        for index, name in enumerate(names):
            weight = original.get_tensor(name + ".weight")
            if weight.dtype != torch.bfloat16 or weight.ndim != 2:
                raise ValueError(f"source dtype/shape mismatch: {name}")
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
            layer.weight = torch.nn.Parameter(weight.to("cuda:0"), requires_grad=False)
            module = CatQTernaryLinear(layer, name=name, rank=8, seed=42, stable_lowrank_outer=True)
            for part, parameter in module.named_parameters():
                value = saved[f"{name}.{part}"]
                if value.shape != parameter.shape:
                    raise ValueError(f"checkpoint shape mismatch: {name}.{part}")
                parameter.copy_(value.to(parameter.device))
                parameter.requires_grad_(False)
            module.hard = True
            module.sharpness = float(identity["sharpness"])
            codes, scales = module.hard_snapshot()
            filename = f"target-{index:03d}.safetensors"
            partial_path = completed_run / "hard_bundle.tmp" / filename
            if partial_path.exists():
                try:
                    prior = load_file(str(partial_path), device="cpu")
                except Exception:
                    partial_unreadable.append(filename)
                else:
                    if (
                        set(prior) != {"codes", "scales"}
                        or not torch.equal(codes, prior["codes"])
                        or not torch.equal(scales, prior["scales"])
                    ):
                        raise ValueError(f"prior valid hard artifact differs: {filename}")
                    partial_matches.append(filename)
            path = temporary / filename
            save_file({"codes": codes, "scales": scales}, str(path))
            entries[name] = {
                "file": filename,
                "sha256": sha256_file(path),
                "shape": list(codes.shape),
                "group_count": scales.numel(),
            }
            del module, layer, weight, codes, scales
            if (index + 1) % 16 == 0 or index + 1 == len(names):
                print(
                    json.dumps(
                        {"exported_targets": index + 1, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
                    ),
                    flush=True,
                )
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "recipe": RECIPE_VERSION,
        "source_identity": source_id,
        "canonical_manifest_sha256": sha256_file(canonical_manifest),
        "target_count": len(names),
        "group_size": GROUP_SIZE,
        "code_alphabet": [-1, 0, 1],
        "scale_dtype": "float32",
        "rotation": "identity",
        "runtime_type": "bf16_fake_quant_no_rotation",
        "native_packed_inference": False,
        "training_provenance": {
            "identity": identity,
            "identity_sha256": sha256_file(completed_run / "identity.json"),
            "trainables_sha256": checkpoint_hash,
            "progress_sha256": sha256_file(completed_run / "progress.json"),
            "exporter_sha256": sha256_file(Path(__file__)),
            "scope": "Provenance hashes only; training tensors are not required for inference.",
        },
        "entries": entries,
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_bundle(temporary, source=source, rotation_manifest=canonical_manifest)
    temporary.replace(output)
    return {
        "status": "RECOVERED_HARD_BUNDLE_NOT_QUALITY_ACCEPTED",
        "training_updates_replayed": 0,
        "completed_training_updates": len(progress["updates"]),
        "trainables_sha256": checkpoint_hash,
        "target_count": len(names),
        "prior_partial_exact_matches": partial_matches,
        "prior_partial_unreadable": partial_unreadable,
        "bundle": str(output),
        "bundle_manifest_sha256": sha256_file(output / "manifest.json"),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "memory_fraction_cap": memory_fraction,
        "elapsed_seconds": time.monotonic() - started,
    }
