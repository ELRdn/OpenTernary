"""CPU storage for autograd saves, gated by an existing eight-update canary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from openternary.research.catq_joint_runner import atomic_json
from openternary.research.catq_shared_canary import run_canary
from openternary.research.global_ternary.contracts import sha256_file


def shared_kv_equal(prior: dict[str, Any], current: dict[str, Any]) -> bool:
    """Upgrade only the known legacy layer15/producer13 observation schema."""
    old_rows = prior["shared_kv_observations"]
    legacy_keys = {"same_student_objects", "grad_enabled", "key_requires_grad", "value_requires_grad"}
    if old_rows and all(set(row) == legacy_keys for row in old_rows):
        if prior["window_layers"] != [12, 13, 14, 15] or prior["shared_kv_producers"] != {
            "sliding_attention": 13,
            "full_attention": 14,
        }:
            raise ValueError("unknown legacy K/V observation scope")
        old_rows = [
            {**row, "consumer_layer": 15, "producer_layer": 13, "producer_inside_window": True} for row in old_rows
        ]
    return bool(old_rows) and old_rows == current["shared_kv_observations"]


def run_with_cpu_saved(
    *, spec: dict[str, Any], arm: str, output: Path, reference: Path | None = None, audit_only: bool = False
) -> None:
    """Keep arithmetic on GPU and store backward tensors on CPU without casting."""
    settings = spec["saved_activation_storage"]
    implementation_hash = sha256_file(Path(__file__))
    if settings["mode"] != "torch.save_on_cpu" or settings["pin_memory"] is not False:
        raise ValueError("unregistered activation storage mode")
    gate_path = Path(settings["equivalence_gate"])
    if audit_only and reference is None:
        raise ValueError("audit-only mode requires an existing reference")
    if reference is None:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate["status"] != "PASS_EXACT_CANARY_OFFLOAD" or gate["implementation_sha256"] != implementation_hash:
            raise ValueError("saved-activation offload equivalence is not established")
    elif gate_path.exists():
        raise FileExistsError(gate_path)
    if not audit_only:
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            run_canary(spec=spec, arm=arm, output=output)
    result = json.loads((output / "report.json").read_text(encoding="utf-8"))
    if not audit_only:
        atomic_json(
            output / "activation_storage.json",
            {
                "mode": "torch.autograd.graph.save_on_cpu(pin_memory=False)",
                "implementation_sha256": implementation_hash,
                "settings": settings,
                "arithmetic_device": "cuda:0",
                "saved_tensor_dtype_conversion": False,
            },
        )
    if reference is not None:
        prior = json.loads(reference.read_text(encoding="utf-8"))
        keys = (
            "arm",
            "window_layers",
            "target_count",
            "source_identity",
            "canonical_manifest_sha256",
            "teacher_cache_manifest_sha256",
            "canary_teacher_manifest_sha256",
            "trainable_registry",
            "processed_nonpad_tokens",
            "hard_only_nonpad_tokens",
            "initial_held_output_relative_mse",
            "final_held_output_relative_mse",
            "initial_train_output_relative_mse",
            "final_train_output_relative_mse",
            "train_held_gap",
            "threshold_margin_first_1024_groups_per_target",
            "initial_hard_full_model_probe",
            "final_hard_full_model_probe",
            "hard_code_changed_fraction",
            "hard_zero_fraction",
            "trainables_sha256",
            "prefix_vs_full_exact_equal",
        )
        checks = {key: result[key] == prior[key] for key in keys}
        checks["shared_kv_observations"] = shared_kv_equal(prior, result)
        update_keys = (
            "update",
            "row_id",
            "nonpad_tokens",
            "hard",
            "sharpness",
            "window_huber_normalized",
            "variable_norms",
        )
        checks["eight_update_traces"] = len(result["updates"]) == len(prior["updates"]) == 8 and all(
            all(left[key] == right[key] for key in update_keys)
            for left, right in zip(result["updates"], prior["updates"], strict=True)
        )
        report = {
            "status": "PASS_EXACT_CANARY_OFFLOAD" if all(checks.values()) else "BLOCKED_RUNTIME_EQUIVALENCE",
            "checks": checks,
            "reference": str(reference),
            "reference_sha256": sha256_file(reference),
            "candidate": str(output / "report.json"),
            "candidate_sha256": sha256_file(output / "report.json"),
            "implementation_sha256": implementation_hash,
            "execution_implementation_sha256": json.loads(
                (output / "activation_storage.json").read_text(encoding="utf-8")
            )["implementation_sha256"],
            "legacy_schema_mapping": "layer15/producer13/inside=True added only for the known legacy window12-15 schema; all original fields and all numerical equality tests retained",
            "scope": "8 updates, losses, per-variable-family gradient/update norms, final trainables hash and hard probes; full gradient arrays were not retained by the original canary",
        }
        atomic_json(gate_path, report)
        print(
            json.dumps({"offload_gate": report["status"], "failed": [k for k, v in checks.items() if not v]}),
            flush=True,
        )
        if not all(checks.values()):
            raise ValueError("CPU saved-activation replay differs; outside-window jobs are blocked")
