from __future__ import annotations

import torch

from openternary.research.global_ternary.artifacts import ExportedTernaryLinear
from openternary.research.global_ternary.lrqat_linear import LRQATTernaryLinear
from openternary.research.global_ternary.math import rotate_last_dim


def test_rank8_hard_forward_gradients_and_export() -> None:
    source = torch.nn.Linear(128, 6, bias=False)
    module = LRQATTernaryLinear(source, torch.eye(128), name="tiny.q_proj", rank=8, seed=42).train()
    values = torch.randn(2, 3, 128, requires_grad=True)
    output = module(values)
    output.square().mean().backward()
    assert module.adapter_b is not None and module.adapter_a is not None
    assert module.adapter_b.grad is not None and torch.isfinite(module.adapter_b.grad).all()
    assert module.log_scale.grad is not None and torch.isfinite(module.log_scale.grad).all()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    codes, scales = module.hard_snapshot()
    assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert scales.dtype == torch.float32 and (scales >= 0).all()
    module.eval()
    with torch.no_grad():
        actual = module(values.detach())
        expected = torch.nn.functional.linear(
            rotate_last_dim(values.detach(), module.cayley),
            codes.float() * scales.repeat_interleave(128, dim=-1),
        )
    assert torch.allclose(actual, expected, atol=1e-5)


def test_rank_zero_scale_control_keeps_codes_fixed() -> None:
    module = LRQATTernaryLinear(torch.nn.Linear(128, 2, bias=False), torch.eye(128), name="tiny.scale", rank=0, seed=42)
    before, _ = module.hard_snapshot()
    with torch.no_grad():
        module.log_scale.add_(0.1)
    after, _ = module.hard_snapshot()
    assert torch.equal(before, after)


def test_frozen_cpu_basis_preserves_exact_rotation_and_initial_codes() -> None:
    source = torch.nn.Linear(256, 4, bias=False)
    rotation = torch.eye(128)
    module = LRQATTernaryLinear(source, rotation, name="tiny.cpu_basis", rank=0, seed=42)
    assert module._rotated_cpu.device.type == "cpu"
    assert torch.equal(module._rotated_cpu, rotate_last_dim(source.weight, rotation))
    codes, scales = module.hard_snapshot()
    expected = torch.round(module._rotated_cpu / scales.repeat_interleave(128, -1).clamp_min(1e-30)).clamp(-1, 1)
    assert torch.equal(codes, expected.to(torch.int8))


def test_training_module_does_not_retain_frozen_dense_source_weight() -> None:
    source = torch.nn.Linear(128, 3, bias=True)
    module = LRQATTernaryLinear(source, torch.eye(128), name="tiny.offload", rank=8, seed=42).eval()
    assert not hasattr(module, "source")
    assert module.bias is source.bias and not module.bias.requires_grad
    codes, scales = module.hard_snapshot()
    values = torch.randn(2, 128)
    expected = torch.nn.functional.linear(
        rotate_last_dim(values, module.cayley),
        codes.float() * scales.repeat_interleave(128, -1),
        source.bias,
    )
    assert torch.allclose(module(values), expected, atol=1e-5)


def test_zero_group_stays_zero_and_learned_scales_are_nonnegative() -> None:
    source = torch.nn.Linear(256, 2, bias=False)
    with torch.no_grad():
        source.weight[:, :128].zero_()
    module = LRQATTernaryLinear(source, torch.eye(128), name="tiny.zero_group", rank=0, seed=42)
    # The Hadamard and Cayley rotations are block-local at G128.
    with torch.no_grad():
        module.log_scale.add_(2.0)
    codes, scales = module.hard_snapshot()
    assert torch.equal(codes[:, :128], torch.zeros_like(codes[:, :128]))
    assert torch.equal(scales[:, 0], torch.zeros_like(scales[:, 0]))
    assert torch.isfinite(scales).all() and (scales >= 0).all()


def test_exported_cache_uses_only_codes_scale_and_rotation() -> None:
    source = torch.nn.Linear(128, 3, bias=False, dtype=torch.bfloat16)
    training = LRQATTernaryLinear(source, torch.eye(128), name="tiny.export", rank=8, seed=42).eval()
    values = torch.randn(2, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = training(values)
        codes, scales = training.hard_snapshot()
    fresh_source = torch.nn.Linear(128, 3, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        fresh_source.weight.fill_(77)
    exported = ExportedTernaryLinear(fresh_source, codes, scales, training.cayley.cpu()).eval()
    with torch.no_grad():
        actual = exported(values)
    assert torch.equal(expected, actual)
