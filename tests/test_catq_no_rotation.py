"""Contract tests for the independent no-rotation ternary research recipe."""

from __future__ import annotations

import torch

from openternary.research.catq_artifacts import ExportedCatQLinear
from openternary.research.catq_no_rotation import (
    AbsMeanNoRotationLinear,
    CatQTernaryLinear,
    grouped_quantize,
    hard_trits,
    soft_trits,
)


def factors(rows: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(torch.zeros(rows, 1, dtype=torch.float32) for _ in range(3))  # type: ignore[return-value]


def test_grouped_hard_boundaries_zero_and_scale_contract() -> None:
    values = torch.zeros(2, 128)
    values[1] = torch.linspace(-1, 1, 128)
    mu, scale, threshold = factors()
    weights, codes, scales = grouped_quantize(values, mu, scale, threshold, hard=True, sharpness=30)
    assert codes.dtype == torch.int8
    assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert torch.equal(codes[0], torch.zeros(128, dtype=torch.int8))
    assert (scales > 0).all()
    assert torch.equal(weights, codes.float() * scales.repeat_interleave(128, -1))
    assert torch.equal(hard_trits(torch.tensor([-0.5, 0.5]), torch.tensor(0.5)), torch.zeros(2))


def test_soft_proxy_gradient_and_hard_forward_surrogate() -> None:
    values = torch.linspace(-2, 2, 128).reshape(1, 128).requires_grad_()
    mu, scale, threshold = (x.requires_grad_() for x in factors(1))
    q, codes, scales = grouped_quantize(values, mu, scale, threshold, hard=True, sharpness=2)
    assert torch.equal(q, codes.float() * scales.repeat_interleave(128, -1))
    (q * torch.linspace(0.2, 1.7, 128).reshape(1, 128)).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (values, mu, scale, threshold))
    assert all(t.grad is not None and t.grad.abs().sum() > 0 for t in (values, mu, scale, threshold))
    z = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    assert torch.equal(soft_trits(z, torch.tensor(0.5), 0), z)
    soft_trits(z, torch.tensor(0.5), 2).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_linear_noquant_identity_lora_and_code_only_reload() -> None:
    torch.manual_seed(42)
    source = torch.nn.Linear(128, 4, bias=True).to(torch.bfloat16)
    original = torch.nn.Linear(128, 4, bias=True).to(torch.bfloat16)
    original.load_state_dict(source.state_dict())
    module = CatQTernaryLinear(source, name="fixture.linear", rank=8, seed=42)
    x = torch.randn(2, 128).to(torch.bfloat16)
    module.quant_enabled = False
    assert torch.equal(module(x), original(x))
    module.quant_enabled = True
    module.hard = True
    loss = module(x).float().square().sum()
    loss.backward()
    assert module.adapter_b is not None and module.adapter_b.grad is not None
    assert module.adapter_b.grad.abs().sum() > 0
    assert module.adapter_a is not None and module.adapter_a.grad is not None
    assert original.weight.grad is None
    codes, scales = module.hard_snapshot()
    exported = ExportedCatQLinear(original, codes, scales)
    assert torch.equal(module(x), exported(x))
    assert set(dict(exported.named_buffers())) == {"weight"}
    assert "adapter_a" not in dict(exported.named_parameters())


def test_cpu_lowrank_path_has_hard_gradient() -> None:
    source = torch.nn.Linear(128, 2, bias=False)
    module = CatQTernaryLinear(source, name="fixture.cpu", rank=8, seed=42, stable_lowrank_cpu=True)
    module.hard = True
    module(torch.randn(2, 128)).square().sum().backward()
    assert module.adapter_b is not None and module.adapter_b.grad is not None
    assert module.adapter_b.grad.abs().sum() > 0


def test_outer_lowrank_matches_matmul_forward() -> None:
    source = torch.nn.Linear(128, 2, bias=False)
    gpu = CatQTernaryLinear(source, name="fixture.outer", rank=8, seed=42)
    outer = CatQTernaryLinear(source, name="fixture.outer", rank=8, seed=42, stable_lowrank_outer=True)
    assert gpu.adapter_b is not None and outer.adapter_b is not None
    with torch.no_grad():
        values = torch.randn_like(gpu.adapter_b) * 0.01
        gpu.adapter_b.copy_(values)
        outer.adapter_b.copy_(values)
    assert torch.allclose(gpu._values(), outer._values(), atol=1e-7)


def test_absmean_ablation_initial_codes_match_reference() -> None:
    from openternary.quant.grouping import quantize_groupwise

    torch.manual_seed(7)
    source = torch.nn.Linear(128, 3, bias=False)
    module = AbsMeanNoRotationLinear(source, name="fixture.absmean", seed=42)
    codes, scales = module.hard_snapshot()
    reference = quantize_groupwise(source.weight, 128)
    assert torch.equal(codes, reference.codes)
    assert torch.equal(scales.reshape(-1), reference.scales)
    x = torch.randn(2, 128)
    module(x).square().sum().backward()
    assert module.adapter_b is not None and module.adapter_b.grad is not None
    assert module.adapter_b.grad.abs().sum() > 0


def test_invalid_group_rejected() -> None:
    values = torch.zeros(1, 129)
    mu, scale, threshold = factors(1)
    try:
        grouped_quantize(values, mu, scale, threshold, hard=True, sharpness=1)
    except ValueError:
        pass
    else:
        raise AssertionError("tail grouping must be explicit")
