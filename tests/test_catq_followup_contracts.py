"""Previously missing quantizer edges and exact matched-token schedules."""

import pytest
import torch

from openternary.research.catq_artifacts import ExportedCatQLinear
from openternary.research.catq_checked import checked_grouped_quantize, rank0_scale_threshold
from openternary.research.catq_completion_data import token_schedule
from openternary.research.catq_no_rotation import grouped_quantize, hard_trits, soft_trits


def test_soft_gradcheck_and_small_sharpness() -> None:
    z = torch.tensor([-1.3, -0.49, 0.2, 0.51, 1.1], dtype=torch.float64, requires_grad=True)
    threshold = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, t: soft_trits(x, t, 2), (z, threshold))
    for sharpness in (0, 1e-8, 0.999e-5, 1e-5, 1.001e-5):
        result = soft_trits(z, threshold, sharpness)
        assert torch.isfinite(result).all()
        assert torch.allclose(result, z, atol=1e-8, rtol=1e-8)


def test_strict_threshold_neighbors() -> None:
    half = torch.tensor(0.5, dtype=torch.float32)
    above = torch.nextafter(half, torch.tensor(float("inf")))
    inside = torch.nextafter(half, torch.tensor(0.0))
    values = torch.stack((-above, -half, -inside, inside, half, above))
    assert hard_trits(values, half).tolist() == [-1, 0, 0, 0, 0, 1]


def test_multiple_rows_groups_and_tiny_scales_exact_reconstruction() -> None:
    values = torch.arange(768, dtype=torch.float32).reshape(3, 256) * 1e-12
    values[1, :128] = 0
    factors = [torch.zeros(3, 2) for _ in range(3)]
    factors[1].fill_(-10)
    checked = checked_grouped_quantize(values, *factors, hard=True, sharpness=2)
    reference = grouped_quantize(values, *factors, hard=True, sharpness=2)
    assert all(torch.equal(a, b) for a, b in zip(checked, reference, strict=True))
    weight, codes, scales = checked
    assert torch.equal(weight, codes.float() * scales.repeat_interleave(128, -1))
    assert (scales > 0).all() and (codes[1, :128] == 0).all()


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_inputs_rejected(invalid: float) -> None:
    for position in range(4):
        inputs = [torch.ones(1, 128), torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 1)]
        inputs[position].view(-1)[0] = invalid
        with pytest.raises(ValueError):
            checked_grouped_quantize(*inputs, hard=True, sharpness=2)


@pytest.mark.parametrize("value", [-1000.0, 1000.0])
@pytest.mark.parametrize("position", [1, 2])
def test_finite_factor_exponential_failure_rejected(value: float, position: int) -> None:
    factors = [torch.zeros(1, 1) for _ in range(3)]
    factors[position].fill_(value)
    with pytest.raises(ValueError):
        checked_grouped_quantize(torch.ones(1, 128), *factors, hard=True, sharpness=2)


def test_effective_threshold_underflow_rejected() -> None:
    with pytest.raises(ValueError, match="effective threshold"):
        checked_grouped_quantize(
            torch.zeros(1, 128),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            torch.full((1, 1), -103.0),
            hard=True,
            sharpness=2,
        )


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_epsilon(epsilon: float) -> None:
    with pytest.raises(ValueError):
        checked_grouped_quantize(
            torch.zeros(1, 128), *[torch.zeros(1, 1) for _ in range(3)], hard=True, sharpness=2, epsilon=epsilon
        )


def test_rank0_scale_threshold_gradients_update_and_reload() -> None:
    torch.manual_seed(13)
    source = torch.nn.Linear(256, 3, bias=False)
    module = rank0_scale_threshold(source, name="rank0")
    module.hard, module.sharpness = True, 2.0
    before = {name: p.detach().clone() for name, p in module.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=0.001)
    x = torch.randn(4, 256)
    module(x).square().mean().backward()
    assert module.adapter_a is None and module.adapter_b is None
    assert module.mu_factor.grad is None
    for parameter in (module.log_scale_factor, module.log_threshold_factor):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    optimizer.step()
    assert torch.equal(module.mu_factor, before["mu_factor"])
    assert not torch.equal(module.log_scale_factor, before["log_scale_factor"])
    codes, scales = module.hard_snapshot()
    reloaded = ExportedCatQLinear(source, codes, scales)
    assert torch.equal(module(x), reloaded(x))


def test_matching_preserves_sequences_and_covers_each_parent() -> None:
    for lengths in ([192] * 8, [72, 83, 99, 120, 137, 143, 159, 211]):
        order = token_schedule(lengths, 6144, 42)
        assert sum(lengths[i] for i in order) == 6144
        assert set(order) == set(range(8))
        assert order == token_schedule(lengths, 6144, 42)
        if len(set(lengths)) == 1:
            assert all(order.count(index) == 4 for index in range(8))
    with pytest.raises(ValueError):
        token_schedule([192] * 8, 6145, 42)
