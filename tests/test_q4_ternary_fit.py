"""The local Q4 fitting path preserves rotation geometry and export gates."""

from __future__ import annotations

import pytest
import torch

from openternary.research.q4_ternary_fit import (
    FitConfig,
    FixedTritScaleLinear,
    FrozenHardLayerFitLinear,
    FrozenTritCodeLinear,
    LayerFitLinear,
    TrainableTritCodeLinear,
    fit_projection,
    greedy_g128_planes,
    improve_g128_codes,
    pull_latent_toward_g128,
    refit_g128_scales,
    rotate_pair,
)
from openternary.research.ternary_convergence import nearest_g128_ternary


def test_signed_hadamard_preserves_linear_output() -> None:
    generator = torch.Generator().manual_seed(5)
    inputs = torch.randn(6, 128, generator=generator)
    weight = torch.randn(3, 128, generator=generator)
    rotated_inputs, rotated_weight = rotate_pair(
        inputs, weight, method="signed_hadamard_128", name="test.projection", seed=42
    )
    assert torch.allclose(inputs @ weight.T, rotated_inputs @ rotated_weight.T, atol=1e-4)
    larger_inputs = torch.randn(6, 1536, generator=generator)
    larger_weight = torch.randn(3, 1536, generator=generator)
    large_inputs, large_weight = rotate_pair(
        larger_inputs, larger_weight, method="signed_hadamard_1024", name="test.projection", seed=42
    )
    assert torch.allclose(larger_inputs @ larger_weight.T, large_inputs @ large_weight.T, atol=2e-3)


def test_fit_reports_latent_and_requires_actual_convergence() -> None:
    weight = torch.zeros(2, 128)
    weight[:, :4] = torch.tensor([1.0, -1.0, 1.0, -1.0])
    inputs = torch.randn(8, 128, generator=torch.Generator().manual_seed(8))
    outputs = inputs @ weight.T
    latent, report = fit_projection(
        weight, inputs, outputs, name="test.projection", config=FitConfig(steps=4, learning_rate=1e-5)
    )
    assert latent.shape == weight.shape
    assert report["status"] == "LATENT_ONLY_NO_TERNARY_EXPORT"
    assert report["hard_output_loss"] < 1e-5
    assert report["convergence"]["converged"] is True


def test_invalid_rotation_and_nonfinite_input_fail_closed() -> None:
    weight = torch.zeros(2, 128)
    inputs = torch.zeros(3, 128)
    outputs = torch.zeros(3, 2)
    with pytest.raises(ValueError, match="unknown rotation"):
        fit_projection(weight, inputs, outputs, name="test", config=FitConfig(steps=3, rotation="random"))
    inputs[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        fit_projection(weight, inputs, outputs, name="test", config=FitConfig(steps=3))


def test_fit_accepts_verified_latent_for_next_round() -> None:
    weight = torch.zeros(2, 128)
    inputs = torch.randn(4, 128, generator=torch.Generator().manual_seed(9))
    outputs = torch.zeros(4, 2)
    config = FitConfig(steps=3)
    first, _ = fit_projection(weight, inputs, outputs, name="test", config=config)
    second, report = fit_projection(weight, inputs, outputs, name="test", config=config, initial_latent=first)
    assert second.shape == first.shape
    assert report["status"] == "LATENT_ONLY_NO_TERNARY_EXPORT"
    with pytest.raises(ValueError, match="invalid starting latent"):
        fit_projection(weight, inputs, outputs, name="test", config=config, initial_latent=first[:, :64])


def test_layer_fit_starts_from_qat_weight_in_each_basis() -> None:
    generator = torch.Generator().manual_seed(12)
    weight = torch.randn(3, 128, generator=generator)
    inputs = torch.randn(5, 128, generator=generator)
    expected = inputs @ weight.T
    for rotation in ("identity", "signed_hadamard_128"):
        module = LayerFitLinear(weight, name="test.projection", rotation=rotation)
        module.hardness = 0.0
        assert torch.allclose(module(inputs), expected, atol=1e-4)
        module.hardness = 1.0
        module(inputs).sum().backward()
        assert module.latent.grad is not None
        assert torch.isfinite(module.latent.grad).all()


def test_partial_proximal_pull_reduces_distance_without_hard_projection() -> None:
    generator = torch.Generator().manual_seed(13)
    latent = torch.randn(2, 128, generator=generator)
    before = torch.linalg.vector_norm(latent - nearest_g128_ternary(latent)[0])
    pull_latent_toward_g128(latent, 0.25)
    after = torch.linalg.vector_norm(latent - nearest_g128_ternary(latent)[0])
    assert after < before
    assert after > 0
    with pytest.raises(ValueError, match="invalid"):
        pull_latent_toward_g128(latent, 1.0)


def test_trainable_trit_codes_match_initial_hard_weight_and_receive_gradient() -> None:
    latent = torch.randn(2, 128, generator=torch.Generator().manual_seed(57))
    inputs = torch.randn(3, 128, generator=torch.Generator().manual_seed(58))
    module = TrainableTritCodeLinear(
        latent, name="test.projection", rotation="identity", initial_margin=0.55
    )
    expected, codes, _ = nearest_g128_ternary(latent)
    torch.testing.assert_close(module(inputs), inputs @ expected.T)
    assert torch.equal(module.hard_codes().to(torch.int8), codes)
    module(inputs).square().mean().backward()
    assert module.code_logits.grad is not None
    assert torch.isfinite(module.code_logits.grad).all()
    with torch.no_grad():
        module.code_logits[0, 0] = -0.7 if codes[0, 0] != -1 else 0.0
    assert module.hard_codes()[0, 0] != codes[0, 0]
    with pytest.raises(ValueError, match="initialization"):
        TrainableTritCodeLinear(latent, name="test", rotation="identity", initial_margin=0.5)


def test_frozen_code_logits_replay_hard_forward() -> None:
    latent = torch.randn(2, 128, generator=torch.Generator().manual_seed(59))
    values = torch.randn(3, 128, generator=torch.Generator().manual_seed(60))
    trained = TrainableTritCodeLinear(latent, name="test", rotation="identity", initial_margin=0.55)
    with torch.no_grad():
        trained.code_logits[0, 0] = -0.8
    frozen = FrozenTritCodeLinear(latent, trained.code_logits.detach(), name="test", rotation="identity")
    bf_values = values.to(torch.bfloat16)
    torch.testing.assert_close(frozen(bf_values), trained(bf_values), rtol=0, atol=0)
    with pytest.raises(ValueError, match="saved code logits"):
        FrozenTritCodeLinear(latent, torch.zeros(2, 64), name="test", rotation="identity")


def test_greedy_g128_planes_reduce_weight_residual() -> None:
    weight = torch.randn(3, 256, generator=torch.Generator().manual_seed(19))
    planes = greedy_g128_planes(weight, 3)
    errors = [torch.linalg.vector_norm(weight - sum(planes[:count])) for count in (1, 2, 3)]
    assert errors[2] <= errors[1] <= errors[0]
    for plane in planes:
        assert torch.isfinite(plane).all()
        assert plane.shape == weight.shape
    with pytest.raises(ValueError, match="plane_count"):
        greedy_g128_planes(weight, 5)


def test_activation_scale_refit_improves_teacher_output_with_fixed_codes() -> None:
    generator = torch.Generator().manual_seed(31)
    codes = torch.randint(-1, 2, (3, 256), generator=generator, dtype=torch.int8)
    initial = torch.full((3, 2), 0.5)
    target = torch.tensor([[0.8, 0.3], [0.4, 0.9], [1.0, 0.6]])
    inputs = torch.randn(128, 256, generator=generator)
    teacher = inputs @ (codes.float().reshape(3, 2, 128) * target[:, :, None]).reshape(3, 256).T
    fitted = refit_g128_scales(codes, initial, inputs, teacher, ridge_strength=1e-5, output_chunk=2)
    before = inputs @ (codes.float().reshape(3, 2, 128) * initial[:, :, None]).reshape(3, 256).T
    after = inputs @ (codes.float().reshape(3, 2, 128) * fitted[:, :, None]).reshape(3, 256).T
    assert torch.mean((after - teacher).square()) < torch.mean((before - teacher).square()) * 1e-6
    assert torch.all(fitted >= 0)
    with pytest.raises(ValueError, match="invalid"):
        refit_g128_scales(codes, initial, inputs, teacher, ridge_strength=0)


def test_coordinate_search_recovers_wrong_trit_and_reduces_output_loss() -> None:
    generator = torch.Generator().manual_seed(41)
    target = torch.randint(-1, 2, (2, 128), generator=generator, dtype=torch.int8)
    initial = target.clone()
    initial[0, 17] = 1 if int(target[0, 17]) != 1 else -1
    scales = torch.tensor([[0.5], [0.8]])
    inputs = torch.randn(96, 128, generator=generator)
    teacher = inputs @ (target.float() * scales).T
    fitted, losses = improve_g128_codes(initial, scales, inputs, teacher, sweeps=2)
    assert torch.equal(fitted, target)
    assert losses[-1] < losses[0] * 1e-8
    assert all(later <= earlier + 1e-7 for earlier, later in zip(losses, losses[1:], strict=False))
    with pytest.raises(ValueError, match="invalid"):
        improve_g128_codes(initial, scales, inputs, teacher, sweeps=0)


def test_hard_inference_cache_matches_uncached_and_invalidates_on_latent_change() -> None:
    weight = torch.randn(2, 128, generator=torch.Generator().manual_seed(23))
    inputs = torch.randn(3, 128, generator=torch.Generator().manual_seed(24)).bfloat16()
    wrapper = LayerFitLinear(weight, name="test.projection", rotation="identity").eval()
    wrapper.hardness = 1.0
    with torch.inference_mode():
        expected = wrapper(inputs)
        wrapper.cache_hard_for_inference()
        assert torch.equal(wrapper(inputs), expected)
        wrapper.latent.add_(0.2)
        changed = wrapper(inputs)
        wrapper._cached_hard = None
        assert torch.equal(wrapper(inputs), changed)


@pytest.mark.parametrize("rotation", ["identity", "signed_hadamard_128", "signed_hadamard_1024"])
@pytest.mark.parametrize("seed", [4, 42])
def test_frozen_hard_projection_matches_cached_latent_without_trainable_weight(rotation: str, seed: int) -> None:
    weight = torch.randn(3, 1024, generator=torch.Generator().manual_seed(71))
    inputs = torch.randn(4, 1024, generator=torch.Generator().manual_seed(72)).bfloat16()
    wrapper = LayerFitLinear(weight, name="test.projection", rotation=rotation, seed=seed).eval()
    wrapper.hardness = 1.0
    wrapper.cache_hard_for_inference()
    frozen = FrozenHardLayerFitLinear(wrapper.latent.detach().clone(), name="test.projection", rotation=rotation, seed=seed).eval()
    with torch.inference_mode():
        assert torch.equal(wrapper(inputs), frozen(inputs))
    assert not list(frozen.parameters())
    assert frozen.hard_weight.dtype == torch.bfloat16


@pytest.mark.parametrize("rotation", ["identity", "signed_hadamard_128", "signed_hadamard_1024"])
def test_fixed_trit_scales_start_at_hard_weight_and_train_without_code_changes(rotation: str) -> None:
    latent = torch.randn(3, 1024, generator=torch.Generator().manual_seed(101))
    inputs = torch.randn(16, 1024, generator=torch.Generator().manual_seed(102))
    name = "test.projection"
    wrapper = FixedTritScaleLinear(latent, name=name, rotation=rotation)
    frozen = FrozenHardLayerFitLinear(latent, name=name, rotation=rotation)
    reconstructed = (
        wrapper.codes.reshape(3, -1, 128).float() * wrapper.scales()[..., None]
    ).reshape_as(wrapper.codes)
    assert torch.allclose(reconstructed.bfloat16(), frozen.hard_weight, atol=0.01, rtol=0.01)
    assert torch.allclose(wrapper(inputs.bfloat16()), frozen(inputs.bfloat16()), atol=0.25, rtol=0.02)
    initial_codes = wrapper.codes.clone()
    target = wrapper(inputs).detach() * 1.1
    before = torch.nn.functional.mse_loss(wrapper(inputs), target)
    optimizer = torch.optim.AdamW([wrapper.log_scales], lr=0.02, weight_decay=0)
    for _ in range(8):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(wrapper(inputs), target)
        loss.backward()
        optimizer.step()
    after = torch.nn.functional.mse_loss(wrapper(inputs), target)
    assert after < before
    assert torch.equal(wrapper.codes, initial_codes)
    assert bool(torch.isfinite(wrapper.scales()).all())
