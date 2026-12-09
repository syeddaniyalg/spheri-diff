import numpy as np
import pytest
import torch

from helpers import make_grid
from spheridiff.models.context import ModelContext
from spheridiff.models.layers.norm import RMSNorm
from spheridiff.models.registry import build_model, count_parameters
from spheridiff.models.spec import load_model_spec
from spheridiff.models.spheridiff.local import BASIS_FUNCTIONS, LocalStage
from spheridiff.finetune.transfer import apply_adaptation, transfer_weights
from spheridiff.grid.grid import GridSpec
from spheridiff.models.spheridiff.scaled import GlobalSpectral, HalfNorm, LocalMixing, SpaceTimeAttention, local_kernel
from spheridiff.sphere.transform import SphericalTransform

SMALL_GLOBAL = {"bandlimit": 7, "analysis": "least_squares"}
SMALL_SCALED = {"base_width": 8, "levels": 3, "heads": 4, "channel_knots": 4, "embedding_dim": 16}
SMALL_PATCH = GridSpec(10.0 + 3.0 * np.arange(8), 40.0 + 3.0 * np.arange(16))
SMALL_REGIONAL = {"kind": "slepian", "method": "kernel", "bandlimit": 24}
PATCH = GridSpec(18.0 + 1.5 * np.arange(16), 58.5 + 1.5 * np.arange(16))


def small_model(height=8, width=16, bandlimit=7):
    sphere = dict(SMALL_GLOBAL, bandlimit=bandlimit)
    return build_model("spheridiff_scaled", SMALL_SCALED, ModelContext(6, 3, 5, make_grid(height, width), sphere))


def to_points(values):
    return values.permute(2, 0, 1, 3)


def from_points(values):
    return values.permute(1, 2, 0, 3)


def test_the_model_keeps_the_shape_and_starts_at_zero():
    model = small_model()
    noisy, auxiliary = torch.randn(2, 5, 6, 8, 16), torch.randn(2, 5, 3, 8, 16)
    model.set_frame_levels(torch.rand(2, 5))
    output = model(noisy, auxiliary)
    assert output.shape == noisy.shape and torch.count_nonzero(output) == 0


def test_every_parameter_receives_a_gradient_after_one_update():
    model = small_model(16, 32, 15)
    for parameter in model.parameters():
        parameter.data.normal_(0.0, 0.05)
    model.set_frame_levels(torch.rand(2, 5))
    model(torch.randn(2, 5, 6, 16, 32), torch.randn(2, 5, 3, 16, 32)).square().sum().backward()
    silent = [name for name, parameter in model.named_parameters() if parameter.grad is None or not parameter.grad.any()]
    assert silent == []


def test_the_half_norm_equals_the_reference_norm():
    values = torch.randn(3, 2, 5, 8)
    assert torch.allclose(HalfNorm(8)(values), RMSNorm(8)(values), atol=1e-6)


def test_local_mixing_equals_the_spherical_convolution():
    torch.manual_seed(0)
    grid, width = make_grid(8, 16), 4
    reference, mixing = LocalStage(grid, width), LocalMixing(grid, width)
    weight = torch.randn(width, width, BASIS_FUNCTIONS)
    reference.convolution.weight.data.copy_(weight)
    mixing.mix.weight.data.copy_(weight.permute(0, 2, 1).reshape(width, BASIS_FUNCTIONS * width))
    values = torch.randn(2, 5, 128, width)
    assert torch.allclose(reference(values), from_points(mixing(to_points(values))), atol=1e-5)


@pytest.mark.parametrize("height, width, degrees", [(16, 32, 15), (32, 64, 31)])
def test_the_global_spectral_stage_equals_channel_mixing(height, width, degrees):
    torch.manual_seed(0)
    spectral = GlobalSpectral(SphericalTransform(make_grid(height, width), degrees, "least_squares"), 4, 4)
    for parameter in spectral.parameters():
        parameter.data.normal_()
    values = torch.randn(2, 5, height * width, 4)
    reference = spectral.spectral(values)
    assert torch.allclose(reference, from_points(spectral(to_points(values))), atol=1e-4 * reference.abs().max().item())


def test_space_time_attention_weights_points_by_area():
    attention = SpaceTimeAttention(8, 2, 1, np.array([1.0, 3.0]))
    assert torch.allclose(attention.bias, torch.log(torch.tensor([0.5, 1.5])))


def test_the_configured_model_matches_the_planned_size():
    spec = load_model_spec("spheridiff_scaled")
    model = build_model(spec.name, spec.architecture, ModelContext(25, 10, 5, make_grid(32, 64), spec.sphere))
    assert count_parameters(model) == 2_602_585


def small_regional_pair():
    torch.manual_seed(0)
    pretrained = small_model()
    for parameter in pretrained.parameters():
        parameter.data.normal_(0.0, 0.05)
    architecture = dict(SMALL_SCALED, pretrained_degrees=[7, 3, 1])
    regional = build_model("spheridiff_scaled", architecture, ModelContext(6, 3, 5, SMALL_PATCH, SMALL_REGIONAL))
    transfer_weights(regional, pretrained.state_dict())
    return pretrained, apply_adaptation(regional, "slepian_and_pointwise")


def test_the_local_kernel_is_renormalised_at_patch_edges():
    kernel = local_kernel(PATCH, regional=True)
    assert np.allclose(kernel[0].sum(axis=1), 1.0) and np.allclose(kernel[1].sum(axis=1), 1.0)


def test_fine_tuning_trains_only_slepian_updates_and_pointwise_layers():
    pretrained, regional = small_regional_pair()
    trainable = [name for name, parameter in regional.named_parameters() if parameter.requires_grad]
    frozen = [name for name, parameter in regional.named_parameters() if not parameter.requires_grad]
    assert any(name.endswith("spectral.delta") for name in trainable)
    assert not any(".local." in name or name.endswith("_new") for name in trainable)
    assert any(name.endswith("spectral.isotropic") for name in frozen)
    assert torch.equal(regional.down[0].local.mix.weight, pretrained.down[0].local.mix.weight)


def test_the_transferred_regional_model_runs_and_learns():
    _, regional = small_regional_pair()
    regional.set_frame_levels(torch.rand(2, 5))
    output = regional(torch.randn(2, 5, 6, 8, 16), torch.randn(2, 5, 3, 8, 16))
    assert output.shape == (2, 5, 6, 8, 16) and torch.isfinite(output).all()
    output.square().sum().backward()
    assert regional.down[0].spectral.spectral.spectral.delta.grad.any()


def test_the_configured_fine_tuning_trains_the_planned_parameters():
    spec = load_model_spec("spheridiff_scaled_regional")
    model = build_model(spec.name, spec.architecture, ModelContext(25, 10, 5, PATCH, spec.sphere))
    model = apply_adaptation(model, "slepian_and_pointwise")
    assert count_parameters(model) == 1_062_068
