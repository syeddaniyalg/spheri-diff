import numpy as np
import pytest
import torch

from helpers import make_grid
from spheridiff.finetune.transfer import apply_adaptation, transfer_weights
from spheridiff.grid.grid import GridSpec
from spheridiff.models.context import ModelContext
from spheridiff.models.registry import build_model, count_parameters
from spheridiff.models.spec import load_model_spec
from spheridiff.models.spheridiff.gradient import DegreeGradientMixing, SlepianDegreeGradientMixing
from spheridiff.models.spheridiff.spectral import DegreeChannelMixing
from spheridiff.sphere.harmonics import gradient_harmonics, real_harmonics
from spheridiff.sphere.legendre import legendre_with_slopes, normalised_legendre
from spheridiff.sphere.slepian import KernelSlepianTransform
from spheridiff.sphere.transform import SphericalTransform

SMALL_PATCH = GridSpec(10.0 + 3.0 * np.arange(8), 40.0 + 3.0 * np.arange(16))
SMALL_GLOBAL = {"bandlimit": 7, "analysis": "least_squares"}
SMALL_REGIONAL = {"kind": "slepian", "method": "kernel", "bandlimit": 24}
SMALL_GRADIENT = {
    "base_width": 8,
    "levels": 3,
    "heads": 4,
    "spectral_precision": "fp32",
    "channel_knots": 4,
    "gradient_mixing": True,
    "auxiliary_injection": True,
    "noise_conditioning": True,
    "spherical_convolution": True,
}
STEP = 1e-4


def central_difference(function, shift):
    return (function(shift) - function(-shift)) / (2.0 * np.radians(STEP))


def test_the_legendre_values_match_the_existing_recurrence():
    latitudes = np.radians(np.array([-90.0, -40.0, 0.0, 12.5, 90.0]))
    values = legendre_with_slopes(20, latitudes)[0]
    assert np.allclose(values, normalised_legendre(20, np.sin(latitudes)), atol=1e-12)


def test_the_gradient_tables_are_the_derivatives_of_the_harmonics():
    latitudes, longitudes = np.array([-61.0, -5.0, 0.0, 33.0, 80.0]), np.array([0.0, 47.0, 200.0])
    east, north = gradient_harmonics(latitudes, longitudes, 20)
    along = central_difference(lambda shift: real_harmonics(latitudes, longitudes + shift, 20), STEP)
    across = central_difference(lambda shift: real_harmonics(latitudes + shift, longitudes, 20), STEP)
    cosines = np.repeat(np.cos(np.radians(latitudes)), len(longitudes))[:, None]
    assert np.allclose(east, along / cosines, atol=1e-6)
    assert np.allclose(north, across, atol=1e-6)


def test_the_gradient_tables_are_finite_at_the_poles():
    east, north = gradient_harmonics(np.array([-90.0, 90.0]), np.arange(8) * 45.0, 16)
    assert np.isfinite(east).all() and np.isfinite(north).all()


def test_the_slepian_gradients_are_the_derivatives_of_the_slepian_functions():
    transform = KernelSlepianTransform(SMALL_PATCH, 20)
    latitudes, longitudes = np.array([14.0, 22.5]), np.array([45.0, 61.0])
    east, north = transform.gradients_at(latitudes, longitudes)
    along = central_difference(lambda shift: transform.functions_at(latitudes, longitudes + shift), STEP)
    across = central_difference(lambda shift: transform.functions_at(latitudes + shift, longitudes), STEP)
    cosines = np.repeat(np.cos(np.radians(latitudes)), len(longitudes))[:, None]
    assert np.allclose(east, along / cosines, atol=1e-5)
    assert np.allclose(north, across, atol=1e-5)


def test_without_gradients_the_stage_equals_isotropic_channel_mixing():
    transform = SphericalTransform(make_grid(8, 14), 7, "least_squares")
    gradient, channel = DegreeGradientMixing(transform, 3, 4), DegreeChannelMixing(transform, 3, 4)
    torch.manual_seed(0)
    gradient.isotropic.data.normal_()
    channel.isotropic.data.copy_(gradient.isotropic.data)
    values = torch.randn(2, 5, 112, 3)
    assert torch.allclose(gradient(values), channel(values), atol=1e-5)


def test_the_gradient_terms_follow_the_east_and_north_derivatives():
    transform = SphericalTransform(make_grid(8, 14), 7, "least_squares")
    stage = DegreeGradientMixing(transform, 1, 4)
    stage.east.data[:] = 1.0
    coefficients = torch.randn(49, 1)
    values = transform.synthesise_points(coefficients)
    east, _ = gradient_harmonics(transform.latitudes, transform.longitudes, 7)
    expected = torch.tensor(east, dtype=torch.float32) @ coefficients / 7.0
    assert torch.allclose(stage(values), expected, atol=1e-4)


def test_the_planned_model_has_the_planned_size_and_starts_like_channel_mixing():
    spec = load_model_spec("spheridiff_pooled3_gradient")
    model = build_model(spec.name, spec.architecture, ModelContext(25, 10, 5, make_grid(32, 64), spec.sphere))
    assert count_parameters(model) == 1816345
    stage = model.down[0].spectral
    assert torch.count_nonzero(stage.east) == 0 and torch.count_nonzero(stage.north) == 0
    assert torch.count_nonzero(model.down[0].mlp.context.weight) == 0
    regional = load_model_spec("spheridiff_pooled3_gradient_regional")
    assert regional.architecture["pretrained_degrees"] == [31, 15, 7] and regional.sphere["bandlimit"] == 120


def test_gradient_mixing_needs_channel_knots():
    architecture = {**SMALL_GRADIENT, "channel_knots": None}
    with pytest.raises(ValueError):
        build_model("spheridiff_pooled", architecture, ModelContext(6, 3, 5, make_grid(8, 16), SMALL_GLOBAL))


def test_regional_identity_weights_give_the_identity_on_slepian_coefficients():
    transform = KernelSlepianTransform(SMALL_PATCH, 20)
    stage = SlepianDegreeGradientMixing(transform, 2, 4, 8)
    stage.isotropic.data[:] = torch.eye(2)
    stage.isotropic_new.data[:] = torch.eye(2)
    coefficients = torch.randn(transform.coefficients, 2)
    assert torch.allclose(stage.mix(coefficients)[: transform.coefficients], coefficients, atol=1e-4)


def test_transfer_freezes_pretrained_parts_and_starts_new_parts_at_zero():
    torch.manual_seed(1)
    context = ModelContext(6, 3, 5, make_grid(8, 16), SMALL_GLOBAL)
    pretrained = build_model("spheridiff_pooled", SMALL_GRADIENT, context)
    for parameter in pretrained.parameters():
        parameter.data.normal_(0.0, 0.05)
    architecture = {**SMALL_GRADIENT, "pretrained_degrees": [7, 3, 1]}
    regional = build_model("spheridiff_pooled", architecture, ModelContext(6, 3, 5, SMALL_PATCH, SMALL_REGIONAL))
    transfer_weights(regional, pretrained.state_dict())
    apply_adaptation(regional, "delta_and_pointwise")
    stage, source = regional.down[0].spectral, pretrained.down[0].spectral
    for name in ("isotropic", "degree_gain", "filter", "east", "north"):
        assert torch.equal(getattr(stage, name), getattr(source, name)) and not getattr(stage, name).requires_grad
    for name in ("isotropic_new", "degree_gain_new", "filter_new", "delta"):
        assert torch.count_nonzero(getattr(stage, name)) == 0 and getattr(stage, name).requires_grad
    assert regional.down[0].mlp.context.weight.requires_grad
    regional(torch.randn(1, 5, 6, 8, 16), torch.randn(1, 5, 3, 8, 16)).square().mean().backward()
    assert stage.east.grad is None and stage.isotropic_new.grad is not None
