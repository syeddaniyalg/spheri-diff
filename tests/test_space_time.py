import numpy as np
import pytest
import torch

from helpers import make_grid
from spheridiff.finetune.transfer import apply_adaptation, transfer_weights
from spheridiff.grid.grid import GridSpec
from spheridiff.models.context import ModelContext
from spheridiff.models.registry import build_model, count_parameters
from spheridiff.models.spec import load_model_spec
from spheridiff.models.spheridiff.spacetime import LAGS, SlepianSpaceTimeTerm, SpaceTimeTerm, pair_gates, source_trust
from spheridiff.models.spheridiff.spectral import hat_basis, knot_positions, partner_index, signed_orders
from spheridiff.sphere.harmonics import real_harmonics
from spheridiff.sphere.slepian import KernelSlepianTransform

SMALL_PATCH = GridSpec(10.0 + 3.0 * np.arange(8), 40.0 + 3.0 * np.arange(16))
SMALL_GLOBAL = {"bandlimit": 7, "analysis": "least_squares"}
SMALL_REGIONAL = {"kind": "slepian", "method": "kernel", "bandlimit": 24}
SMALL_SPACE_TIME = {
    "base_width": 8,
    "levels": 3,
    "heads": 4,
    "spectral_precision": "fp32",
    "channel_knots": 4,
    "space_time_mixing": True,
    "noise_conditioning": True,
}


def test_the_rotation_moves_the_field_east_by_the_learned_shift():
    term = SpaceTimeTerm(8, 1, 8)
    shift = 17.0
    term.speed.data[:] = np.radians(shift)
    coefficients = torch.randn(64, 1, dtype=torch.float64)
    rotated = term.rotate(coefficients.float(), 1).detach().double()
    latitudes, longitudes = np.array([-50.0, 0.0, 35.0]), np.arange(12) * 30.0
    moved = real_harmonics(latitudes, longitudes, 8) @ rotated.numpy()
    expected = real_harmonics(latitudes, longitudes - shift, 8) @ coefficients.numpy()
    assert np.allclose(moved, expected, atol=1e-5)


def test_the_rotation_leaves_order_zero_unchanged():
    term = SpaceTimeTerm(8, 1, 8)
    term.speed.data[:] = 0.7
    coefficients = torch.randn(64, 1)
    zero_order = torch.tensor(signed_orders(8) == 0)
    assert torch.allclose(term.rotate(coefficients, 3)[zero_order], coefficients[zero_order])


def test_the_gate_trusts_clean_frames_and_ignores_pure_noise():
    trust = source_trust(torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(trust, torch.tensor([1.0, 0.5, 1e-6]), atol=1e-6)
    gates = pair_gates(torch.tensor([[0.0, 1.0]]), torch.zeros(3, 2))
    assert torch.allclose(gates[0, 0, 0], torch.full((2,), 0.5)) and gates[0, 0, 1].max() < 1e-5


@pytest.mark.parametrize("base, expected", [("channel", 2462745), ("gradient", 1863193)])
def test_each_variant_has_the_planned_size_and_starts_as_its_base(base, expected):
    torch.manual_seed(0)
    context = lambda spec: ModelContext(25, 10, 5, make_grid(32, 64), spec.sphere)
    base_spec, variant_spec = load_model_spec(f"spheridiff_pooled3_{base}"), load_model_spec(f"spheridiff_pooled3_{base}_st")
    reference, variant = build_model(base_spec.name, base_spec.architecture, context(base_spec)), build_model(
        variant_spec.name, variant_spec.architecture, context(variant_spec)
    )
    assert count_parameters(variant) == expected
    for model in (reference, variant):
        model.set_half_precision(False)
    for parameter in reference.parameters():
        if torch.count_nonzero(parameter) == 0:
            parameter.data.normal_(0.0, 0.05)
    variant.load_state_dict(reference.state_dict(), strict=False)
    levels = torch.tensor([[0.0, 0.3, 0.5, 0.8, 1.0]])
    reference.set_frame_levels(levels)
    variant.set_frame_levels(levels)
    noisy, auxiliary = torch.randn(1, 5, 25, 32, 64), torch.randn(1, 5, 10, 32, 64)
    output = variant(noisy, auxiliary)
    assert torch.allclose(output, reference(noisy, auxiliary), atol=1e-5)
    output.square().mean().backward()
    assert variant.down[0].spectral.space_time.coupling.grad.abs().sum() > 0


def test_the_space_time_term_needs_the_frame_levels():
    model = build_model("spheridiff_pooled", SMALL_SPACE_TIME, ModelContext(6, 3, 5, make_grid(8, 16), SMALL_GLOBAL))
    with pytest.raises(ValueError):
        model(torch.randn(1, 5, 6, 8, 16), torch.randn(1, 5, 3, 8, 16))


def test_the_restricted_operators_match_a_dense_lift_rotate_and_project():
    transform = KernelSlepianTransform(SMALL_PATCH, 20)
    term = SlepianSpaceTimeTerm(transform, 2, 4, 8)
    torch.manual_seed(3)
    term.coupling.data.normal_()
    term.speed.data.normal_(0.0, 0.3)
    operators = term.restricted().double().numpy()
    lift = transform.harmonic_basis(64).double().numpy()
    basis = hat_basis(knot_positions(8, 4), 8)
    degrees = np.floor(np.sqrt(np.arange(64))).astype(int)
    orders, partner = signed_orders(8), partner_index(8)
    for index, lag in enumerate(LAGS):
        for channel in range(2):
            coupling = (basis @ term.coupling[index, :, channel].double().numpy())[degrees]
            angles = orders * (basis @ term.speed[:, channel].double().numpy())[degrees] * lag
            rotation = np.diag(coupling * np.cos(angles))
            rotation[np.arange(64), partner] -= coupling * np.sin(angles)
            assert np.allclose(operators[index, channel], lift.T @ rotation @ lift, atol=1e-5)


def test_transfer_freezes_the_space_time_term_and_starts_its_update_neutral():
    torch.manual_seed(1)
    pretrained = build_model("spheridiff_pooled", SMALL_SPACE_TIME, ModelContext(6, 3, 5, make_grid(8, 16), SMALL_GLOBAL))
    for parameter in pretrained.parameters():
        parameter.data.normal_(0.0, 0.05)
    architecture = {**SMALL_SPACE_TIME, "pretrained_degrees": [7, 3, 1]}
    regional = build_model("spheridiff_pooled", architecture, ModelContext(6, 3, 5, SMALL_PATCH, SMALL_REGIONAL))
    transfer_weights(regional, pretrained.state_dict())
    apply_adaptation(regional, "delta_and_pointwise")
    term, source = regional.down[0].spectral.space_time, pretrained.down[0].spectral.space_time
    for name in ("coupling", "speed", "gate"):
        assert torch.equal(getattr(term, name), getattr(source, name)) and not getattr(term, name).requires_grad
    assert torch.equal(term.eta, torch.ones(len(LAGS))) and term.eta.requires_grad
    assert torch.count_nonzero(term.delta) == 0 and term.delta.requires_grad
    regional.set_frame_levels(torch.tensor([[0.0, 0.2, 0.4, 0.6, 0.8]]))
    regional(torch.randn(1, 5, 6, 8, 16), torch.randn(1, 5, 3, 8, 16)).square().mean().backward()
    assert term.coupling.grad is None and term.delta.grad is not None
