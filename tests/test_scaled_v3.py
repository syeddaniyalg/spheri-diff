import numpy as np
import torch

from helpers import make_grid
from spheridiff.finetune.transfer import apply_adaptation, transfer_weights
from spheridiff.grid.grid import GridSpec
from spheridiff.models.context import ModelContext
from spheridiff.models.registry import build_model, count_parameters
from spheridiff.models.spec import load_model_spec
from spheridiff.models.spheridiff.levels import global_grids
from spheridiff.models.spheridiff.local import BASIS_FUNCTIONS, kernel_matrix
from spheridiff.models.spheridiff.scaled import LocalMixing
from spheridiff.models.spheridiff.scaled_v3 import KernelMixing, cross_kernel

SMALL_V3 = {"base_width": 8, "levels": 3, "heads": 4, "channel_knots": 4, "embedding_dim": 16}
SMALL_PATCH = GridSpec(10.0 + 3.0 * np.arange(8), 40.0 + 3.0 * np.arange(16))
SMALL_REGIONAL = {"kind": "slepian", "method": "kernel", "bandlimit": 24}
PATCH = GridSpec(18.0 + 1.5 * np.arange(16), 58.5 + 1.5 * np.arange(16))
SPACING = 180.0 / 31


def small_model(height=16, width=32, bandlimit=15):
    sphere = {"bandlimit": bandlimit, "analysis": "least_squares"}
    return build_model("spheridiff_scaled_v3", SMALL_V3, ModelContext(6, 3, 5, make_grid(height, width), sphere))


def test_the_cross_kernel_on_one_grid_is_the_local_kernel():
    grid = make_grid(8, 16)
    assert np.allclose(cross_kernel(grid, grid, SPACING, False).reshape(-1, 128), kernel_matrix(grid, False))


def test_kernel_mixing_on_one_grid_equals_the_local_stage():
    torch.manual_seed(0)
    grid, width = make_grid(8, 16), 4
    reference = LocalMixing(grid, width)
    mixing = KernelMixing(cross_kernel(grid, grid, SPACING, False), grid, grid, width, width)
    mixing.mix.weight.data.normal_()
    reference.mix.weight.data.copy_(mixing.mix.weight.data)
    values = torch.randn(128, 2, 5, width)
    assert torch.allclose(reference(values), mixing(reference.norm(values)), atol=1e-5)


def test_the_two_path_pooling_keeps_every_physical_degree_of_freedom():
    model = small_model(32, 64, 31)
    fine, coarse = global_grids(make_grid(32, 64), 3)[:2]
    strided = cross_kernel(coarse, fine, SPACING, False).reshape(BASIS_FUNCTIONS * 512, 2048)
    truncation = model.pools[0].truncation.weight_full.numpy()
    distinct_points = 2048 - 2 * (64 - 1)
    assert np.linalg.matrix_rank(np.concatenate([truncation, strided])) == distinct_points


def test_the_model_keeps_the_shape_and_starts_at_zero():
    model = small_model()
    model.set_frame_levels(torch.rand(2, 5))
    output = model(torch.randn(2, 5, 6, 16, 32), torch.randn(2, 5, 3, 16, 32))
    assert output.shape == (2, 5, 6, 16, 32) and torch.count_nonzero(output) == 0


def test_every_parameter_receives_a_gradient_after_one_update():
    model = small_model()
    for parameter in model.parameters():
        parameter.data.normal_(0.0, 0.05)
    model.set_frame_levels(torch.rand(2, 5))
    model(torch.randn(2, 5, 6, 16, 32), torch.randn(2, 5, 3, 16, 32)).square().sum().backward()
    silent = [name for name, parameter in model.named_parameters() if parameter.grad is None or not parameter.grad.any()]
    assert silent == []


def test_fine_tuning_transfers_and_trains_two_new_knots_per_level():
    torch.manual_seed(0)
    pretrained = small_model(8, 16, 7)
    for parameter in pretrained.parameters():
        parameter.data.normal_(0.0, 0.05)
    architecture = dict(SMALL_V3, pretrained_degrees=[7, 3, 1], new_knots=2)
    regional = build_model("spheridiff_scaled_v3", architecture, ModelContext(6, 3, 5, SMALL_PATCH, SMALL_REGIONAL))
    transfer_weights(regional, pretrained.state_dict())
    regional = apply_adaptation(regional, "delta_and_pointwise")
    stage = regional.up[0].spectral.spectral
    assert stage.isotropic_new.shape[0] == 2 and stage.isotropic_new.requires_grad
    assert not stage.isotropic.requires_grad and torch.equal(stage.isotropic, pretrained.up[0].spectral.spectral.isotropic)
    regional.set_frame_levels(torch.rand(2, 5))
    output = regional(torch.randn(2, 5, 6, 8, 16), torch.randn(2, 5, 3, 8, 16))
    assert torch.isfinite(output).all()


def test_the_configured_models_match_the_planned_sizes():
    spec = load_model_spec("spheridiff_scaled_v3")
    model = build_model(spec.name, spec.architecture, ModelContext(25, 10, 5, make_grid(32, 64), spec.sphere))
    assert count_parameters(model) == 2_757_529
    spec = load_model_spec("spheridiff_scaled_v3_regional")
    model = build_model(spec.name, spec.architecture, ModelContext(25, 10, 5, PATCH, spec.sphere))
    assert count_parameters(apply_adaptation(model, "delta_and_pointwise")) == 1_694_419
