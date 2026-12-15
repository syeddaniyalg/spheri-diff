import numpy as np
import torch

from helpers import make_grid
from spheridiff.diffusion.covariance import IdentityCovariance
from spheridiff.diffusion.process import build_process, shared_levels
from spheridiff.models.context import ModelContext
from spheridiff.models.spheridiff.gaussian_prior import (
    GaussianPrior,
    KroneckerBlocks,
    MarkovBlocks,
    degree_table,
    markov_covariance,
    mode_groups,
    signed_orders,
)
from spheridiff.models.spheridiff.scaled_v3 import build_scaled_v3
from spheridiff.models.spheridiff.wiener import WienerSpherIDiff
from spheridiff.sphere.transform import SphericalTransform

FRAMES, CHANNELS, DEGREES, MARKOV_DEGREES = 3, 2, 5, 3
SMALL_NETWORK = {"base_width": 8, "levels": 3, "heads": 4, "channel_knots": 4, "embedding_dim": 16, "east_west": False}


def random_covariance(count, size, generator):
    factor = torch.randn(count, size, size, generator=generator, dtype=torch.float64)
    return factor @ factor.mT / size + 0.1 * torch.eye(size, dtype=torch.float64)


def random_markov(count, size, generator):
    state = random_covariance(count, size, generator)
    step = 0.5 * torch.randn(count, size, size, generator=generator, dtype=torch.float64) / size**0.5
    return state, step


def exact_mean(scaled, ratio, covariance):
    system = covariance[None] + torch.diag_embed(ratio)[:, None]
    solved = torch.linalg.solve(system, scaled[..., None])[..., 0]
    return torch.einsum("gnm,bgm->bgn", covariance, solved)


def test_the_pairs_join_each_order_with_its_partner():
    modes = DEGREES * DEGREES
    zonal, paired = mode_groups(modes)
    order = signed_orders(modes)
    assert len(zonal) == DEGREES and len(paired) == modes // 2 - DEGREES // 2
    assert np.all(order[paired[:, 0]] == -order[paired[:, 1]])
    assert np.all(np.floor(np.sqrt(paired[:, 0])) == np.floor(np.sqrt(paired[:, 1])))


def test_the_degree_table_lists_every_mode_above_the_cut_off_once():
    table = degree_table(DEGREES * DEGREES, MARKOV_DEGREES)
    modes = np.sort(table[table >= 0])
    assert np.array_equal(modes, np.arange(MARKOV_DEGREES**2, DEGREES**2))


def test_the_precomputed_solves_match_the_direct_posterior_mean():
    generator = torch.Generator().manual_seed(0)
    state, step = random_markov(4, 2 * CHANNELS, generator)
    blocks = MarkovBlocks(torch.zeros(4, 2, dtype=torch.long), state, step, FRAMES, CHANNELS, 1e-4).double()
    size = 2 * FRAMES * CHANNELS
    scaled = torch.randn(2, 4, size, generator=generator, dtype=torch.float64)
    frame = (torch.arange(size) // CHANNELS) % FRAMES
    for name, clean in [("shared", torch.zeros(size, dtype=torch.bool)), ("forecast", frame == 0)]:
        level_ratio = torch.tensor([0.3, 2.0], dtype=torch.float64)
        ratio = torch.where(clean, torch.tensor(1e-4, dtype=torch.float64), level_ratio[:, None])
        expected = exact_mean(scaled, ratio, blocks.covariance)
        assert torch.allclose(blocks.pattern_mean(scaled, level_ratio, name), expected, rtol=1e-4, atol=1e-5)
        assert torch.allclose(blocks.direct_mean(scaled, ratio), expected, rtol=1e-4, atol=1e-5)


def test_the_markov_covariance_follows_the_propagator():
    generator = torch.Generator().manual_seed(1)
    state, step = random_markov(1, CHANNELS, generator)
    covariance = markov_covariance(state, step, FRAMES, CHANNELS)[0]
    assert torch.allclose(covariance[CHANNELS : 2 * CHANNELS, :CHANNELS], step[0] @ state[0], atol=1e-6)


def test_the_kronecker_solves_match_the_dense_posterior_mean():
    generator = torch.Generator().manual_seed(2)
    time, channel = random_covariance(1, FRAMES, generator), random_covariance(1, CHANNELS, generator)
    blocks = KroneckerBlocks(torch.tensor([[0, 1, -1]]), time, channel, 1e-4).double()
    centred = torch.randn(3, 2, FRAMES * CHANNELS, generator=generator, dtype=torch.float64)
    alpha = torch.rand(3, FRAMES, generator=generator, dtype=torch.float64) + 0.2
    level_ratio = torch.tensor([0.3, 2.0, 0.7], dtype=torch.float64)
    ratio = torch.stack([level_ratio[0].expand(FRAMES), torch.cat([torch.tensor([1e-4]), level_ratio[1].expand(FRAMES - 1)]), torch.rand(FRAMES, generator=generator, dtype=torch.float64)])
    shared, forecast = torch.tensor([True, False, False]), torch.tensor([False, True, False])
    patterns = [("shared", shared, level_ratio), ("forecast", forecast, level_ratio)]
    covariance = torch.kron(time[0], channel[0])
    scaled = centred / alpha.repeat_interleave(CHANNELS, 1)[:, None]
    expected = exact_mean(scaled, ratio.repeat_interleave(CHANNELS, 1), covariance[None])
    assert torch.allclose(blocks(centred, alpha, ratio, patterns, True), expected, rtol=1e-4, atol=1e-5)


def test_training_validation_and_sampling_levels_never_need_the_direct_solve():
    generator = torch.Generator().manual_seed(6)
    grid = make_grid(16, 32)
    prior = GaussianPrior(synthetic_arrays(grid, generator), SphericalTransform(grid, DEGREES, "least_squares"), FRAMES, CHANNELS)
    forecast = torch.full((4, FRAMES), 0.6)
    forecast[:, 0] = 0.0
    for levels in [shared_levels(64, FRAMES, "cpu", generator), torch.full((4, FRAMES), 0.3), forecast]:
        _, ratio = prior.frame_terms(levels)
        patterns = prior.patterns(levels, ratio)
        assert torch.all(patterns[0][1] | patterns[1][1])


def synthetic_arrays(grid, generator):
    modes, size = DEGREES * DEGREES, FRAMES * CHANNELS
    zonal, paired = mode_groups(modes, MARKOV_DEGREES)
    table = degree_table(modes, MARKOV_DEGREES)
    arrays = {"mean": torch.randn(modes, size, generator=generator) * 0.1}
    for name, index in [("zonal", zonal), ("paired", paired)]:
        state, step = random_markov(len(index), index.shape[1] * CHANNELS, generator)
        arrays.update({f"{name}_index": torch.as_tensor(index), f"{name}_state": state, f"{name}_step": step})
    arrays["kron_index"] = torch.as_tensor(table)
    arrays["kron_time"] = random_covariance(len(table), FRAMES, generator)
    arrays["kron_channel"] = random_covariance(len(table), CHANNELS, generator)
    arrays["residual_mean"] = torch.zeros(CHANNELS, grid.height * grid.width)
    arrays["residual_variance"] = torch.full((CHANNELS, grid.height * grid.width), 0.01)
    return {name: value.numpy() for name, value in arrays.items()}


def test_the_model_starts_as_its_gaussian_prior():
    generator = torch.Generator().manual_seed(3)
    grid = make_grid(16, 32)
    transform = SphericalTransform(grid, DEGREES, "least_squares")
    prior = GaussianPrior(synthetic_arrays(grid, generator), transform, FRAMES, CHANNELS)
    sphere = {"bandlimit": 15, "analysis": "least_squares"}
    network = build_scaled_v3(SMALL_NETWORK, ModelContext(CHANNELS, 2 + CHANNELS, FRAMES, grid, sphere))
    model = WienerSpherIDiff(prior, network)
    noisy = torch.randn(4, FRAMES, CHANNELS, 16, 32, generator=generator)
    levels = shared_levels(4, FRAMES, "cpu", generator)
    model.set_frame_levels(levels)
    output = model(noisy, torch.randn(4, FRAMES, 2, 16, 32, generator=generator))
    assert output.shape == noisy.shape and torch.equal(output, prior(noisy, levels))


def test_any_level_pattern_gives_the_same_estimate_as_the_direct_solve():
    generator = torch.Generator().manual_seed(4)
    grid = make_grid(16, 32)
    prior = GaussianPrior(synthetic_arrays(grid, generator), SphericalTransform(grid, DEGREES, "least_squares"), FRAMES, CHANNELS)
    noisy = torch.randn(2, FRAMES, CHANNELS, 16, 32, generator=generator)
    forecast = torch.tensor([[0.0, 0.4, 0.4], [0.0, 0.7, 0.7]])
    nearly = forecast + torch.tensor([[1e-7, 0.0, 0.0]])
    assert torch.allclose(prior(noisy, forecast), prior(noisy, nearly), atol=1e-3)


def test_shared_levels_only_give_the_two_sampler_patterns():
    levels = shared_levels(256, FRAMES, "cpu", torch.Generator().manual_seed(5))
    noisy = levels[:, 1:]
    assert torch.all(noisy == noisy[:, :1])
    shared = levels[:, 0] == levels[:, 1]
    assert torch.all(shared | (levels[:, 0] == 0.0)) and 0 < int(shared.sum()) < 256


def test_the_guidance_covariance_can_be_set_to_the_identity():
    grid = make_grid(16, 32)
    sphere = {"bandlimit": DEGREES, "analysis": "least_squares"}
    identity = build_process("complete", "identity", grid, sphere, "shared", "identity")
    default = build_process("complete", "identity", grid, sphere)
    assert isinstance(identity.guidance_covariance("cpu"), IdentityCovariance)
    assert not isinstance(default.guidance_covariance("cpu"), IdentityCovariance)


def test_the_forward_pass_uses_no_matrix_factorisation_for_the_sampler_patterns(monkeypatch):
    generator = torch.Generator().manual_seed(7)
    grid = make_grid(16, 32)
    prior = GaussianPrior(synthetic_arrays(grid, generator), SphericalTransform(grid, DEGREES, "least_squares"), FRAMES, CHANNELS)

    def refuse(*arguments, **settings):
        raise AssertionError("a matrix factorisation ran in the forward pass")

    for name in ("cholesky", "eigh", "inv", "solve", "solve_triangular"):
        monkeypatch.setattr(torch.linalg, name, refuse)
    monkeypatch.setattr(torch, "cholesky_solve", refuse)
    noisy = torch.randn(64, FRAMES, CHANNELS, 16, 32, generator=generator)
    assert prior(noisy, shared_levels(64, FRAMES, "cpu", generator)).shape == noisy.shape
