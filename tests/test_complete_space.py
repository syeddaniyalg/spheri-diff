import numpy as np
import torch

from helpers import make_grid
from spheridiff.diffusion.noise import CompleteNoise
from spheridiff.diffusion.process import build_process
from spheridiff.diffusion.sampler import ddim_sample
from spheridiff.models.spec import load_model_spec
from spheridiff.sphere.quadrature import sphere_quadrature
from spheridiff.sphere.transform import SphericalTransform


def small_transform():
    return SphericalTransform(make_grid(8, 16), 7, "least_squares")


def projector(transform):
    return (transform.analysis @ transform.synthesis).double().numpy().T


def test_the_projector_is_idempotent_and_self_adjoint_under_the_quadrature_weights():
    grid = make_grid(32, 64)
    transform = SphericalTransform(grid, 31, "least_squares")
    matrix = projector(transform)
    weights = np.diag(sphere_quadrature(grid))
    assert np.allclose(matrix @ matrix, matrix, atol=1e-5)
    assert np.allclose(matrix.T @ weights, weights @ matrix, atol=1e-5)


def test_the_noise_has_the_grid_noise_variance_per_mode_and_unit_variance_per_point():
    grid = make_grid(32, 64)
    transform = SphericalTransform(grid, 31, "least_squares")
    noise = CompleteNoise(transform).sample((3000, 32, 64), "cpu", torch.Generator().manual_seed(0))
    modes = transform.analyse(noise).var(dim=0).mean()
    assert abs(float(modes) / transform.mode_variance() - 1.0) < 0.03
    white = transform.analyse(torch.randn(3000, 32, 64, generator=torch.Generator().manual_seed(1))).var(dim=0).mean()
    assert abs(float(white) / transform.mode_variance() - 1.0) < 0.03
    area = torch.tensor(grid.area_weights)
    assert abs(float((noise**2 * area).mean()) - 1.0) < 0.03


def test_the_above_band_noise_has_no_in_band_part():
    transform = small_transform()
    generator = torch.Generator().manual_seed(2)
    grid_noise = torch.randn(10, 8, 16, generator=generator)
    remainder = grid_noise - transform.band_limit(grid_noise)
    assert torch.allclose(transform.analyse(remainder), torch.zeros(10, 49), atol=1e-4)


def test_the_covariance_matches_the_monte_carlo_covariance_of_the_noise():
    transform = small_transform()
    noise = CompleteNoise(transform)
    samples = noise.sample((200000, 8, 16), "cpu", torch.Generator().manual_seed(3)).flatten(-2).double()
    vectors = torch.randn(3, 8, 16, generator=torch.Generator().manual_seed(4))
    exact = noise.covariance("cpu").apply(vectors).flatten(-2).double()
    estimate = (samples.T @ (samples @ vectors.flatten(-2).double().T)).T / samples.shape[0]
    assert torch.allclose(estimate, exact, atol=0.03 * float(exact.abs().max()))


def test_a_perfect_denoiser_returns_the_data_up_to_the_last_noise_level():
    process = build_process("complete", "identity", make_grid(8, 16), {"bandlimit": 7, "analysis": "least_squares"})
    clean = torch.randn(2, 5, 3, 8, 16, generator=torch.Generator().manual_seed(5))
    result = ddim_sample(lambda noisy, auxiliary, level: clean, process, torch.zeros(2, 5, 1, 8, 16), 3, 10)
    _, sigma = process.schedule(torch.tensor(0.0))
    assert float((result - clean).pow(2).mean().sqrt()) < 2.0 * float(sigma)
    assert not torch.allclose(transform_residual(process, clean), torch.zeros_like(clean))


def transform_residual(process, field):
    return field - process.noise.transform.band_limit(field)


def test_the_complete_variant_changes_only_the_diffusion_settings():
    base, complete = load_model_spec("spheridiff_pooled3_channel"), load_model_spec("spheridiff_pooled3_channel_complete")
    assert complete.architecture == base.architecture and complete.sphere == base.sphere
    assert (complete.noise, complete.projection) == ("complete", "identity")
    regional = load_model_spec("spheridiff_pooled3_channel_complete_regional")
    assert (regional.noise, regional.projection) == ("complete", "identity")
