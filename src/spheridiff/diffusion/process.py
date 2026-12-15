from dataclasses import dataclass

import torch

from spheridiff.sphere.transform import build_transform

from .covariance import IdentityCovariance
from .noise import CompleteNoise, GaussianNoise, SpectralNoise
from .schedule import RectifiedSchedule


class IdentityProjection:
    def __call__(self, clean):
        return clean


class BandLimitProjection:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, clean):
        return self.transform.to(clean.device).band_limit(clean)


def expand_levels(values, like):
    while values.ndim < like.ndim:
        values = values[..., None]
    return values


def independent_levels(batch, frames, device, generator=None):
    return torch.rand(batch, frames, device=device, generator=generator)


def shared_levels(batch, frames, device, generator=None):
    levels = torch.rand(batch, 1, device=device, generator=generator).expand(batch, frames).clone()
    forecast = torch.rand(batch, device=device, generator=generator) < 0.5
    levels[:, 0] = torch.where(forecast, torch.zeros_like(levels[:, 0]), levels[:, 0])
    return levels


LEVEL_SAMPLERS = {"independent": independent_levels, "shared": shared_levels}


@dataclass
class DiffusionProcess:
    schedule: RectifiedSchedule
    noise: object
    projection: object
    levels: str = "independent"
    guidance: str = "noise"

    def sample_levels(self, batch, frames, device, generator=None):
        return LEVEL_SAMPLERS[self.levels](batch, frames, device, generator)

    def guidance_covariance(self, device):
        if self.guidance == "identity":
            return IdentityCovariance()
        return self.noise.covariance(device)

    def coefficients(self, levels, like):
        alpha, sigma = self.schedule(levels)
        return expand_levels(alpha, like), expand_levels(sigma, like)

    def corrupt(self, clean, levels, generator=None):
        target = self.projection(clean)
        noise = self.noise.sample(clean.shape, clean.device, generator)
        alpha, sigma = self.coefficients(levels, clean)
        return alpha * target + sigma * noise, target


NOISE_SOURCES = {"spectral": SpectralNoise, "complete": CompleteNoise}
GUIDANCE_COVARIANCES = ("noise", "identity")


def build_process(noise, projection, grid, sphere=None, levels="independent", guidance="noise"):
    needs_transform = noise in NOISE_SOURCES or projection == "band_limit"
    transform = build_transform(grid, sphere) if needs_transform else None
    noise_source = NOISE_SOURCES[noise](transform) if noise in NOISE_SOURCES else GaussianNoise()
    projector = IdentityProjection() if projection == "identity" else BandLimitProjection(transform)
    if levels not in LEVEL_SAMPLERS:
        raise ValueError(f"unknown level sampling '{levels}', choose from {tuple(LEVEL_SAMPLERS)}")
    if guidance not in GUIDANCE_COVARIANCES:
        raise ValueError(f"unknown guidance covariance '{guidance}', choose from {GUIDANCE_COVARIANCES}")
    return DiffusionProcess(RectifiedSchedule(), noise_source, projector, levels, guidance)
