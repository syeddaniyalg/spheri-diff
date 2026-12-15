import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from spheridiff.models.layers.init import zeroed

from .levels import LevelPlan, global_grids, regional_grids
from .local import BASIS_FUNCTIONS, basis_values, continuous_norms, grid_points, local_frames, point_weights, unit_vectors
from .pooled import SPECTRAL_PRECISIONS
from .scaled import FrameAttention, GlobalSpectral, HalfNorm, Matrix, PointMlp, RegionalSpectral, SpaceTimeAttention, edge_renormalised


FRAME_ATTENTION = ("none", "up", "both")


@dataclass(frozen=True)
class ScaledV3Config:
    base_width: int = 64
    levels: int = 3
    heads: int = 4
    channel_knots: int = 8
    mlp_ratio: int = 2
    embedding_dim: int = 64
    spectral_precision: str = "fp16"
    pretrained_degrees: tuple = None
    new_knots: int = None
    frame_attention: str = "up"
    east_west: bool = True
    level_widths: tuple = None

    @property
    def widths(self):
        if self.level_widths is not None:
            return list(self.level_widths)
        return [self.base_width * 2**level for level in range(self.levels)]

    def pretrained_degree(self, level):
        return None if self.pretrained_degrees is None else self.pretrained_degrees[level]

    def __post_init__(self):
        if self.frame_attention not in FRAME_ATTENTION:
            raise ValueError(f"frame_attention must be one of {FRAME_ATTENTION}")
        if self.levels != 3:
            raise ValueError("the v3 model has a fine, a middle and a coarse level")
        if self.spectral_precision not in SPECTRAL_PRECISIONS:
            raise ValueError(f"unknown spectral precision '{self.spectral_precision}', choose from {SPECTRAL_PRECISIONS}")
        if self.pretrained_degrees is not None and len(self.pretrained_degrees) != self.levels:
            raise ValueError("give one pretrained band limit per level")
        if self.level_widths is not None and len(self.level_widths) != self.levels:
            raise ValueError("give one width per level")


def cross_geometry(target_grid, source_grid):
    target_latitudes, target_longitudes = grid_points(target_grid)
    targets = unit_vectors(target_latitudes, target_longitudes)
    sources = unit_vectors(*grid_points(source_grid))
    east, north = local_frames(target_latitudes, target_longitudes)
    cosines = np.clip(targets @ sources.T, -1.0, 1.0)
    tangent = sources[None, :, :] - cosines[:, :, None] * targets[:, None, :]
    directions = np.arctan2(np.einsum("ojc,oc->oj", tangent, east), np.einsum("ojc,oc->oj", tangent, north))
    return np.arccos(cosines), directions


def cross_kernel(target_grid, source_grid, spacing_degrees, regional):
    spacing = math.radians(spacing_degrees)
    distance, direction = cross_geometry(target_grid, source_grid)
    values = basis_values(distance, direction, spacing) / continuous_norms(spacing)[:, None, None]
    values = values * point_weights(source_grid, regional)[None, None, :]
    return edge_renormalised(values) if regional else values


def row_window(active):
    first = np.argmax(active, axis=1)
    last = active.shape[1] - 1 - np.argmax(active[:, ::-1], axis=1)
    count = int((last - first + 1).max())
    start = np.clip(first, 0, active.shape[1] - count)
    return start[:, None] + np.arange(count)[None, :]


def banded(kernel, target_grid, source_grid):
    rows, columns = target_grid.height, target_grid.width
    shaped = kernel.reshape(BASIS_FUNCTIONS, rows, columns, source_grid.height, source_grid.width)
    window = row_window(np.abs(shaped).sum(axis=(0, 2, 4)) > 0)
    band = np.stack([shaped[:, row][:, :, window[row]].transpose(1, 0, 2, 3) for row in range(rows)])
    return band.reshape(rows, columns * BASIS_FUNCTIONS, -1), window


class KernelMixing(nn.Module):
    def __init__(self, kernel, target_grid, source_grid, in_width, out_width):
        super().__init__()
        band, window = banded(kernel, target_grid, source_grid)
        band = torch.tensor(band, dtype=torch.float32)
        self.register_buffer("band_full", band, persistent=False)
        self.register_buffer("band_half", band.half(), persistent=False)
        self.register_buffer("window", torch.tensor(window), persistent=False)
        self.target_rows, self.source_shape = target_grid.height, (source_grid.height, source_grid.width)
        self.mix = zeroed(nn.Linear(BASIS_FUNCTIONS * in_width, out_width, bias=False))

    def band(self, dtype):
        return self.band_half if dtype == torch.float16 else self.band_full.to(dtype)

    def forward(self, values):
        _, batch, frames, width = values.shape
        rows = values.reshape(*self.source_shape, -1)[self.window]
        gathered = torch.bmm(self.band(values.dtype), rows.view(self.target_rows, -1, rows.shape[-1]))
        shaped = gathered.view(-1, BASIS_FUNCTIONS, batch, frames, width).permute(0, 2, 3, 1, 4)
        return self.mix(shaped.reshape(shaped.shape[0], batch, frames, BASIS_FUNCTIONS * width))


class Pool(nn.Module):
    def __init__(self, truncation, strided, in_width, out_width):
        super().__init__()
        self.truncation = truncation
        self.widen = nn.Linear(in_width, out_width)
        self.strided = strided

    def forward(self, values):
        return self.widen(self.truncation(values)) + self.strided(values)


class Unpool(nn.Module):
    def __init__(self, synthesis, strided, in_width, out_width):
        super().__init__()
        self.narrow = nn.Linear(in_width, out_width)
        self.synthesis = synthesis
        self.strided = strided

    def forward(self, values):
        return self.synthesis(self.narrow(values)) + self.strided(values)


def spectral_output(spectral, normed, full_precision):
    if not full_precision:
        return spectral(normed)
    with torch.autocast(device_type=normed.device.type, enabled=False):
        return spectral(normed.float()).to(normed.dtype)


class LevelBlock(nn.Module):
    def __init__(self, spectral, mlp, width, full_precision, local=None, attention=None):
        super().__init__()
        self.norm = HalfNorm(width)
        self.spectral = spectral
        self.local = local
        self.mlp = mlp
        self.attention = attention
        self.full_precision = full_precision

    def forward(self, values, embedding):
        normed = self.norm(values)
        update = spectral_output(self.spectral, normed, self.full_precision)
        if self.local is not None:
            update = update + self.local(normed)
        values = values + update
        values = values + self.mlp(values, embedding)
        if self.attention is not None:
            values = values + self.attention(values)
        return values


def kernel_spacing(degrees):
    return 180.0 / degrees


class ScaledV3SpherIDiff(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        self.config, self.frames = config, context.frames
        self.regional = context.sphere.get("kind") == "slepian"
        plan = LevelPlan(context.grid, context.sphere, config.levels)
        self.transforms = plan.transforms
        self.grids = (regional_grids if self.regional else global_grids)(context.grid, config.levels)
        widths = config.widths
        self.uplift = nn.Linear(context.channels + context.auxiliary_channels, widths[0])
        self.pools = nn.ModuleList([self.pool(plan, level) for level in range(2)])
        self.unpools = nn.ModuleList([self.unpool(plan, level) for level in range(2)])
        self.down = self.block(1, "down")
        self.middle = self.block(2, "middle")
        self.up = nn.ModuleList([self.block(0, "up"), self.block(1, "up")])
        self.level_embedding = nn.Sequential(
            nn.Linear(1, config.embedding_dim), nn.SiLU(), nn.Linear(config.embedding_dim, config.embedding_dim)
        )
        self.downlift = zeroed(nn.Linear(widths[0], context.channels))
        self.frame_levels = None
        self.set_half_precision(config.spectral_precision == "fp16")

    def degrees(self, level):
        return self.config.pretrained_degree(level) or self.transforms[level].degrees

    def kernel(self, target, source, level):
        return cross_kernel(self.grids[target], self.grids[source], kernel_spacing(self.degrees(level)), self.regional)

    def pool(self, plan, level):
        fine, coarse = self.config.widths[level], self.config.widths[level + 1]
        strided = KernelMixing(self.kernel(level + 1, level, level), self.grids[level + 1], self.grids[level], fine, coarse)
        return Pool(Matrix(plan.pools[level].matrix.mT), strided, fine, coarse)

    def unpool(self, plan, level):
        fine, coarse = self.config.widths[level], self.config.widths[level + 1]
        strided = KernelMixing(self.kernel(level, level + 1, level), self.grids[level], self.grids[level + 1], coarse, fine)
        return Unpool(Matrix(plan.unpools[level].matrix.mT), strided, coarse, fine)

    def spectral(self, level):
        config, width, transform = self.config, self.config.widths[level], self.transforms[level]
        if not self.regional:
            return GlobalSpectral(transform, width, config.channel_knots, config.east_west)
        degrees = config.pretrained_degree(level)
        return RegionalSpectral(transform, width, config.channel_knots, degrees, config.new_knots, config.east_west)

    def block(self, level, role):
        config, width = self.config, self.config.widths[level]
        mlp = PointMlp(width, config.mlp_ratio, config.embedding_dim)
        full_precision = config.spectral_precision == "fp32"
        spectral = self.spectral(level)
        if level == 0:
            local = KernelMixing(self.kernel(0, 0, 0), self.grids[0], self.grids[0], width, width)
            return LevelBlock(spectral, mlp, width, full_precision, local=local)
        if level == config.levels - 1:
            weights = point_weights(self.grids[level], self.regional)
            attention = SpaceTimeAttention(width, config.heads, self.frames, weights)
            return LevelBlock(spectral, mlp, width, full_precision, attention=attention)
        attended = config.frame_attention == "both" or config.frame_attention == role
        attention = FrameAttention(width, config.heads, self.frames) if attended else None
        return LevelBlock(spectral, mlp, width, full_precision, attention=attention)

    def set_half_precision(self, enabled):
        for module in self.modules():
            if hasattr(module, "mix") and hasattr(module, "half_precision"):
                module.half_precision = enabled

    def set_frame_levels(self, levels):
        self.frame_levels = levels

    def embedding(self, batch, frames, device):
        levels = self.frame_levels
        if levels is None or levels.shape != (batch, frames):
            levels = torch.zeros(batch, frames, device=device)
        return self.level_embedding(levels.to(device=device, dtype=torch.float32)[..., None])

    def forward(self, noisy, auxiliary):
        batch, frames, _, height, width = noisy.shape
        merged = torch.cat([noisy, auxiliary], dim=2).permute(3, 4, 0, 1, 2)
        fine = self.uplift(merged.reshape(height * width, batch, frames, -1))
        embedding = self.embedding(batch, frames, noisy.device)
        middle = self.down(self.pools[0](fine), embedding)
        coarse = self.middle(self.pools[1](middle), embedding)
        middle = self.up[1](self.unpools[1](coarse) + middle, embedding)
        fine = self.up[0](self.unpools[0](middle) + fine, embedding)
        output = self.downlift(fine).view(height, width, batch, frames, -1)
        return output.permute(2, 3, 4, 0, 1)


def build_scaled_v3(architecture, context):
    converted = {key: tuple(value) if isinstance(value, list) else value for key, value in architecture.items()}
    return ScaledV3SpherIDiff(ScaledV3Config(**converted), context)
