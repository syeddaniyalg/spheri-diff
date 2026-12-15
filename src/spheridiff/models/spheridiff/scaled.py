from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from spheridiff.models.layers.init import zeroed
from spheridiff.models.layers.rope import RotaryEmbedding, rotate_half

from .levels import LevelPlan, global_grids, regional_grids
from .local import BASIS_FUNCTIONS, kernel_matrix, point_weights
from .pooled import SPECTRAL_PRECISIONS
from .spectral import DegreeChannelMixing, build_channel_mixing


@dataclass(frozen=True)
class ScaledConfig:
    base_width: int = 64
    levels: int = 3
    heads: int = 4
    channel_knots: int = 8
    mlp_ratio: int = 2
    embedding_dim: int = 64
    spectral_precision: str = "fp16"
    pretrained_degrees: tuple = None

    @property
    def widths(self):
        return [self.base_width * 2**level for level in range(self.levels)]

    def pretrained_degree(self, level):
        return None if self.pretrained_degrees is None else self.pretrained_degrees[level]

    def __post_init__(self):
        if self.levels < 3:
            raise ValueError("the scale-matched model needs a fine, a middle and a coarse level")
        if self.spectral_precision not in SPECTRAL_PRECISIONS:
            raise ValueError(f"unknown spectral precision '{self.spectral_precision}', choose from {SPECTRAL_PRECISIONS}")
        if self.pretrained_degrees is not None and len(self.pretrained_degrees) != self.levels:
            raise ValueError("give one pretrained band limit per level")


class HalfNorm(nn.Module):
    def __init__(self, width, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, values):
        with torch.autocast(device_type=values.device.type, enabled=False):
            return functional.rms_norm(values, (values.shape[-1],), self.weight.to(values.dtype), self.epsilon)


class Matrix(nn.Module):
    def __init__(self, matrix):
        super().__init__()
        matrix = torch.as_tensor(matrix, dtype=torch.float32).contiguous()
        self.register_buffer("weight_full", matrix, persistent=False)
        self.register_buffer("weight_half", matrix.half(), persistent=False)

    def forward(self, values):
        weight = self.weight_half if values.dtype == torch.float16 else self.weight_full.to(values.dtype)
        flat = weight @ values.reshape(values.shape[0], -1)
        return flat.view(weight.shape[0], *values.shape[1:])


class GlobalSpectral(nn.Module):
    def __init__(self, transform, width, knots, east_west=True):
        super().__init__()
        self.spectral = DegreeChannelMixing(transform, width, knots, east_west)
        self.analysis = Matrix(transform.analysis.T)
        self.synthesis = Matrix(transform.synthesis.T)

    def mix(self, coefficients):
        mixing = self.spectral
        flat = coefficients.reshape(coefficients.shape[0], -1, coefficients.shape[-1])
        isotropic = torch.einsum("ln,ncd->lcd", mixing.basis, mixing.isotropic)[mixing.degrees_of].to(flat.dtype)
        if not mixing.east_west:
            return torch.bmm(flat, isotropic).view(coefficients.shape)
        swapped = flat[mixing.partner] * mixing.zonal_scale.to(flat.dtype)[:, None, None]
        zonal = torch.einsum("ln,ncd->lcd", mixing.basis, mixing.zonal)[mixing.degrees_of].to(flat.dtype)
        mixed = torch.baddbmm(torch.bmm(swapped, zonal), flat, isotropic)
        return mixed.view(coefficients.shape)

    def forward(self, values):
        return self.synthesis(self.mix(self.analysis(values)))


class RegionalSpectral(nn.Module):
    def __init__(self, transform, width, knots, pretrained_degrees, new_knots=None, east_west=True):
        super().__init__()
        self.spectral = build_channel_mixing(transform, width, knots, pretrained_degrees, new_knots, east_west)

    def forward(self, values):
        return self.spectral(values.permute(1, 2, 0, 3)).permute(2, 0, 1, 3)


class SpectralResidual(nn.Module):
    def __init__(self, spectral, width, full_precision):
        super().__init__()
        self.norm = HalfNorm(width)
        self.spectral = spectral
        self.full_precision = full_precision

    def forward(self, values):
        normed = self.norm(values)
        if not self.full_precision:
            return self.spectral(normed)
        with torch.autocast(device_type=values.device.type, enabled=False):
            return self.spectral(normed.float()).to(values.dtype)


def edge_renormalised(kernel):
    centre, ring = kernel[0].sum(axis=1), kernel[1].sum(axis=1)
    factors = np.stack([1.0 / centre, 1.0 / ring, 1.0 / ring, 1.0 / ring])
    return kernel * factors[:, :, None]


def local_kernel(grid, regional):
    points = grid.height * grid.width
    kernel = kernel_matrix(grid, regional).reshape(BASIS_FUNCTIONS, points, points)
    return edge_renormalised(kernel) if regional else kernel


def banded_kernel(grid, regional):
    height, width = grid.height, grid.width
    kernel = local_kernel(grid, regional).reshape(BASIS_FUNCTIONS, height, width, height, width)
    rows = np.nonzero(np.abs(kernel).sum(axis=(0, 2, 4)))
    reach = int(np.abs(rows[0] - rows[1]).max())
    offsets = 2 * reach + 1
    band = np.zeros((height, width, BASIS_FUNCTIONS, offsets, width))
    for row in range(height):
        for offset in range(offsets):
            source = row + offset - reach
            if 0 <= source < height:
                band[row, :, :, offset] = kernel[:, row, :, source, :].transpose(1, 0, 2)
    window = np.clip(np.arange(height)[:, None] + np.arange(offsets)[None, :] - reach, 0, height - 1)
    return band.reshape(height, width * BASIS_FUNCTIONS, offsets * width), window


class LocalMixing(nn.Module):
    def __init__(self, grid, width, regional=False):
        super().__init__()
        band, window = banded_kernel(grid, regional)
        band = torch.tensor(band, dtype=torch.float32)
        self.register_buffer("band_full", band, persistent=False)
        self.register_buffer("band_half", band.half(), persistent=False)
        self.register_buffer("window", torch.tensor(window), persistent=False)
        self.height, self.width = grid.height, grid.width
        self.norm = HalfNorm(width)
        self.mix = zeroed(nn.Linear(BASIS_FUNCTIONS * width, width, bias=False))

    def band(self, dtype):
        return self.band_half if dtype == torch.float16 else self.band_full.to(dtype)

    def forward(self, values):
        normed = self.norm(values)
        points, batch, frames, width = normed.shape
        band = self.band(normed.dtype)
        rows = normed.reshape(self.height, self.width, -1)[self.window]
        gathered = torch.bmm(band, rows.view(self.height, -1, rows.shape[-1]))
        shaped = gathered.view(points, BASIS_FUNCTIONS, batch, frames, width).permute(0, 2, 3, 1, 4)
        return self.mix(shaped.reshape(points, batch, frames, BASIS_FUNCTIONS * width))


class PointMlp(nn.Module):
    def __init__(self, width, ratio, embedding_dim):
        super().__init__()
        self.norm = HalfNorm(width)
        self.film = zeroed(nn.Linear(embedding_dim, 2 * width))
        self.expand = nn.Linear(width, ratio * width)
        self.contract = zeroed(nn.Linear(ratio * width, width))

    def forward(self, values, embedding):
        scale, shift = self.film(embedding).chunk(2, dim=-1)
        conditioned = torch.addcmul(shift.to(values.dtype), self.norm(values), 1 + scale.to(values.dtype))
        return self.contract(functional.gelu(self.expand(conditioned)))


class FrameAttention(nn.Module):
    def __init__(self, width, heads, frames):
        super().__init__()
        self.heads = heads
        self.norm = HalfNorm(width)
        self.projection = nn.Linear(width, 3 * width, bias=False)
        self.output = zeroed(nn.Linear(width, width, bias=False))
        self.rotary = RotaryEmbedding(width // heads, (frames,))

    def rotate(self, values, shape):
        cosine = self.rotary.cosine.to(values.dtype).view(shape)
        sine = self.rotary.sine.to(values.dtype).view(shape)
        return values * cosine + rotate_half(values) * sine

    def forward(self, values):
        points, batch, frames, width = values.shape
        shaped = self.projection(self.norm(values)).view(points * batch, frames, 3, self.heads, -1)
        query, key, value = shaped.permute(2, 0, 3, 1, 4).unbind(0)
        rotary_shape = (1, 1, frames, -1)
        query, key = self.rotate(query, rotary_shape), self.rotate(key, rotary_shape)
        scores = torch.matmul(query, key.transpose(-1, -2)) * query.shape[-1] ** -0.5
        attended = torch.matmul(scores.softmax(dim=-1).to(value.dtype), value)
        return self.output(attended.transpose(1, 2).reshape(points, batch, frames, width))


class SpaceTimeAttention(FrameAttention):
    def __init__(self, width, heads, frames, weights):
        super().__init__(width, heads, frames)
        bias = np.log(weights / weights.mean())
        self.register_buffer("bias", torch.tensor(np.tile(bias, frames), dtype=torch.float32), persistent=False)

    def forward(self, values):
        points, batch, frames, width = values.shape
        shaped = self.projection(self.norm(values)).view(points, batch, frames, 3, self.heads, -1)
        query, key, value = shaped.permute(3, 1, 4, 2, 0, 5).unbind(0)
        rotary_shape = (1, 1, frames, 1, -1)
        query, key = self.rotate(query, rotary_shape), self.rotate(key, rotary_shape)
        tokens = [part.reshape(batch, self.heads, frames * points, -1) for part in (query, key, value)]
        mask = self.bias.to(tokens[0].dtype).view(1, 1, 1, -1)
        attended = functional.scaled_dot_product_attention(*tokens, attn_mask=mask)
        attended = attended.view(batch, self.heads, frames, points, -1).permute(3, 0, 2, 1, 4)
        return self.output(attended.reshape(points, batch, frames, width))


class ScaledBlock(nn.Module):
    def __init__(self, spectral, mlp, local=None, attention=None):
        super().__init__()
        self.spectral = spectral
        self.local = local
        self.mlp = mlp
        self.attention = attention

    def forward(self, values, embedding):
        values = values + self.spectral(values)
        if self.local is not None:
            values = values + self.local(values)
        values = values + self.mlp(values, embedding)
        if self.attention is not None:
            values = values + self.attention(values)
        return values


def resample_matrices(plan):
    pools = [Matrix(resample.matrix.mT) for resample in plan.pools]
    unpools = [Matrix(resample.matrix.mT) for resample in plan.unpools]
    return nn.ModuleList(pools), nn.ModuleList(unpools)


class ScaledSpherIDiff(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        self.config, self.frames = config, context.frames
        self.regional = context.sphere.get("kind") == "slepian"
        plan = LevelPlan(context.grid, context.sphere, config.levels)
        self.transforms = plan.transforms
        self.pools, self.unpools = resample_matrices(plan)
        self.grids = (regional_grids if self.regional else global_grids)(context.grid, config.levels)
        widths, deepest = config.widths, config.levels - 1
        self.uplift = nn.Linear(context.channels + context.auxiliary_channels, widths[0])
        self.down = nn.ModuleList([self.block(level) for level in range(deepest)])
        self.middle = self.block(deepest)
        self.up = nn.ModuleList([self.block(level) for level in range(deepest)])
        self.widen = nn.ModuleList([nn.Linear(widths[level], widths[level + 1]) for level in range(deepest)])
        self.narrow = nn.ModuleList([nn.Linear(widths[level + 1], widths[level]) for level in range(deepest)])
        self.level_embedding = nn.Sequential(
            nn.Linear(1, config.embedding_dim), nn.SiLU(), nn.Linear(config.embedding_dim, config.embedding_dim)
        )
        self.downlift = zeroed(nn.Linear(widths[0], context.channels))
        self.frame_levels = None
        self.set_half_precision(config.spectral_precision == "fp16")

    def spectral(self, level):
        config, width, transform = self.config, self.config.widths[level], self.transforms[level]
        if self.regional:
            spectral = RegionalSpectral(transform, width, config.channel_knots, config.pretrained_degree(level))
        else:
            spectral = GlobalSpectral(transform, width, config.channel_knots)
        return SpectralResidual(spectral, width, config.spectral_precision == "fp32")

    def block(self, level):
        config, width = self.config, self.config.widths[level]
        mlp = PointMlp(width, config.mlp_ratio, config.embedding_dim)
        if level == 0:
            return ScaledBlock(self.spectral(level), mlp, local=LocalMixing(self.grids[0], width, self.regional))
        if level == config.levels - 1:
            weights = point_weights(self.grids[level], self.regional)
            attention = SpaceTimeAttention(width, config.heads, self.frames, weights)
            return ScaledBlock(self.spectral(level), mlp, attention=attention)
        return ScaledBlock(self.spectral(level), mlp, attention=FrameAttention(width, config.heads, self.frames))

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
        values = self.uplift(merged.reshape(height * width, batch, frames, -1))
        embedding = self.embedding(batch, frames, noisy.device)
        skips = []
        for level, block in enumerate(self.down):
            values = block(values, embedding)
            skips.append(values)
            values = self.widen[level](self.pools[level](values))
        values = self.middle(values, embedding)
        for level in reversed(range(len(self.up))):
            values = self.unpools[level](self.narrow[level](values)) + skips[level]
            values = self.up[level](values, embedding)
        output = self.downlift(values).view(height, width, batch, frames, -1)
        return output.permute(2, 3, 4, 0, 1)


def build_scaled(architecture, context):
    converted = {key: tuple(value) if isinstance(value, list) else value for key, value in architecture.items()}
    return ScaledSpherIDiff(ScaledConfig(**converted), context)
