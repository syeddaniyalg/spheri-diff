import numpy as np
import torch
from torch import nn

from spheridiff.diffusion.schedule import RectifiedSchedule

MARKOV_SETS = ("zonal", "paired", "single")
KRONECKER_ARRAYS = ("kron_index", "kron_time", "kron_channel")
SHARED_ARRAYS = ("mean", "residual_mean", "residual_variance")
CLEAN_LEVEL = 0.0
EIGEN_FLOOR = 1e-6


def mode_degrees(modes):
    return np.floor(np.sqrt(np.arange(modes))).astype(int)


def signed_orders(modes):
    degree = mode_degrees(modes)
    return np.arange(modes) - degree * degree - degree


def mode_groups(modes, coupled_degrees=None):
    order, degree = signed_orders(modes), mode_degrees(modes)
    limit = degree.max() + 1 if coupled_degrees is None else coupled_degrees
    zonal = np.array([[k] for k in range(modes) if order[k] == 0 and degree[k] < limit]).reshape(-1, 1)
    paired = np.array([[k, k - 2 * order[k]] for k in range(modes) if order[k] > 0 and degree[k] < limit]).reshape(-1, 2)
    return zonal, paired


def degree_table(modes, first_degree):
    degree = mode_degrees(modes)
    rows = [np.flatnonzero(degree == value) for value in range(first_degree, degree.max() + 1)]
    width = max((len(row) for row in rows), default=0)
    return np.array([np.pad(row, (0, width - len(row)), constant_values=-1) for row in rows]).reshape(-1, width)


def prior_size(arrays):
    return int(sum(np.asarray(value).size for name, value in arrays.items() if not name.endswith("index")))


def remainder_noise(transform):
    analysis = transform.analysis.double()
    remainder = torch.eye(analysis.shape[0], dtype=torch.float64) - analysis @ transform.synthesis.double()
    return (remainder**2).sum(dim=0).float()


def clamp_spectrum(matrix):
    values, vectors = torch.linalg.eigh(0.5 * (matrix + matrix.mT))
    floor = EIGEN_FLOOR * values[..., -1:].clamp_min(1e-12)
    return (vectors * values.clamp_min(0.0).add(floor)[..., None, :]) @ vectors.mT


def time_major_order(members, frames, channels):
    order = torch.arange(members * frames * channels).reshape(members, frames, channels)
    return order.permute(1, 0, 2).reshape(-1)


def lagged(powers, state, t, s):
    return powers[t - s] @ state if t >= s else (powers[s - t] @ state).mT


def markov_covariance(state, step, frames, channels):
    powers = [torch.eye(state.shape[-1], dtype=state.dtype).expand_as(state)]
    for _ in range(frames - 1):
        powers.append(step @ powers[-1])
    rows = [torch.cat([lagged(powers, state, t, s) for s in range(frames)], dim=-1) for t in range(frames)]
    blocks = torch.cat(rows, dim=-2)
    position = torch.argsort(time_major_order(state.shape[-1] // channels, frames, channels))
    return clamp_spectrum(blocks[:, position][:, :, position])


def pencil(covariance, clean_entries, clean_ratio):
    clean = torch.diag_embed(clean_entries.to(covariance.dtype)).expand_as(covariance)
    lower = torch.linalg.cholesky(covariance + clean_ratio * clean)
    identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype).expand_as(covariance)
    inverse = torch.linalg.solve_triangular(lower, identity, upper=False)
    values, vectors = torch.linalg.eigh(inverse @ (identity - clean) @ inverse.mT)
    basis = inverse.mT @ vectors
    return basis, values, covariance @ basis


class MarkovBlocks(nn.Module):
    def __init__(self, index, state, step, frames, channels, clean_ratio):
        super().__init__()
        covariance = markov_covariance(state.double(), step.double(), frames, channels)
        members = index.shape[1]
        clean_entries = (torch.arange(members * frames * channels) // channels) % frames == 0
        self.register_buffer("index", index.long(), persistent=False)
        self.register_buffer("covariance", covariance.float(), persistent=False)
        for name, entries in [("shared", torch.zeros_like(clean_entries)), ("forecast", clean_entries)]:
            basis, values, smoothed = pencil(covariance, entries, clean_ratio)
            self.register_buffer(f"{name}_basis", basis.float(), persistent=False)
            self.register_buffer(f"{name}_values", values.float(), persistent=False)
            self.register_buffer(f"{name}_smoothed", smoothed.float(), persistent=False)

    def pattern_mean(self, scaled, ratio, name):
        basis, values = getattr(self, f"{name}_basis"), getattr(self, f"{name}_values")
        projected = torch.einsum("gnr,bgn->bgr", basis, scaled) / (1.0 + ratio[:, None, None] * values[None])
        return torch.einsum("gnr,bgr->bgn", getattr(self, f"{name}_smoothed"), projected)

    def direct_mean(self, scaled, entry_ratio):
        covariance = self.covariance.cpu().double()
        system = covariance[None] + torch.diag_embed(entry_ratio.cpu().double())[:, None]
        solved = torch.cholesky_solve(scaled.cpu().double()[..., None], torch.linalg.cholesky(system))[..., 0]
        return torch.einsum("gnm,bgm->bgn", covariance, solved).to(scaled)

    def forward(self, centred, entry_alpha, entry_ratio, patterns, direct):
        members = self.index.shape[1]
        scaled = centred[:, self.index].flatten(2) / entry_alpha.repeat(1, members)[:, None, :]
        (_, shared, shared_ratio), (_, _, forecast_ratio) = patterns
        result = torch.where(
            shared[:, None, None],
            self.pattern_mean(scaled, shared_ratio, "shared"),
            self.pattern_mean(scaled, forecast_ratio, "forecast"),
        )
        if direct:
            other = ~(patterns[0][1] | patterns[1][1])
            result[other] = self.direct_mean(scaled[other], entry_ratio.repeat(1, members)[other])
        return result.reshape(centred.shape[0], self.index.shape[0], members, -1)


class KroneckerBlocks(nn.Module):
    def __init__(self, index, time, channel, clean_ratio):
        super().__init__()
        weights, rotation = torch.linalg.eigh(clamp_spectrum(channel.double()))
        prior = weights[..., None, None] * clamp_spectrum(time.double())[:, None]
        frames = time.shape[-1]
        self.register_buffer("index", index.long(), persistent=False)
        self.register_buffer("modes", index[index >= 0].long(), persistent=False)
        self.register_buffer("positions", torch.nonzero(index.reshape(-1) >= 0)[:, 0], persistent=False)
        self.register_buffer("rotation", rotation.float(), persistent=False)
        self.register_buffer("prior", prior.float(), persistent=False)
        clean_frames = torch.arange(frames) == 0
        for name, clean in [("shared", torch.zeros_like(clean_frames)), ("forecast", clean_frames)]:
            basis, values, smoothed = pencil(prior, clean, clean_ratio)
            self.register_buffer(f"{name}_basis", basis.float(), persistent=False)
            self.register_buffer(f"{name}_values", values.float(), persistent=False)
            self.register_buffer(f"{name}_smoothed", smoothed.float(), persistent=False)

    def rotated(self, centred, frame_alpha):
        batch, frames = frame_alpha.shape
        padded = torch.cat([centred, centred.new_zeros(batch, 1, centred.shape[-1])], dim=1)
        values = padded[:, self.index].unflatten(-1, (frames, -1)) / frame_alpha[:, None, None, :, None]
        return torch.einsum("bdwtc,dck->bdktw", values, self.rotation)

    def pattern_mean(self, rotated, ratio, name):
        basis, values = getattr(self, f"{name}_basis"), getattr(self, f"{name}_values")
        projected = torch.einsum("dkts,bdktw->bdksw", basis, rotated)
        projected = projected / (1.0 + ratio[:, None, None, None, None] * values[None, ..., None])
        return torch.einsum("dkts,bdksw->bdktw", getattr(self, f"{name}_smoothed"), projected)

    def direct_mean(self, rotated, frame_ratio):
        prior = self.prior.cpu().double()
        system = prior[None] + torch.diag_embed(frame_ratio.cpu().double())[:, None, None]
        solved = torch.cholesky_solve(rotated.cpu().double(), torch.linalg.cholesky(system))
        return torch.einsum("dkts,bdksw->bdktw", prior, solved).to(rotated)

    def forward(self, centred, frame_alpha, frame_ratio, patterns, direct):
        rotated = self.rotated(centred, frame_alpha)
        (_, shared, shared_ratio), (_, _, forecast_ratio) = patterns
        estimate = torch.where(
            shared[:, None, None, None, None],
            self.pattern_mean(rotated, shared_ratio, "shared"),
            self.pattern_mean(rotated, forecast_ratio, "forecast"),
        )
        if direct:
            other = ~(patterns[0][1] | patterns[1][1])
            estimate[other] = self.direct_mean(rotated[other], frame_ratio[other])
        estimate = torch.einsum("bdktw,dck->bdwtc", estimate, self.rotation).flatten(-2).flatten(1, 2)
        return estimate[:, self.positions]


class GaussianPrior(nn.Module):
    def __init__(self, arrays, transform, frames, channels):
        super().__init__()
        self.height, self.width, self.frames = transform.height, transform.width, frames
        self.noise_variance = transform.mode_variance()
        self.schedule = RectifiedSchedule()
        self.register_buffer("analysis", transform.analysis.half(), persistent=False)
        self.register_buffer("synthesis", transform.synthesis.half(), persistent=False)
        self.register_buffer("residual_noise", remainder_noise(transform), persistent=False)
        for name in SHARED_ARRAYS:
            self.register_buffer(name, torch.as_tensor(np.asarray(arrays[name]), dtype=torch.float32), persistent=False)
        clean_ratio = float(self.frame_terms(torch.tensor([CLEAN_LEVEL]))[1])
        self.markov = nn.ModuleList(markov_blocks(arrays, frames, channels, clean_ratio))
        self.kronecker = kronecker_blocks(arrays, clean_ratio)

    def frame_terms(self, levels):
        alpha, sigma = self.schedule(levels.float())
        return alpha, self.noise_variance * sigma**2 / alpha**2

    def patterns(self, levels, ratio):
        shared = (levels == levels[:, :1]).all(dim=1)
        forecast = ~shared & (levels[:, 0] == CLEAN_LEVEL) & (levels[:, 1:] == levels[:, 1:2]).all(dim=1)
        return [("shared", shared, ratio[:, 0]), ("forecast", forecast, ratio[:, -1])]

    def band_estimate(self, vectors, levels):
        batch, _, size = vectors.shape
        alpha, ratio = self.frame_terms(levels)
        channels = size // self.frames
        entry_alpha, entry_ratio = alpha.repeat_interleave(channels, 1), ratio.repeat_interleave(channels, 1)
        centred = vectors - entry_alpha[:, None, :] * self.mean
        estimate = self.mean.expand(batch, -1, -1).clone()
        patterns = self.patterns(levels, ratio)
        direct = bool((~(patterns[0][1] | patterns[1][1])).any())
        for blocks in self.markov:
            estimate[:, blocks.index] += blocks(centred, entry_alpha, entry_ratio, patterns, direct)
        if self.kronecker is not None:
            estimate[:, self.kronecker.modes] += self.kronecker(centred, alpha, ratio, patterns, direct)
        return estimate

    def above_band(self, fields, coefficients, levels):
        alpha, sigma = self.schedule(levels.float())
        alpha, sigma = alpha[..., None, None], sigma[..., None, None]
        residual = fields - (coefficients.half() @ self.synthesis).float()
        variance = self.residual_variance
        shrink = alpha * variance / (alpha**2 * variance + sigma**2 * self.residual_noise)
        return self.residual_mean + shrink * (residual - alpha * self.residual_mean)

    def forward(self, noisy, levels):
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            batch, frames, channels = noisy.shape[:3]
            fields = noisy.float().flatten(-2)
            coefficients = (fields.half() @ self.analysis).float()
            vectors = coefficients.permute(0, 3, 1, 2).reshape(batch, -1, frames * channels)
            estimate = self.band_estimate(vectors, levels)
            band = (estimate.reshape(batch, -1, frames, channels).permute(0, 2, 3, 1).half() @ self.synthesis).float()
            return (band + self.above_band(fields, coefficients, levels)).unflatten(-1, (self.height, self.width))


def markov_blocks(arrays, frames, channels, clean_ratio):
    present = [name for name in MARKOV_SETS if f"{name}_index" in arrays and np.asarray(arrays[f"{name}_index"]).size]
    parts = ("index", "state", "step")
    return [
        MarkovBlocks(*(torch.as_tensor(np.asarray(arrays[f"{name}_{part}"])) for part in parts), frames, channels, clean_ratio)
        for name in present
    ]


def kronecker_blocks(arrays, clean_ratio):
    if "kron_index" not in arrays or not np.asarray(arrays["kron_index"]).size:
        return None
    return KroneckerBlocks(*(torch.as_tensor(np.asarray(arrays[name])) for name in KRONECKER_ARRAYS), clean_ratio)


def load_prior(path, transform, frames, channels):
    arrays = np.load(path)
    return GaussianPrior({name: arrays[name] for name in arrays.files}, transform, frames, channels)
