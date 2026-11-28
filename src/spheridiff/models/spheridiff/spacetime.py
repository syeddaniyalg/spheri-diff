import numpy as np
import torch
from torch import nn

from spheridiff.diffusion.schedule import RectifiedSchedule

from .spectral import degree_index, hat_basis, knot_positions, partner_index, signed_orders

LAGS = (-4, -3, -2, -1, 1, 2, 3, 4)


def source_trust(levels):
    alpha, sigma = RectifiedSchedule()(levels)
    return alpha**2 / (alpha**2 + sigma**2)


def pair_gates(levels, gate):
    target, source = levels[:, :, None, None], levels[:, None, :, None]
    switch = torch.sigmoid(gate[0] * target + gate[1] * source + gate[2])
    return source_trust(levels)[:, None, :, None] * switch


def lag_pairs(frames, lag):
    sources = [source for source in range(frames) if 0 <= source + lag < frames]
    return sources, [source + lag for source in sources]


class SpaceTimeBase(nn.Module):
    def register_degrees(self, degrees):
        self.register_buffer("degrees_of", degree_index(degrees * degrees), persistent=False)
        self.register_buffer("partner", torch.tensor(partner_index(degrees)), persistent=False)
        self.register_buffer("orders", torch.tensor(signed_orders(degrees), dtype=torch.float32), persistent=False)

    def per_degree(self, values):
        return (self.basis @ values)[..., self.degrees_of, :]

    def angles(self, lag):
        return self.orders[:, None] * self.per_degree(self.speed.float()) * lag

    def gates(self, levels):
        if levels is None:
            raise ValueError("the space-time term needs the noise level of every frame")
        return pair_gates(levels.float(), self.gate.float())

    def accumulate(self, coefficients, levels, contribution):
        gates = self.gates(levels)
        frames = coefficients.shape[1]
        total = torch.zeros_like(coefficients, dtype=torch.float32)
        for index, lag in enumerate(LAGS):
            sources, targets = lag_pairs(frames, lag)
            if not sources:
                continue
            moved = contribution(coefficients[:, sources].float(), index, lag)
            weight = gates[:, targets, sources][:, :, None, :]
            total[:, targets] = total[:, targets] + weight * moved
        return total.to(coefficients.dtype)


class SpaceTimeTerm(SpaceTimeBase):
    def __init__(self, degrees, width, knots):
        super().__init__()
        basis = hat_basis(knot_positions(degrees, knots), degrees)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32), persistent=False)
        self.register_degrees(degrees)
        count = basis.shape[1]
        self.coupling = nn.Parameter(torch.zeros(len(LAGS), count, width))
        self.speed = nn.Parameter(torch.zeros(count, width))
        self.gate = nn.Parameter(torch.zeros(3, width))

    def rotate(self, coefficients, lag):
        angles = self.angles(lag)
        return torch.cos(angles) * coefficients - torch.sin(angles) * coefficients[..., self.partner, :]

    def lag_tables(self):
        lags = torch.tensor(LAGS, dtype=torch.float32, device=self.orders.device)
        angles = lags[:, None, None] * self.orders[None, :, None] * self.per_degree(self.speed.float())[None]
        coupling = self.per_degree(self.coupling.float())
        empty = torch.zeros_like(coupling[:1])
        return torch.cat([coupling * torch.cos(angles), empty]), torch.cat([-coupling * torch.sin(angles), empty])

    def pair_tables(self, frames):
        positions = torch.arange(frames, device=self.orders.device)
        lags = positions[:, None] - positions[None, :]
        lookup = {lag: index for index, lag in enumerate(LAGS)}
        index = torch.full_like(lags, len(LAGS))
        for lag, position in lookup.items():
            index = torch.where(lags == lag, torch.full_like(index, position), index)
        cosines, sines = self.lag_tables()
        return cosines[index], sines[index]

    def forward(self, coefficients, levels):
        frames = coefficients.shape[1]
        gates = self.gates(levels).to(coefficients.dtype)
        cosines, sines = (table.to(coefficients.dtype) for table in self.pair_tables(frames))
        partners = coefficients[..., self.partner, :]
        total = torch.zeros_like(coefficients)
        for source in range(frames):
            own = slice(source, source + 1)
            moved = torch.addcmul(cosines[:, source] * coefficients[:, own], sines[:, source], partners[:, own])
            total = torch.addcmul(total, gates[:, :, source, None, :], moved)
        return total


def low_band_basis(transform, degrees):
    return np.concatenate([block for _, block in zip(range(degrees), transform.degree_blocks())])


class SlepianSpaceTimeTerm(SpaceTimeBase):
    def __init__(self, transform, width, knots, pretrained_degrees):
        super().__init__()
        basis = hat_basis(knot_positions(pretrained_degrees, knots), pretrained_degrees)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32), persistent=False)
        self.register_degrees(pretrained_degrees)
        low = low_band_basis(transform, pretrained_degrees)
        self.register_buffer("low", torch.tensor(low, dtype=torch.float32), persistent=False)
        count, size = basis.shape[1], transform.coefficients
        self.coupling = nn.Parameter(torch.zeros(len(LAGS), count, width), requires_grad=False)
        self.speed = nn.Parameter(torch.zeros(count, width), requires_grad=False)
        self.gate = nn.Parameter(torch.zeros(3, width), requires_grad=False)
        self.eta = nn.Parameter(torch.ones(len(LAGS)))
        self.delta = nn.Parameter(torch.zeros(size, size))
        self.operators, self.operator_key = None, None

    @torch.no_grad()
    def build_operators(self):
        operators = []
        for index, lag in enumerate(LAGS):
            angles = self.angles(lag)
            coupling = self.per_degree(self.coupling[index].float())
            cos, sin = (coupling * torch.cos(angles)).T, (coupling * torch.sin(angles)).T
            rotated = cos[:, :, None] * self.low[None] - sin[:, :, None] * self.low[self.partner][None]
            operators.append(torch.einsum("ka,jkb->jab", self.low, rotated))
        return torch.stack(operators)

    def restricted(self):
        key = (self.low.device, self.coupling._version, self.speed._version, self.coupling.data_ptr(), self.speed.data_ptr())
        if self.operators is None or self.operator_key != key:
            self.operators, self.operator_key = self.build_operators(), key
        return self.operators

    def forward(self, coefficients, levels):
        operators = self.restricted()

        def contribution(sources, index, lag):
            own = torch.einsum("jab,...bj->...aj", operators[index], sources)
            return own + self.eta[index] * torch.matmul(self.delta.mT, sources)

        return self.accumulate(coefficients, levels, contribution)


def build_space_time(transform, width, knots, pretrained_degrees):
    if not getattr(transform, "regional", False):
        return SpaceTimeTerm(transform.degrees, width, knots)
    if pretrained_degrees is None:
        raise ValueError("the regional space-time term needs the pretrained band limit of each level")
    return SlepianSpaceTimeTerm(transform, width, knots, pretrained_degrees)
