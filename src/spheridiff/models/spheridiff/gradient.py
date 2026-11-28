import numpy as np
import torch
from torch import nn

from spheridiff.sphere.harmonics import gradient_harmonics

from .spectral import SpectralStage, degree_index, hat_basis, knot_positions, regional_basis, slepian_degree_operators


def per_coefficient_product(coefficients, weights):
    count, width = coefficients.shape[-2:]
    flat = coefficients.movedim(-2, 0).reshape(count, -1, width)
    mixed = torch.bmm(flat, weights.to(flat.dtype))
    return mixed.reshape(count, *coefficients.shape[:-2], -1).movedim(0, -2)


def global_gradient_rows(transform, scale):
    east, north = gradient_harmonics(transform.latitudes, transform.longitudes, transform.degrees)
    return np.concatenate([east.T, north.T]) / scale


def regional_gradient_rows(transform, scale):
    east, north = transform.gradients_at(transform.latitudes, transform.longitudes)
    return np.concatenate([east.T, north.T]) / scale


def degree_grams(transform):
    return np.stack([block.T @ block for block in transform.degree_blocks()])


class GradientSynthesis(SpectralStage):
    def register_rows(self, gradient_rows):
        rows = torch.cat([self.transform.synthesis, torch.tensor(gradient_rows, dtype=torch.float32)])
        self.register_buffer("rows", rows, persistent=False)

    def synthesise(self, stacked):
        return torch.matmul(self.rows.mT, stacked)

    def stack(self, main, filtered):
        east = torch.matmul(filtered, self.east.to(filtered.dtype))
        north = torch.matmul(filtered, self.north.to(filtered.dtype))
        return torch.cat([main, east, north], dim=-2)


class DegreeGradientMixing(GradientSynthesis):
    def __init__(self, transform, width, knots):
        super().__init__(transform)
        degrees = transform.degrees
        basis = hat_basis(knot_positions(degrees, knots), degrees)
        count = basis.shape[1]
        self.isotropic = nn.Parameter(torch.zeros(count, width, width))
        self.degree_gain = nn.Parameter(torch.zeros(degrees, width))
        self.filter = nn.Parameter(torch.ones(count, width))
        self.east = nn.Parameter(torch.zeros(width, width))
        self.north = nn.Parameter(torch.zeros(width, width))
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32), persistent=False)
        self.register_buffer("degrees_of", degree_index(degrees * degrees), persistent=False)
        self.register_rows(global_gradient_rows(transform, degrees))

    def mix(self, coefficients):
        isotropic = torch.einsum("ln,ncd->lcd", self.basis, self.isotropic)[self.degrees_of]
        gains = self.degree_gain[self.degrees_of].to(coefficients.dtype)
        main = per_coefficient_product(coefficients, isotropic) + coefficients * gains
        filters = (self.basis @ self.filter)[self.degrees_of].to(coefficients.dtype)
        return self.stack(main, coefficients * filters)


class SlepianDegreeGradientMixing(GradientSynthesis):
    def __init__(self, transform, width, knots, pretrained_degrees):
        super().__init__(transform)
        basis, pretrained = regional_basis(transform.degrees, knots, pretrained_degrees)
        added, size = basis.shape[1] - pretrained, transform.coefficients
        operators = slepian_degree_operators(transform, basis, pretrained_degrees)[: basis.shape[1]]
        self.register_buffer("operators", torch.tensor(operators, dtype=torch.float32), persistent=False)
        self.register_buffer("grams", torch.tensor(degree_grams(transform), dtype=torch.float32), persistent=False)
        self.isotropic = nn.Parameter(torch.zeros(pretrained, width, width), requires_grad=False)
        self.isotropic_new = nn.Parameter(torch.zeros(added, width, width))
        self.degree_gain = nn.Parameter(torch.zeros(pretrained_degrees, width), requires_grad=False)
        self.degree_gain_new = nn.Parameter(torch.zeros(transform.degrees - pretrained_degrees, width))
        self.filter = nn.Parameter(torch.ones(pretrained, width), requires_grad=False)
        self.filter_new = nn.Parameter(torch.zeros(added, width))
        self.east = nn.Parameter(torch.zeros(width, width), requires_grad=False)
        self.north = nn.Parameter(torch.zeros(width, width), requires_grad=False)
        self.delta = nn.Parameter(torch.zeros(size, size))
        self.register_rows(regional_gradient_rows(transform, pretrained_degrees))

    def per_channel(self, matrices, weights, coefficients):
        operator = torch.einsum("kij,kc->cij", matrices.to(coefficients.dtype), weights.to(coefficients.dtype))
        return torch.einsum("cij,...jc->...ic", operator, coefficients)

    def mix(self, coefficients):
        operators = self.operators.to(coefficients.dtype)
        knots = torch.cat([self.isotropic, self.isotropic_new]).to(coefficients.dtype)
        weighted = torch.einsum("...jc,kcd->...kjd", coefficients, knots)
        main = torch.einsum("kij,...kjd->...id", operators, weighted)
        gains = torch.cat([self.degree_gain, self.degree_gain_new])
        main = main + self.per_channel(self.grams, gains, coefficients) + torch.matmul(self.delta.mT, coefficients)
        filtered = self.per_channel(self.operators, torch.cat([self.filter, self.filter_new]), coefficients)
        return self.stack(main, filtered)


def build_gradient_mixing(transform, width, knots, pretrained_degrees):
    if not getattr(transform, "regional", False):
        return DegreeGradientMixing(transform, width, knots)
    if pretrained_degrees is None:
        raise ValueError("regional gradient mixing needs the pretrained band limit of each level")
    return SlepianDegreeGradientMixing(transform, width, knots, pretrained_degrees)
