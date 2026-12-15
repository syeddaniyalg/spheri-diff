from dataclasses import replace

import torch
from torch import nn

from spheridiff.common.config import PROJECT_ROOT
from spheridiff.sphere.transform import build_transform

from .gaussian_prior import load_prior
from .scaled_v3 import build_scaled_v3


class WienerSpherIDiff(nn.Module):
    def __init__(self, prior, network):
        super().__init__()
        self.prior = prior
        self.network = network
        self.frame_levels = None

    def set_frame_levels(self, levels):
        self.frame_levels = levels
        self.network.set_frame_levels(levels)

    def levels_for(self, noisy):
        levels = self.frame_levels
        if levels is None or levels.shape != noisy.shape[:2]:
            return torch.zeros(noisy.shape[:2], device=noisy.device)
        return levels.to(noisy.device)

    def forward(self, noisy, auxiliary):
        prior = self.prior(noisy, self.levels_for(noisy))
        guided = torch.cat([auxiliary, prior.to(auxiliary.dtype)], dim=2)
        return prior + self.network(noisy, guided).float()


def prior_path(value):
    path = PROJECT_ROOT / value
    return path if path.is_file() else value


def build_wiener(architecture, context):
    settings = dict(architecture)
    path = prior_path(settings.pop("prior"))
    network_context = replace(context, auxiliary_channels=context.auxiliary_channels + context.channels)
    prior = load_prior(path, build_transform(context.grid, context.sphere), context.frames, context.channels)
    return WienerSpherIDiff(prior, build_scaled_v3(settings, network_context))
