import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from spheridiff.common.config import load_data_config
from spheridiff.data.batches import evenly_spaced_indices, ordered_batches
from spheridiff.data.loading import build_dataset, load_grid
from spheridiff.models.spec import load_model_spec
from spheridiff.models.spheridiff.gaussian_prior import degree_table, mode_groups, prior_size, time_major_order
from spheridiff.sphere.transform import build_transform


def build_parser():
    parser = argparse.ArgumentParser(description="Estimate the spherical Gaussian prior of a dataset.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--windows", type=int, default=4000)
    parser.add_argument("--markov-degrees", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def group_layout(transform, markov_degrees):
    modes = transform.coefficients
    if getattr(transform, "regional", False):
        return {"single": np.arange(modes)[:, None]}, np.zeros((0, 0), dtype=int)
    zonal, paired = mode_groups(modes, markov_degrees)
    return {"zonal": zonal, "paired": paired}, degree_table(modes, markov_degrees)


class Moments:
    def __init__(self, groups, table, device):
        self.groups = {name: torch.as_tensor(index, device=device) for name, index in groups.items()}
        self.table = torch.as_tensor(table, device=device)
        self.first, self.second, self.degree = 0.0, {name: 0.0 for name in groups}, 0.0
        self.residual, self.residual_square, self.windows, self.frames = 0.0, 0.0, 0, 0

    def add(self, vectors, residual):
        self.first = self.first + vectors.sum(dim=0)
        for name, index in self.groups.items():
            flat = vectors[:, index].flatten(2)
            self.second[name] = self.second[name] + torch.einsum("bgi,bgj->gij", flat, flat)
        if self.table.numel():
            padded = torch.cat([vectors, vectors.new_zeros(vectors.shape[0], 1, vectors.shape[-1])], dim=1)
            rows = padded[:, self.table]
            self.degree = self.degree + torch.einsum("bdwi,bdwj->dij", rows, rows)
        self.residual = self.residual + residual.sum(dim=(0, 1))
        self.residual_square = self.residual_square + (residual**2).sum(dim=(0, 1))
        self.windows += vectors.shape[0]
        self.frames += residual.shape[0] * residual.shape[1]

    def mean(self):
        return self.first / self.windows

    def group_covariance(self, name):
        means = self.mean()[self.groups[name]].flatten(1)
        return self.second[name] / self.windows - means[:, :, None] * means[:, None, :]

    def degree_covariance(self):
        padded = torch.cat([self.mean(), self.mean().new_zeros(1, self.mean().shape[-1])])
        rows = padded[self.table]
        counts = (self.table >= 0).sum(dim=1).to(rows.dtype)[:, None, None]
        return (self.degree / self.windows - torch.einsum("dwi,dwj->dij", rows, rows)) / counts

    def residual_moments(self):
        mean = self.residual / self.frames
        return mean, (self.residual_square / self.frames - mean**2).clamp_min(1e-10)


def collect(dataset, indices, transform, moments, arguments, device):
    analysis, synthesis = transform.analysis.double().to(device), transform.synthesis.double().to(device)
    total = -(-len(indices) // arguments.batch_size)
    for batch in tqdm(ordered_batches(dataset, indices, arguments.batch_size), total=total, desc="moments"):
        fields = batch["frames"].to(device).double().flatten(-2)
        coefficients = fields @ analysis
        size, frames, channels, modes = coefficients.shape
        vectors = coefficients.permute(0, 3, 1, 2).reshape(size, modes, frames * channels)
        moments.add(vectors, fields - coefficients @ synthesis)


def fit_markov(covariance, frames, channels):
    count, size, _ = covariance.shape
    members = size // (frames * channels)
    order = time_major_order(members, frames, channels).to(covariance.device)
    width = members * channels
    blocks = covariance[:, order][:, :, order].reshape(count, frames, width, frames, width)
    state = torch.stack([blocks[:, t, :, t] for t in range(frames)]).mean(dim=0)
    state = 0.5 * (state + state.mT)
    lag = torch.stack([blocks[:, t + 1, :, t] for t in range(frames - 1)]).mean(dim=0)
    return state, lag @ torch.linalg.inv(state)


def fit_kronecker(covariance, frames, channels):
    count = covariance.shape[0]
    rearranged = covariance.reshape(count, frames, channels, frames, channels).permute(0, 1, 3, 2, 4)
    left, values, right = torch.linalg.svd(rearranged.reshape(count, frames * frames, channels * channels))
    time = (left[:, :, 0] * values[:, :1]).reshape(count, frames, frames)
    channel = right[:, 0].reshape(count, channels, channels)
    sign = torch.sign(torch.diagonal(time, dim1=-2, dim2=-1).sum(dim=-1))[:, None, None]
    return sign * time, sign * channel


def prior_arrays(moments, frames, channels):
    residual_mean, residual_variance = moments.residual_moments()
    arrays = {"mean": moments.mean().cpu(), "residual_mean": residual_mean.cpu(), "residual_variance": residual_variance.cpu()}
    for name, index in tqdm(moments.groups.items(), desc="markov blocks"):
        state, step = fit_markov(moments.group_covariance(name).cpu(), frames, channels)
        arrays.update({f"{name}_index": index.cpu(), f"{name}_state": state, f"{name}_step": step})
    if moments.table.numel():
        time, channel = fit_kronecker(moments.degree_covariance().cpu(), frames, channels)
        arrays.update({"kron_index": moments.table.cpu(), "kron_time": time, "kron_channel": channel})
    return {name: value.cpu().numpy() for name, value in arrays.items()}


def save_arrays(arrays, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {name: value if name.endswith("index") else value.astype(np.float32) for name, value in arrays.items()}
    np.savez(path, **stored)
    tqdm.write(f"saved the Gaussian prior to {path} ({prior_size(stored):,} fixed values)")


def main():
    arguments = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_data_config(arguments.data, arguments.cache_root)
    transform = build_transform(load_grid(config), load_model_spec(arguments.model).sphere)
    dataset = build_dataset(config, arguments.split, show_progress=True)
    indices = evenly_spaced_indices(len(dataset), arguments.windows)
    groups, table = group_layout(transform, arguments.markov_degrees)
    moments = Moments(groups, table, device)
    collect(dataset, indices, transform, moments, arguments, device)
    sample = dataset[0]["frames"]
    save_arrays(prior_arrays(moments, sample.shape[0], sample.shape[1]), arguments.output)


if __name__ == "__main__":
    main()
