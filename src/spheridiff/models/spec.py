from dataclasses import dataclass, field

from spheridiff.common.config import read_yaml


@dataclass(frozen=True)
class ModelSpec:
    name: str
    noise: str
    projection: str
    architecture: dict
    sphere: dict = field(default_factory=dict)
    levels: str = "independent"
    guidance: str = "noise"


def load_model_spec(value):
    raw = read_yaml(value, "model")
    diffusion = raw["diffusion"]
    return ModelSpec(
        raw["name"],
        diffusion["noise"],
        diffusion["projection"],
        raw["architecture"],
        raw.get("sphere", {}),
        diffusion.get("levels", "independent"),
        diffusion.get("guidance", "noise"),
    )
