from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    data_dir: Path = Path("data")
    latitude: float = 32.3  # degrees N
    surface_pressure: float = 1.0  # dbar, the 1 m sensor has no pressure record
    drop_levels: tuple[int, ...] = (5, 12)  # 25 m and 150 m, both start with a gap
    test_fraction: float = 0.2  # taken from the end of the record


@dataclass
class LossWeights:
    data: float = 10.0
    physics: float = 0.1
    bc_z0: float = 0.1
    bc_z1: float = 0.1
    # advection-diffusion model only
    velocity_size: float = 1e-3
    velocity_roughness: float = 1e-4


@dataclass
class TrainConfig:
    epochs: int = 5
    learning_rate: float = 1e-3
    batch_size: int = 4096
    seed: int = 2025
    loss_weights: LossWeights = field(default_factory=LossWeights)
    checkpoint_path: Path = Path("checkpoints/checkpoint.pt")
    checkpoint_every: int = 100  # batches
    log_every: int = 10  # batches
