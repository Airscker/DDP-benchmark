from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import ExperimentConfig, summarize_experiment_config
from .grid import Grid1D
from .logging_utils import ProgressReporter
from .physics import compute_charge_density
from .simulator import ReferenceSheathSimulator, SheathState, build_reference_grid, project_state_to_grid

FEATURE_ELECTRON_DENSITY = 0
FEATURE_ION_DENSITY = 1
FEATURE_LEFT_NODE_POTENTIAL = 2
FEATURE_RIGHT_NODE_POTENTIAL = 3
FEATURE_ELECTRIC_FIELD = 4
FEATURE_CHARGE_DENSITY = 5
FEATURE_POSITION = 6
NUM_INPUT_CHANNELS = 7


@dataclass
class PlasmaDataset:
    inputs: np.ndarray
    targets: np.ndarray
    metadata: Dict[str, object]


class TorchPlasmaDataset(Dataset):
    def __init__(self, dataset: PlasmaDataset):
        self.inputs = torch.from_numpy(dataset.inputs).float()
        self.targets = torch.from_numpy(dataset.targets).float()

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def _cell_center_potential(potential: np.ndarray) -> np.ndarray:
    return 0.5 * (potential[:-1] + potential[1:])


def state_to_features(state: SheathState, grid: Grid1D) -> np.ndarray:
    charge_density = compute_charge_density(state.ion_density, state.electron_density)
    x = grid.cell_centers / grid.length
    return np.stack(
        [
            state.electron_density,
            state.ion_density,
            state.potential[:-1],
            state.potential[1:],
            state.electric_field,
            charge_density,
            x,
        ],
        axis=-1,
    )


def state_to_target(state: SheathState) -> np.ndarray:
    potential_cc = _cell_center_potential(state.potential)
    return np.stack(
        [
            state.electron_density,
            state.ion_density,
            potential_cc,
        ],
        axis=-1,
    )


def generate_dataset(config: ExperimentConfig, logger=None) -> PlasmaDataset:
    grid = Grid1D(num_cells=config.grid.num_cells, length=config.grid.length)
    reference_grid = build_reference_grid(grid, config.reference)
    simulator = ReferenceSheathSimulator(grid=reference_grid, physics=config.physics, reference=config.reference)
    config_summary = summarize_experiment_config(config)

    inputs = []
    targets = []
    total_samples = config.dataset.num_trajectories * config.time.num_steps
    reporter = None
    sample_count = 0
    if logger is not None:
        reporter = ProgressReporter(
            total_steps=total_samples,
            label="dataset:generation",
            logger=logger,
            interval_seconds=config.dataset.progress_interval_seconds,
        )

    for trajectory_idx in range(config.dataset.num_trajectories):
        state = simulator.initial_state(seed=config.seed + trajectory_idx)
        for _ in range(config.dataset.warmup_steps):
            state = simulator.step(state, dt=config.time.dt)

        for _ in range(config.time.num_steps):
            next_state = simulator.step(state, dt=config.time.dt)
            coarse_state = project_state_to_grid(state, reference_grid, grid, config.physics)
            next_coarse_state = project_state_to_grid(next_state, reference_grid, grid, config.physics)
            inputs.append(state_to_features(coarse_state, grid))
            targets.append(state_to_target(next_coarse_state))
            state = next_state
            sample_count += 1
            if reporter is not None:
                reporter.update(sample_count)

    input_array = np.stack(inputs, axis=0)
    target_array = np.stack(targets, axis=0)
    metadata = {
        "num_trajectories": config.dataset.num_trajectories,
        "num_steps": config.time.num_steps,
        "num_cells": config.grid.num_cells,
        "num_channels": NUM_INPUT_CHANNELS,
        "total_supervised_samples": config_summary.total_supervised_samples,
        "train_samples": config_summary.train_samples,
        "validation_samples": config_summary.validation_samples,
        "formal_ready": config_summary.formal_ready,
        "config_warnings": config_summary.warnings,
        "teacher_grid_factor": config.reference.teacher_grid_factor,
        "hidden_flux_scale": config.reference.hidden_flux_scale,
        "initial_profile_amplitude": config.reference.initial_profile_amplitude,
        "initial_noise_amplitude": config.reference.initial_noise_amplitude,
        "minimum_density": config.reference.minimum_density,
    }
    if reporter is not None:
        reporter.close(metrics={"samples": float(sample_count)})
    return PlasmaDataset(inputs=input_array, targets=target_array, metadata=metadata)


def split_dataset(dataset: PlasmaDataset, validation_fraction: float = 0.2) -> Tuple[PlasmaDataset, PlasmaDataset]:
    num_samples = dataset.inputs.shape[0]
    if num_samples < 2:
        raise ValueError("dataset must contain at least two samples for train/validation split")
    split_index = int(round((1.0 - validation_fraction) * num_samples))
    split_index = max(1, min(num_samples - 1, split_index))
    train = PlasmaDataset(
        inputs=dataset.inputs[:split_index],
        targets=dataset.targets[:split_index],
        metadata=dict(dataset.metadata),
    )
    val = PlasmaDataset(
        inputs=dataset.inputs[split_index:],
        targets=dataset.targets[split_index:],
        metadata=dict(dataset.metadata),
    )
    return train, val


def save_dataset(dataset: PlasmaDataset, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        inputs=dataset.inputs,
        targets=dataset.targets,
        metadata=json.dumps(dataset.metadata),
    )


def load_dataset(path: Path) -> PlasmaDataset:
    loaded = np.load(Path(path), allow_pickle=False)
    metadata = json.loads(str(loaded["metadata"]))
    return PlasmaDataset(
        inputs=loaded["inputs"],
        targets=loaded["targets"],
        metadata=metadata,
    )
