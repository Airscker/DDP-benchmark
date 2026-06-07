from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml


@dataclass(frozen=True)
class GridConfig:
    num_cells: int
    length: float


@dataclass(frozen=True)
class TimeConfig:
    dt: float
    num_steps: int


@dataclass(frozen=True)
class PhysicsConfig:
    electron_mobility: float
    ion_mobility: float
    electron_diffusivity: float
    ion_diffusivity: float
    permittivity: float
    left_potential: float
    right_potential: float
    species_boundary_condition: str = "zero_flux"


@dataclass(frozen=True)
class DatasetConfig:
    num_trajectories: int
    warmup_steps: int
    validation_fraction: float = 0.2
    progress_interval_seconds: float = 10.0


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    num_layers: int
    correction_scale: float = 0.1


@dataclass(frozen=True)
class ReferenceConfig:
    teacher_grid_factor: int = 1
    hidden_flux_scale: float = 0.0
    initial_profile_amplitude: float = 0.05
    initial_noise_amplitude: float = 0.01
    minimum_density: float = 1.0e-3


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    learning_rate: float
    epochs: int
    weight_decay: float = 0.0
    positivity_weight: float = 1.0
    conservation_weight: float = 1.0
    progress_interval_seconds: float = 10.0


@dataclass(frozen=True)
class EvaluationConfig:
    rollout_steps: int
    num_trajectories: int = 2
    progress_interval_seconds: float = 10.0


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    device: str
    grid: GridConfig
    time: TimeConfig
    physics: PhysicsConfig
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)


@dataclass(frozen=True)
class ExperimentSummary:
    total_supervised_samples: int
    train_samples: int
    validation_samples: int
    training_horizon_steps: int
    evaluation_rollout_steps: int
    evaluation_trajectories: int
    formal_ready: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_config(payload: Dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        seed=int(payload["seed"]),
        device=str(payload["device"]),
        grid=GridConfig(**payload["grid"]),
        time=TimeConfig(**payload["time"]),
        physics=PhysicsConfig(**payload["physics"]),
        reference=ReferenceConfig(**payload.get("reference", {})),
        dataset=DatasetConfig(**payload["dataset"]),
        model=ModelConfig(**payload["model"]),
        training=TrainingConfig(**payload["training"]),
        evaluation=EvaluationConfig(**payload["evaluation"]),
    )


def load_config(path: Union[str, Path]) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return _build_config(payload)


def summarize_experiment_config(config: ExperimentConfig) -> ExperimentSummary:
    total_supervised_samples = int(config.dataset.num_trajectories * config.time.num_steps)
    train_samples = int(round((1.0 - config.dataset.validation_fraction) * total_supervised_samples))
    train_samples = max(1, min(total_supervised_samples - 1, train_samples))
    validation_samples = total_supervised_samples - train_samples

    warnings: List[str] = []
    if total_supervised_samples < 2048:
        warnings.append(
            "Total supervised samples are below 2048; treat this as smoke or pilot scale rather than formal scale."
        )
    if config.dataset.num_trajectories < 32:
        warnings.append(
            "Fewer than 32 trajectories reduces coverage of initial-condition variability for formal comparisons."
        )
    if config.training.epochs < 50:
        warnings.append("Training epochs are below 50; this is likely too short for a formal headline run.")
    if config.evaluation.num_trajectories < 8:
        warnings.append("Evaluation uses fewer than 8 trajectories; variance estimates will be weak.")
    if config.evaluation.rollout_steps < max(64, 2 * config.time.num_steps):
        warnings.append(
            "Evaluation rollout horizon is shorter than the recommended long-horizon stress test target."
        )

    return ExperimentSummary(
        total_supervised_samples=total_supervised_samples,
        train_samples=train_samples,
        validation_samples=validation_samples,
        training_horizon_steps=config.time.num_steps,
        evaluation_rollout_steps=config.evaluation.rollout_steps,
        evaluation_trajectories=config.evaluation.num_trajectories,
        formal_ready=len(warnings) == 0,
        warnings=warnings,
    )
