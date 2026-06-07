from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from .config import ExperimentConfig
from .dataset import NUM_INPUT_CHANNELS, PlasmaDataset, TorchPlasmaDataset, load_dataset, split_dataset
from .logging_utils import JsonlWriter, ProgressReporter, setup_logger
from .losses import positivity_penalty, step_conservation_penalty, supervised_rollout_loss
from .models import ConservativeFluxModel, DirectStateModel
from .torch_backend import (
    build_predictor,
    charge_budget_residual_torch,
    conservative_predict_next_detailed,
    conservative_predict_next_with_fluxes,
    direct_predict_next_with_aux,
    reconstruct_node_potential,
    raw_positivity_diagnostics,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(kind: str, config: ExperimentConfig) -> torch.nn.Module:
    if kind == "conservative":
        return ConservativeFluxModel(
            num_channels=NUM_INPUT_CHANNELS,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
        )
    if kind == "baseline":
        return DirectStateModel(
            num_cells=config.grid.num_cells,
            num_channels=NUM_INPUT_CHANNELS,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def _make_loaders(dataset: PlasmaDataset, config: ExperimentConfig) -> Tuple[DataLoader, DataLoader]:
    train_dataset, val_dataset = split_dataset(dataset, validation_fraction=config.dataset.validation_fraction)
    train_loader = DataLoader(TorchPlasmaDataset(train_dataset), batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(TorchPlasmaDataset(val_dataset), batch_size=config.training.batch_size, shuffle=False)
    return train_loader, val_loader


def build_rollout_start_indices(
    num_samples: int,
    steps_per_trajectory: int,
    rollout_horizon: int,
) -> torch.Tensor:
    if steps_per_trajectory <= 0:
        raise ValueError("steps_per_trajectory must be positive")
    if rollout_horizon <= 0:
        raise ValueError("rollout_horizon must be positive")
    starts = []
    for index in range(num_samples):
        step_in_trajectory = index % steps_per_trajectory
        if step_in_trajectory + rollout_horizon <= steps_per_trajectory:
            starts.append(index)
    return torch.tensor(starts, dtype=torch.long)


def predicted_state_to_features(prediction: torch.Tensor, config: ExperimentConfig) -> torch.Tensor:
    electron = prediction[:, :, 0]
    ion = prediction[:, :, 1]
    potential_cc = prediction[:, :, 2]
    nodes = reconstruct_node_potential(
        potential_cc,
        left_bc=config.physics.left_potential,
        right_bc=config.physics.right_potential,
    )
    dx = config.grid.length / config.grid.num_cells
    cell_field = -(nodes[:, 1:] - nodes[:, :-1]) / dx
    charge_density = ion - electron
    x = torch.linspace(
        0.5 / config.grid.num_cells,
        1.0 - 0.5 / config.grid.num_cells,
        config.grid.num_cells,
        device=prediction.device,
        dtype=prediction.dtype,
    ).unsqueeze(0).expand(prediction.shape[0], -1)
    return torch.stack(
        [
            electron,
            ion,
            nodes[:, :-1],
            nodes[:, 1:],
            cell_field,
            charge_density,
            x,
        ],
        dim=-1,
    )


def _make_rollout_loaders(dataset: PlasmaDataset, config: ExperimentConfig, rollout_horizon: int) -> Tuple[DataLoader, DataLoader]:
    num_samples = dataset.inputs.shape[0]
    steps_per_trajectory = int(dataset.metadata.get("num_steps", config.time.num_steps))
    all_starts = build_rollout_start_indices(num_samples, steps_per_trajectory, rollout_horizon)
    train_samples = int(dataset.metadata.get("train_samples", round((1.0 - config.dataset.validation_fraction) * num_samples)))
    train_starts = all_starts[all_starts + rollout_horizon <= train_samples]
    val_starts = all_starts[all_starts >= train_samples]
    if len(train_starts) == 0 or len(val_starts) == 0:
        raise ValueError("rollout training requires nonempty train and validation sequence starts")
    train_loader = DataLoader(TensorDataset(train_starts), batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_starts), batch_size=config.training.batch_size, shuffle=False)
    return train_loader, val_loader


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    config: ExperimentConfig,
    predictor_kind: str,
    optimizer: Adam | None,
    logger,
    epoch_index: int,
    split: str,
) -> Dict[str, float]:
    predictor = build_predictor(predictor_kind)
    total_metrics = {
        "total_loss": 0.0,
        "supervised_loss": 0.0,
        "positivity_penalty": 0.0,
        "conservation_penalty": 0.0,
        "raw_negative_fraction": 0.0,
        "raw_negative_mean_magnitude": 0.0,
        "raw_negative_max_magnitude": 0.0,
        "raw_min_density": 0.0,
        "raw_electron_negative_fraction": 0.0,
        "raw_electron_negative_mean_magnitude": 0.0,
        "raw_electron_negative_max_magnitude": 0.0,
        "raw_ion_negative_fraction": 0.0,
        "raw_ion_negative_mean_magnitude": 0.0,
        "raw_ion_negative_max_magnitude": 0.0,
        "electron_limiter_fraction": 0.0,
        "electron_limiter_min_theta": 0.0,
        "electron_limiter_mean_theta": 0.0,
        "ion_limiter_fraction": 0.0,
        "ion_limiter_min_theta": 0.0,
        "ion_limiter_mean_theta": 0.0,
        "electron_floor_correction_fraction": 0.0,
        "electron_floor_deficit_mean": 0.0,
        "electron_floor_deficit_max": 0.0,
        "electron_floor_final_clamp_fraction": 0.0,
        "electron_floor_final_clamp_mass_mean": 0.0,
        "electron_floor_mass_change_mean_abs": 0.0,
        "ion_floor_correction_fraction": 0.0,
        "ion_floor_deficit_mean": 0.0,
        "ion_floor_deficit_max": 0.0,
        "ion_floor_final_clamp_fraction": 0.0,
        "ion_floor_final_clamp_mass_mean": 0.0,
        "ion_floor_mass_change_mean_abs": 0.0,
    }
    num_items = 0
    is_training = optimizer is not None
    model.train(is_training)
    start_time = time.time()
    reporter = ProgressReporter(
        total_steps=len(loader),
        label=f"{predictor_kind}:{split}:epoch{epoch_index + 1}/{config.training.epochs}",
        logger=logger,
        interval_seconds=config.training.progress_interval_seconds,
    )

    for batch_index, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(config.device)
        targets = targets.to(config.device)
        if predictor_kind == "conservative":
            detailed = conservative_predict_next_detailed(model, inputs, config)
            prediction = detailed["prediction"]
            electron_flux = detailed["electron_flux"]
            ion_flux = detailed["ion_flux"]
            diagnostics = detailed["diagnostics"]
            positivity_source = torch.stack(
                [detailed["raw_next_electron"], detailed["raw_next_ion"]],
                dim=-1,
            )
            conservation_penalty_value = torch.mean(
                charge_budget_residual_torch(
                    current_electron=inputs[:, :, 0],
                    current_ion=inputs[:, :, 1],
                    next_electron=prediction[:, :, 0],
                    next_ion=prediction[:, :, 1],
                    electron_flux=electron_flux,
                    ion_flux=ion_flux,
                    dt=config.time.dt,
                    dx=config.grid.length / config.grid.num_cells,
                )
                ** 2
            )
        else:
            prediction, raw_prediction = direct_predict_next_with_aux(model, inputs, config)
            positivity_source = raw_prediction[:, :, :2]
            diagnostics = {
                "electron_limiter_fraction": 0.0,
                "electron_limiter_min_theta": 1.0,
                "electron_limiter_mean_theta": 1.0,
                "ion_limiter_fraction": 0.0,
                "ion_limiter_min_theta": 1.0,
                "ion_limiter_mean_theta": 1.0,
                "electron_floor_correction_fraction": 0.0,
                "electron_floor_deficit_mean": 0.0,
                "electron_floor_deficit_max": 0.0,
                "electron_floor_final_clamp_fraction": 0.0,
                "electron_floor_final_clamp_mass_mean": 0.0,
                "electron_floor_mass_change_mean_abs": 0.0,
                "ion_floor_correction_fraction": 0.0,
                "ion_floor_deficit_mean": 0.0,
                "ion_floor_deficit_max": 0.0,
                "ion_floor_final_clamp_fraction": 0.0,
                "ion_floor_final_clamp_mass_mean": 0.0,
                "ion_floor_mass_change_mean_abs": 0.0,
            }
            diagnostics.update(raw_positivity_diagnostics(positivity_source))
            conservation_penalty_value = step_conservation_penalty(
                current_electron=inputs[:, :, 0],
                current_ion=inputs[:, :, 1],
                next_electron=prediction[:, :, 0],
                next_ion=prediction[:, :, 1],
            )
        supervised_loss_value = supervised_rollout_loss(prediction, targets)
        positivity_penalty_value = positivity_penalty(positivity_source)
        loss = supervised_loss_value
        loss = loss + config.training.positivity_weight * positivity_penalty_value
        loss = loss + config.training.conservation_weight * conservation_penalty_value

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        batch_size = inputs.shape[0]
        batch_metrics = {
            "total_loss": float(loss.detach().cpu()),
            "supervised_loss": float(supervised_loss_value.detach().cpu()),
            "positivity_penalty": float(positivity_penalty_value.detach().cpu()),
            "conservation_penalty": float(conservation_penalty_value.detach().cpu()),
            **diagnostics,
        }
        for key, value in batch_metrics.items():
            total_metrics[key] += value * batch_size
        num_items += batch_size
        reporter.update(batch_index, metrics={"loss": batch_metrics["total_loss"]})

    epoch_metrics = {key: value / max(num_items, 1) for key, value in total_metrics.items()}
    epoch_metrics["num_items"] = float(num_items)
    epoch_metrics["elapsed_seconds"] = time.time() - start_time
    reporter.close(metrics={"loss": epoch_metrics["total_loss"]})
    return epoch_metrics


def _run_rollout_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset: PlasmaDataset,
    config: ExperimentConfig,
    rollout_horizon: int,
    optimizer: Adam | None,
    logger,
    epoch_index: int,
    split: str,
) -> Dict[str, float]:
    total_metrics = {
        "total_loss": 0.0,
        "supervised_loss": 0.0,
        "positivity_penalty": 0.0,
        "conservation_penalty": 0.0,
    }
    num_items = 0
    is_training = optimizer is not None
    model.train(is_training)
    inputs_all = torch.from_numpy(dataset.inputs).float().to(config.device)
    targets_all = torch.from_numpy(dataset.targets).float().to(config.device)
    start_time = time.time()
    reporter = ProgressReporter(
        total_steps=len(loader),
        label=f"baseline_rollout:{split}:epoch{epoch_index + 1}/{config.training.epochs}",
        logger=logger,
        interval_seconds=config.training.progress_interval_seconds,
    )

    for batch_index, (starts,) in enumerate(loader, start=1):
        starts = starts.to(config.device)
        current_inputs = inputs_all[starts]
        total_loss = torch.tensor(0.0, device=config.device)
        total_supervised = torch.tensor(0.0, device=config.device)
        total_positivity = torch.tensor(0.0, device=config.device)
        total_conservation = torch.tensor(0.0, device=config.device)
        for step in range(rollout_horizon):
            targets = targets_all[starts + step]
            prediction, raw_prediction = direct_predict_next_with_aux(model, current_inputs, config)
            supervised_loss_value = supervised_rollout_loss(prediction, targets)
            positivity_penalty_value = positivity_penalty(raw_prediction[:, :, :2])
            conservation_penalty_value = step_conservation_penalty(
                current_electron=current_inputs[:, :, 0],
                current_ion=current_inputs[:, :, 1],
                next_electron=prediction[:, :, 0],
                next_ion=prediction[:, :, 1],
            )
            step_loss = supervised_loss_value
            step_loss = step_loss + config.training.positivity_weight * positivity_penalty_value
            step_loss = step_loss + config.training.conservation_weight * conservation_penalty_value
            total_loss = total_loss + step_loss
            total_supervised = total_supervised + supervised_loss_value
            total_positivity = total_positivity + positivity_penalty_value
            total_conservation = total_conservation + conservation_penalty_value
            current_inputs = predicted_state_to_features(prediction, config)

        loss = total_loss / rollout_horizon
        supervised = total_supervised / rollout_horizon
        positivity = total_positivity / rollout_horizon
        conservation = total_conservation / rollout_horizon
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        batch_size = starts.shape[0]
        batch_metrics = {
            "total_loss": float(loss.detach().cpu()),
            "supervised_loss": float(supervised.detach().cpu()),
            "positivity_penalty": float(positivity.detach().cpu()),
            "conservation_penalty": float(conservation.detach().cpu()),
        }
        for key, value in batch_metrics.items():
            total_metrics[key] += value * batch_size
        num_items += batch_size
        reporter.update(batch_index, metrics={"loss": batch_metrics["total_loss"]})

    epoch_metrics = {key: value / max(num_items, 1) for key, value in total_metrics.items()}
    epoch_metrics["num_items"] = float(num_items)
    epoch_metrics["elapsed_seconds"] = time.time() - start_time
    epoch_metrics["rollout_training_horizon"] = float(rollout_horizon)
    reporter.close(metrics={"loss": epoch_metrics["total_loss"]})
    return epoch_metrics


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config: ExperimentConfig,
    kind: str,
    history: Dict[str, Iterable[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "kind": kind,
            "config": asdict(config),
            "history": {k: list(v) for k, v in history.items()},
        },
        path,
    )


def train_model(
    kind: str,
    config: ExperimentConfig,
    dataset: PlasmaDataset,
    output_dir: Path,
) -> Dict[str, object]:
    set_seed(config.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "train.log", f"pinn_plasma.train.{kind}.{output_dir}")
    metrics_writer = JsonlWriter(output_dir / "train_metrics.jsonl")
    model = build_model(kind, config).to(config.device)
    train_loader, val_loader = _make_loaders(dataset, config)
    optimizer = Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)

    logger.info("Starting %s training", kind)
    logger.info("Config: %s", json.dumps(asdict(config), indent=2))
    logger.info("Dataset metadata: %s", json.dumps(dataset.metadata, indent=2))

    history = {"train": [], "val": []}
    best_val = float("inf")
    best_epoch = 0
    best_path = Path(output_dir) / "best.pt"
    epoch_durations = []

    for epoch_index in range(config.training.epochs):
        epoch_start = time.time()
        train_metrics = _run_epoch(model, train_loader, config, kind, optimizer, logger, epoch_index, "train")
        val_metrics = _run_epoch(model, val_loader, config, kind, optimizer=None, logger=logger, epoch_index=epoch_index, split="val")
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        epoch_duration = time.time() - epoch_start
        epoch_durations.append(epoch_duration)
        mean_epoch_duration = sum(epoch_durations) / len(epoch_durations)
        eta_seconds = mean_epoch_duration * (config.training.epochs - epoch_index - 1)
        if val_metrics["total_loss"] < best_val:
            best_val = val_metrics["total_loss"]
            save_checkpoint(best_path, model, config, kind, history)
            best_epoch = epoch_index + 1
        metrics_writer.write(
            {
                "event": "epoch_end",
                "epoch": epoch_index + 1,
                "train": train_metrics,
                "val": val_metrics,
                "best_val_loss": best_val,
                "eta_seconds": eta_seconds,
            }
        )
        logger.info(
            "Epoch %d/%d complete | train_loss=%.4e val_loss=%.4e eta=%0.1fs",
            epoch_index + 1,
            config.training.epochs,
            train_metrics["total_loss"],
            val_metrics["total_loss"],
            eta_seconds,
        )

    metrics = {
        "best_checkpoint": str(best_path),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "history": history,
        "dataset_metadata": dataset.metadata,
        "kind": kind,
    }
    summary_path = Path(output_dir) / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Training complete | best_epoch=%d best_val_loss=%.4e checkpoint=%s", best_epoch, best_val, best_path)
    return metrics


def train_rollout_baseline_model(
    config: ExperimentConfig,
    dataset: PlasmaDataset,
    output_dir: Path,
    rollout_horizon: int = 4,
) -> Dict[str, object]:
    set_seed(config.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "train.log", f"pinn_plasma.train.baseline_rollout.{output_dir}")
    metrics_writer = JsonlWriter(output_dir / "train_metrics.jsonl")
    model = build_model("baseline", config).to(config.device)
    train_loader, val_loader = _make_rollout_loaders(dataset, config, rollout_horizon)
    optimizer = Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)

    logger.info("Starting rollout baseline training")
    logger.info("Config: %s", json.dumps(asdict(config), indent=2))
    logger.info("Dataset metadata: %s", json.dumps(dataset.metadata, indent=2))
    logger.info("Rollout training horizon: %d", rollout_horizon)

    history = {"train": [], "val": []}
    best_val = float("inf")
    best_epoch = 0
    best_path = Path(output_dir) / "best.pt"
    epoch_durations = []

    for epoch_index in range(config.training.epochs):
        epoch_start = time.time()
        train_metrics = _run_rollout_epoch(
            model, train_loader, dataset, config, rollout_horizon, optimizer, logger, epoch_index, "train"
        )
        val_metrics = _run_rollout_epoch(
            model, val_loader, dataset, config, rollout_horizon, None, logger, epoch_index, "val"
        )
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        epoch_duration = time.time() - epoch_start
        epoch_durations.append(epoch_duration)
        mean_epoch_duration = sum(epoch_durations) / len(epoch_durations)
        eta_seconds = mean_epoch_duration * (config.training.epochs - epoch_index - 1)
        if val_metrics["total_loss"] < best_val:
            best_val = val_metrics["total_loss"]
            save_checkpoint(best_path, model, config, "baseline", history)
            best_epoch = epoch_index + 1
        metrics_writer.write(
            {
                "event": "epoch_end",
                "epoch": epoch_index + 1,
                "train": train_metrics,
                "val": val_metrics,
                "best_val_loss": best_val,
                "eta_seconds": eta_seconds,
            }
        )
        logger.info(
            "Epoch %d/%d complete | train_loss=%.4e val_loss=%.4e eta=%0.1fs",
            epoch_index + 1,
            config.training.epochs,
            train_metrics["total_loss"],
            val_metrics["total_loss"],
            eta_seconds,
        )

    metrics = {
        "best_checkpoint": str(best_path),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "history": history,
        "dataset_metadata": dataset.metadata,
        "kind": "baseline_rollout",
        "rollout_training_horizon": rollout_horizon,
    }
    summary_path = Path(output_dir) / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Training complete | best_epoch=%d best_val_loss=%.4e checkpoint=%s", best_epoch, best_val, best_path)
    return metrics


def load_dataset_from_path(path: Path) -> PlasmaDataset:
    return load_dataset(path)


def train_conservative_model(config: ExperimentConfig, dataset: PlasmaDataset, output_dir: Path) -> Dict[str, object]:
    return train_model("conservative", config, dataset, output_dir)


def train_baseline_model(config: ExperimentConfig, dataset: PlasmaDataset, output_dir: Path) -> Dict[str, object]:
    return train_model("baseline", config, dataset, output_dir)
