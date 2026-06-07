from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .config import ExperimentConfig, summarize_experiment_config
from .dataset import NUM_INPUT_CHANNELS, PlasmaDataset, state_to_features
from .grid import Grid1D
from .logging_utils import JsonlWriter, ProgressReporter, setup_logger
from .models import ConservativeFluxModel, DirectStateModel
from .physics import compute_cell_electric_field, compute_charge_density
from .poisson import solve_poisson_dirichlet
from .simulator import ReferenceSheathSimulator, SheathState, build_reference_grid, project_state_to_grid
from .torch_backend import (
    charge_budget_residual_torch,
    conservative_predict_next_detailed,
    conservative_predict_next_with_fluxes,
    direct_predict_next_charge_projected_with_aux,
    direct_predict_next_poisson_recomputed_with_aux,
    direct_predict_next_with_aux,
    raw_positivity_diagnostics,
    reconstruct_node_potential,
)


def build_evaluation_summary(
    conservative_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float],
    config: ExperimentConfig,
    dataset_metadata: Dict[str, object] | None = None,
) -> Dict[str, Dict[str, float] | Dict[str, str]]:
    dataset_metadata = dataset_metadata or {}
    experiment_summary = summarize_experiment_config(config)
    return {
        "metadata": {
            "species_boundary_condition": config.physics.species_boundary_condition,
            "boundary_condition_note": (
                "Default reference runs use zero wall flux at both boundaries. "
                "The conservative update can account for explicit boundary flux terms, "
                "but physical wall physics, including collection/emission, is not implemented in this prototype."
            ),
            "dataset_formal_ready": dataset_metadata.get("formal_ready"),
            "dataset_total_supervised_samples": dataset_metadata.get("total_supervised_samples"),
            "dataset_num_trajectories": dataset_metadata.get("num_trajectories"),
            "dataset_config_warnings": dataset_metadata.get("config_warnings", []),
            "teacher_grid_factor": dataset_metadata.get("teacher_grid_factor", config.reference.teacher_grid_factor),
            "hidden_flux_scale": dataset_metadata.get("hidden_flux_scale", config.reference.hidden_flux_scale),
            "experiment_formal_ready": experiment_summary.formal_ready,
            "experiment_config_warnings": experiment_summary.warnings,
        },
        "conservative": conservative_metrics,
        "baseline": baseline_metrics,
    }


def _load_model(checkpoint_path: Path, kind: str, config: ExperimentConfig) -> torch.nn.Module:
    if kind == "conservative":
        model = ConservativeFluxModel(
            num_channels=NUM_INPUT_CHANNELS,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
        )
    elif kind in {"baseline", "baseline_poisson", "baseline_charge_projected"}:
        model = DirectStateModel(
            num_cells=config.grid.num_cells,
            num_channels=NUM_INPUT_CHANNELS,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(config.device)
    model.eval()
    return model


def evaluate_one_step(model: torch.nn.Module, dataset: PlasmaDataset, config: ExperimentConfig, kind: str) -> Dict[str, float]:
    inputs = torch.from_numpy(dataset.inputs).float().to(config.device)
    targets = torch.from_numpy(dataset.targets).float().to(config.device)
    with torch.no_grad():
        if kind == "conservative":
            detailed = conservative_predict_next_detailed(model, inputs, config)
            prediction = detailed["prediction"]
            electron_flux = detailed["electron_flux"]
            ion_flux = detailed["ion_flux"]
            diagnostics = detailed["diagnostics"]
            charge_error = torch.mean(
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
            ).item()
        else:
            if kind == "baseline_poisson":
                prediction, raw_prediction = direct_predict_next_poisson_recomputed_with_aux(model, inputs, config)
            elif kind == "baseline_charge_projected":
                prediction, raw_prediction = direct_predict_next_charge_projected_with_aux(model, inputs, config)
            else:
                prediction, raw_prediction = direct_predict_next_with_aux(model, inputs, config)
            charge_error = torch.mean(
                (
                    torch.sum(prediction[:, :, 1] - prediction[:, :, 0], dim=-1)
                    - torch.sum(inputs[:, :, 1] - inputs[:, :, 0], dim=-1)
                )
                ** 2
            ).item()
            diagnostics = raw_positivity_diagnostics(raw_prediction[:, :, :2])
    mse = torch.mean((prediction - targets) ** 2).item()
    min_density = torch.min(prediction[:, :, :2]).item()
    per_sample_mse = torch.mean((prediction - targets) ** 2, dim=(1, 2)).detach().cpu().tolist()
    return {
        "one_step_mse": mse,
        "minimum_density": min_density,
        "charge_step_error": charge_error,
        **diagnostics,
        "history": {
            "per_sample_mse": per_sample_mse,
        },
    }


def _tensor_to_state(prediction: torch.Tensor, config: ExperimentConfig, kind: str) -> SheathState:
    electron = prediction[0, :, 0].detach().cpu().numpy()
    ion = prediction[0, :, 1].detach().cpu().numpy()
    if kind in {"conservative", "baseline_poisson"}:
        node_potential = solve_poisson_dirichlet(
            rho=compute_charge_density(ion, electron),
            dx=config.grid.length / config.grid.num_cells,
            permittivity=config.physics.permittivity,
            left_bc=config.physics.left_potential,
            right_bc=config.physics.right_potential,
        )
    else:
        potential_cc = prediction[0, :, 2]
        node_potential = reconstruct_node_potential(
            potential_cc.unsqueeze(0),
            config.physics.left_potential,
            config.physics.right_potential,
        )[0].detach().cpu().numpy()
    electric_field = compute_cell_electric_field(node_potential, config.grid.length / config.grid.num_cells)
    return SheathState(
        electron_density=electron,
        ion_density=ion,
        potential=node_potential,
        electric_field=electric_field,
    )


def evaluate_rollout(
    model: torch.nn.Module,
    config: ExperimentConfig,
    kind: str,
    logger=None,
    metrics_writer: JsonlWriter | None = None,
) -> Dict[str, float]:
    grid = Grid1D(num_cells=config.grid.num_cells, length=config.grid.length)
    reference_grid = build_reference_grid(grid, config.reference)
    simulator = ReferenceSheathSimulator(grid=reference_grid, physics=config.physics, reference=config.reference)
    mse_values = []
    charge_errors = []
    min_densities = []
    per_trajectory = []
    mean_mse_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_charge_error_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_min_density_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_electron_limiter_fraction_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_ion_limiter_fraction_history = [[] for _ in range(config.evaluation.rollout_steps)]
    floor_diagnostic_keys = [
        "electron_floor_correction_fraction",
        "electron_floor_deficit_mean",
        "electron_floor_deficit_max",
        "electron_floor_final_clamp_fraction",
        "electron_floor_final_clamp_mass_mean",
        "electron_floor_mass_change_mean_abs",
        "ion_floor_correction_fraction",
        "ion_floor_deficit_mean",
        "ion_floor_deficit_max",
        "ion_floor_final_clamp_fraction",
        "ion_floor_final_clamp_mass_mean",
        "ion_floor_mass_change_mean_abs",
    ]
    mean_floor_diagnostic_history = {
        key: [[] for _ in range(config.evaluation.rollout_steps)] for key in floor_diagnostic_keys
    }
    mean_raw_negative_fraction_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_raw_negative_mean_magnitude_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_raw_negative_max_magnitude_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_raw_min_density_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_raw_electron_negative_fraction_history = [[] for _ in range(config.evaluation.rollout_steps)]
    mean_raw_ion_negative_fraction_history = [[] for _ in range(config.evaluation.rollout_steps)]
    reporter = None
    if logger is not None:
        reporter = ProgressReporter(
            total_steps=config.evaluation.num_trajectories * config.evaluation.rollout_steps,
            label=f"evaluate:{kind}",
            logger=logger,
            interval_seconds=config.evaluation.progress_interval_seconds,
        )
    completed_steps = 0

    for trajectory_idx in range(config.evaluation.num_trajectories):
        reference_fine_state = simulator.initial_state(seed=config.seed + 100 + trajectory_idx)
        reference_state = project_state_to_grid(reference_fine_state, reference_grid, grid, config.physics)
        predicted_state = reference_state
        initial_charge = np.sum(predicted_state.ion_density - predicted_state.electron_density) * grid.dx
        cumulative_boundary_charge = 0.0
        trajectory_mse = []
        trajectory_charge = []
        trajectory_min_density = []
        trajectory_electron_limiter_fraction = []
        trajectory_ion_limiter_fraction = []
        trajectory_floor_diagnostics = {key: [] for key in floor_diagnostic_keys}
        trajectory_raw_negative_fraction = []
        trajectory_raw_negative_mean_magnitude = []
        trajectory_raw_negative_max_magnitude = []
        trajectory_raw_min_density = []
        trajectory_raw_electron_negative_fraction = []
        trajectory_raw_ion_negative_fraction = []
        for _ in range(config.evaluation.rollout_steps):
            features = state_to_features(predicted_state, grid)
            inputs = torch.from_numpy(features).float().unsqueeze(0).to(config.device)
            with torch.no_grad():
                if kind == "conservative":
                    detailed = conservative_predict_next_detailed(model, inputs, config)
                    prediction = detailed["prediction"]
                    electron_flux = detailed["electron_flux"]
                    ion_flux = detailed["ion_flux"]
                    diagnostics = detailed["diagnostics"]
                    cumulative_boundary_charge += float(
                        config.time.dt
                        * ((ion_flux[0, -1] - electron_flux[0, -1]) - (ion_flux[0, 0] - electron_flux[0, 0]))
                    )
                else:
                    if kind == "baseline_poisson":
                        prediction, raw_prediction = direct_predict_next_poisson_recomputed_with_aux(
                            model, inputs, config
                        )
                    elif kind == "baseline_charge_projected":
                        prediction, raw_prediction = direct_predict_next_charge_projected_with_aux(
                            model, inputs, config
                        )
                    else:
                        prediction, raw_prediction = direct_predict_next_with_aux(model, inputs, config)
                    diagnostics = raw_positivity_diagnostics(raw_prediction[:, :, :2])
            predicted_state = _tensor_to_state(prediction, config, kind)
            reference_fine_state = simulator.step(reference_fine_state, dt=config.time.dt)
            reference_state = project_state_to_grid(reference_fine_state, reference_grid, grid, config.physics)

            pred_stack = np.stack(
                [
                    predicted_state.electron_density,
                    predicted_state.ion_density,
                    0.5 * (predicted_state.potential[:-1] + predicted_state.potential[1:]),
                ],
                axis=-1,
            )
            ref_stack = np.stack(
                [
                    reference_state.electron_density,
                    reference_state.ion_density,
                    0.5 * (reference_state.potential[:-1] + reference_state.potential[1:]),
                ],
                axis=-1,
            )
            mse_values.append(float(np.mean((pred_stack - ref_stack) ** 2)))
            total_charge = np.sum(predicted_state.ion_density - predicted_state.electron_density) * grid.dx
            charge_error = float(total_charge - initial_charge + cumulative_boundary_charge)
            min_density = float(min(predicted_state.electron_density.min(), predicted_state.ion_density.min()))
            charge_errors.append(charge_error)
            min_densities.append(min_density)
            trajectory_mse.append(mse_values[-1])
            trajectory_charge.append(charge_error)
            trajectory_min_density.append(min_density)
            trajectory_raw_negative_fraction.append(diagnostics["raw_negative_fraction"])
            trajectory_raw_negative_mean_magnitude.append(diagnostics["raw_negative_mean_magnitude"])
            trajectory_raw_negative_max_magnitude.append(diagnostics["raw_negative_max_magnitude"])
            trajectory_raw_min_density.append(diagnostics["raw_min_density"])
            trajectory_raw_electron_negative_fraction.append(diagnostics["raw_electron_negative_fraction"])
            trajectory_raw_ion_negative_fraction.append(diagnostics["raw_ion_negative_fraction"])
            if kind == "conservative":
                trajectory_electron_limiter_fraction.append(diagnostics["electron_limiter_fraction"])
                trajectory_ion_limiter_fraction.append(diagnostics["ion_limiter_fraction"])
                for key in floor_diagnostic_keys:
                    trajectory_floor_diagnostics[key].append(diagnostics[key])
            step_index = len(trajectory_mse) - 1
            mean_mse_history[step_index].append(trajectory_mse[-1])
            mean_charge_error_history[step_index].append(trajectory_charge[-1])
            mean_min_density_history[step_index].append(trajectory_min_density[-1])
            mean_raw_negative_fraction_history[step_index].append(trajectory_raw_negative_fraction[-1])
            mean_raw_negative_mean_magnitude_history[step_index].append(trajectory_raw_negative_mean_magnitude[-1])
            mean_raw_negative_max_magnitude_history[step_index].append(trajectory_raw_negative_max_magnitude[-1])
            mean_raw_min_density_history[step_index].append(trajectory_raw_min_density[-1])
            mean_raw_electron_negative_fraction_history[step_index].append(
                trajectory_raw_electron_negative_fraction[-1]
            )
            mean_raw_ion_negative_fraction_history[step_index].append(trajectory_raw_ion_negative_fraction[-1])
            if kind == "conservative":
                mean_electron_limiter_fraction_history[step_index].append(trajectory_electron_limiter_fraction[-1])
                mean_ion_limiter_fraction_history[step_index].append(trajectory_ion_limiter_fraction[-1])
                for key in floor_diagnostic_keys:
                    mean_floor_diagnostic_history[key][step_index].append(trajectory_floor_diagnostics[key][-1])
            completed_steps += 1
            if reporter is not None:
                reporter.update(completed_steps, metrics={"rollout_mse": trajectory_mse[-1]})

        trajectory_record = {
            "trajectory_index": trajectory_idx,
            "mse_per_step": trajectory_mse,
            "charge_error_per_step": trajectory_charge,
            "min_density_per_step": trajectory_min_density,
            "raw_negative_fraction_per_step": trajectory_raw_negative_fraction,
            "raw_negative_mean_magnitude_per_step": trajectory_raw_negative_mean_magnitude,
            "raw_negative_max_magnitude_per_step": trajectory_raw_negative_max_magnitude,
            "raw_min_density_per_step": trajectory_raw_min_density,
            "raw_electron_negative_fraction_per_step": trajectory_raw_electron_negative_fraction,
            "raw_ion_negative_fraction_per_step": trajectory_raw_ion_negative_fraction,
        }
        if kind == "conservative":
            trajectory_record["electron_limiter_fraction_per_step"] = trajectory_electron_limiter_fraction
            trajectory_record["ion_limiter_fraction_per_step"] = trajectory_ion_limiter_fraction
            for key in floor_diagnostic_keys:
                trajectory_record[f"{key}_per_step"] = trajectory_floor_diagnostics[key]
        per_trajectory.append(trajectory_record)
        if metrics_writer is not None:
            metrics_writer.write({"event": "trajectory_end", "kind": kind, **trajectory_record})

    history = {
        "mean_mse_per_step": [float(np.mean(values)) for values in mean_mse_history],
        "mean_charge_error_per_step": [float(np.mean(values)) for values in mean_charge_error_history],
        "mean_min_density_per_step": [float(np.mean(values)) for values in mean_min_density_history],
        "mean_raw_negative_fraction_per_step": [float(np.mean(values)) for values in mean_raw_negative_fraction_history],
        "mean_raw_negative_mean_magnitude_per_step": [
            float(np.mean(values)) for values in mean_raw_negative_mean_magnitude_history
        ],
        "mean_raw_negative_max_magnitude_per_step": [
            float(np.mean(values)) for values in mean_raw_negative_max_magnitude_history
        ],
        "mean_raw_min_density_per_step": [float(np.mean(values)) for values in mean_raw_min_density_history],
        "mean_raw_electron_negative_fraction_per_step": [
            float(np.mean(values)) for values in mean_raw_electron_negative_fraction_history
        ],
        "mean_raw_ion_negative_fraction_per_step": [
            float(np.mean(values)) for values in mean_raw_ion_negative_fraction_history
        ],
        "per_trajectory": per_trajectory,
    }
    if kind == "conservative":
        history["mean_electron_limiter_fraction_per_step"] = [
            float(np.mean(values)) for values in mean_electron_limiter_fraction_history
        ]
        history["mean_ion_limiter_fraction_per_step"] = [
            float(np.mean(values)) for values in mean_ion_limiter_fraction_history
        ]
        for key in floor_diagnostic_keys:
            history[f"mean_{key}_per_step"] = [
                float(np.mean(values)) for values in mean_floor_diagnostic_history[key]
            ]
    aggregate = {
        "rollout_mse": float(np.mean(mse_values)),
        "rollout_charge_error": float(np.mean(np.square(charge_errors))),
        "rollout_min_density": float(np.min(min_densities)),
        "history": history,
    }
    if kind == "conservative":
        for key in floor_diagnostic_keys:
            flattened = [
                value
                for per_step_values in mean_floor_diagnostic_history[key]
                for value in per_step_values
            ]
            aggregate[f"rollout_mean_{key}"] = float(np.mean(flattened))
            aggregate[f"rollout_max_{key}"] = float(np.max(flattened))
    if reporter is not None:
        reporter.close(metrics={"rollout_mse": aggregate["rollout_mse"]})
    return aggregate


def evaluate_checkpoint(
    checkpoint_path: Path,
    dataset: PlasmaDataset,
    config: ExperimentConfig,
    kind: str,
    logger=None,
    metrics_writer: JsonlWriter | None = None,
) -> Dict[str, float]:
    model = _load_model(checkpoint_path, kind, config)
    metrics = evaluate_one_step(model, dataset, config, kind)
    rollout = evaluate_rollout(model, config, kind, logger=logger, metrics_writer=metrics_writer)
    metrics.update(rollout)
    return metrics


def save_evaluation_summary(path: Path, summary: Dict[str, Dict[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def evaluate_models_to_path(
    config: ExperimentConfig,
    dataset: PlasmaDataset,
    conservative_checkpoint: Path,
    baseline_checkpoint: Path,
    output_path: Path,
) -> Dict[str, object]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_path.parent / "evaluation.log", f"pinn_plasma.evaluate.{output_path}")
    metrics_writer = JsonlWriter(output_path.parent / "evaluation_metrics.jsonl")
    logger.info("Starting evaluation")
    logger.info("Config: %s", json.dumps(config, default=lambda o: o.__dict__, indent=2))
    logger.info("Dataset metadata: %s", json.dumps(dataset.metadata, indent=2))
    conservative_metrics = evaluate_checkpoint(
        conservative_checkpoint,
        dataset,
        config,
        kind="conservative",
        logger=logger,
        metrics_writer=metrics_writer,
    )
    baseline_metrics = evaluate_checkpoint(
        baseline_checkpoint,
        dataset,
        config,
        kind="baseline",
        logger=logger,
        metrics_writer=metrics_writer,
    )
    summary = build_evaluation_summary(conservative_metrics, baseline_metrics, config, dataset_metadata=dataset.metadata)
    save_evaluation_summary(output_path, summary)
    metrics_writer.write({"event": "evaluation_complete", "summary_path": str(output_path)})
    logger.info("Evaluation complete | output=%s", output_path)
    return summary
