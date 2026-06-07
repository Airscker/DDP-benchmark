from __future__ import annotations

from typing import Callable

import torch

from .config import ExperimentConfig
from .dataset import (
    FEATURE_ELECTRON_DENSITY,
    FEATURE_ION_DENSITY,
    FEATURE_LEFT_NODE_POTENTIAL,
    FEATURE_RIGHT_NODE_POTENTIAL,
)


def raw_positivity_diagnostics(raw_species: torch.Tensor) -> dict[str, float]:
    negative = torch.relu(-raw_species)
    electron_negative = negative[:, :, 0]
    ion_negative = negative[:, :, 1]
    return {
        "raw_negative_fraction": float((raw_species < 0.0).float().mean().detach().cpu()),
        "raw_negative_mean_magnitude": float(negative.mean().detach().cpu()),
        "raw_negative_max_magnitude": float(negative.max().detach().cpu()),
        "raw_min_density": float(raw_species.min().detach().cpu()),
        "raw_electron_negative_fraction": float((raw_species[:, :, 0] < 0.0).float().mean().detach().cpu()),
        "raw_electron_negative_mean_magnitude": float(electron_negative.mean().detach().cpu()),
        "raw_electron_negative_max_magnitude": float(electron_negative.max().detach().cpu()),
        "raw_ion_negative_fraction": float((raw_species[:, :, 1] < 0.0).float().mean().detach().cpu()),
        "raw_ion_negative_mean_magnitude": float(ion_negative.mean().detach().cpu()),
        "raw_ion_negative_max_magnitude": float(ion_negative.max().detach().cpu()),
    }


def reconstruct_node_potential(
    potential_cc: torch.Tensor,
    left_bc: float,
    right_bc: float,
) -> torch.Tensor:
    batch_size, num_cells = potential_cc.shape
    nodes = torch.empty(batch_size, num_cells + 1, device=potential_cc.device, dtype=potential_cc.dtype)
    nodes[:, 0] = left_bc
    nodes[:, -1] = right_bc
    if num_cells > 1:
        nodes[:, 1:-1] = 0.5 * (potential_cc[:, :-1] + potential_cc[:, 1:])
    return nodes


def extract_node_potential_from_inputs(inputs: torch.Tensor) -> torch.Tensor:
    batch_size, num_cells, _ = inputs.shape
    nodes = torch.empty(batch_size, num_cells + 1, device=inputs.device, dtype=inputs.dtype)
    nodes[:, 0] = inputs[:, 0, FEATURE_LEFT_NODE_POTENTIAL]
    nodes[:, -1] = inputs[:, -1, FEATURE_RIGHT_NODE_POTENTIAL]
    if num_cells > 1:
        nodes[:, 1:-1] = 0.5 * (
            inputs[:, :-1, FEATURE_RIGHT_NODE_POTENTIAL] + inputs[:, 1:, FEATURE_LEFT_NODE_POTENTIAL]
        )
    return nodes


def extract_cell_center_potential_from_inputs(inputs: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        inputs[:, :, FEATURE_LEFT_NODE_POTENTIAL] + inputs[:, :, FEATURE_RIGHT_NODE_POTENTIAL]
    )


def compute_face_electric_field_torch(node_potential: torch.Tensor, dx: float) -> torch.Tensor:
    cell_field = -(node_potential[:, 1:] - node_potential[:, :-1]) / dx
    face_field = torch.zeros(
        node_potential.shape[0],
        node_potential.shape[1],
        device=node_potential.device,
        dtype=node_potential.dtype,
    )
    face_field[:, 0] = cell_field[:, 0]
    face_field[:, -1] = cell_field[:, -1]
    if cell_field.shape[1] > 1:
        face_field[:, 1:-1] = 0.5 * (cell_field[:, :-1] + cell_field[:, 1:])
    return face_field


def compute_face_flux_torch(
    density: torch.Tensor,
    face_field: torch.Tensor,
    mobility: float,
    diffusivity: float,
    dx: float,
    charge_sign: float,
) -> torch.Tensor:
    flux = torch.zeros(
        density.shape[0],
        density.shape[1] + 1,
        device=density.device,
        dtype=density.dtype,
    )
    if density.shape[1] <= 1:
        return flux
    density_face = 0.5 * (density[:, :-1] + density[:, 1:])
    density_grad = (density[:, 1:] - density[:, :-1]) / dx
    drift_flux = charge_sign * mobility * density_face * face_field[:, 1:-1]
    diffusion_flux = -diffusivity * density_grad
    flux[:, 1:-1] = drift_flux + diffusion_flux
    return flux


def conservative_update_torch_detailed(
    density: torch.Tensor,
    face_flux: torch.Tensor,
    dt: float,
    dx: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    divergence = (face_flux[:, 1:] - face_flux[:, :-1]) / dx
    updated = density - dt * divergence
    floored = torch.clamp_min(updated, 0.0)
    deficit = torch.sum(floored - updated, dim=1, keepdim=True)
    available = floored
    total_available = torch.sum(available, dim=1, keepdim=True)
    safe_total = torch.clamp_min(total_available, 1.0e-14)
    needs_redistribution = deficit > 0.0
    redistributed = floored - deficit * (available / safe_total)
    corrected_pre_clamp = torch.where(needs_redistribution, redistributed, floored)
    corrected = torch.clamp_min(corrected_pre_clamp, 0.0)
    diagnostics = {
        "floor_correction_fraction": float((updated < 0.0).float().mean().detach().cpu()),
        "floor_deficit_mean": float((deficit.squeeze(1) * dx).mean().detach().cpu()),
        "floor_deficit_max": float((deficit.squeeze(1) * dx).max().detach().cpu()),
        "floor_final_clamp_fraction": float((corrected_pre_clamp < 0.0).float().mean().detach().cpu()),
        "floor_final_clamp_mass_mean": float(
            (torch.sum(corrected - corrected_pre_clamp, dim=1) * dx).mean().detach().cpu()
        ),
        "floor_mass_change_mean_abs": float(
            torch.abs(torch.sum(corrected - updated, dim=1) * dx).mean().detach().cpu()
        ),
    }
    return corrected, diagnostics


def conservative_update_torch(density: torch.Tensor, face_flux: torch.Tensor, dt: float, dx: float) -> torch.Tensor:
    updated, _ = conservative_update_torch_detailed(density, face_flux, dt, dx)
    return updated


def limit_face_fluxes_for_positivity_torch(
    density: torch.Tensor,
    face_flux: torch.Tensor,
    dt: float,
    dx: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    outgoing = torch.relu(face_flux[:, 1:]) + torch.relu(-face_flux[:, :-1])
    outgoing_mass = dt * outgoing / dx
    theta = torch.ones_like(density)
    safe_outgoing = torch.clamp_min(outgoing_mass, 1.0e-14)
    theta = torch.where(outgoing_mass > density, density / safe_outgoing, theta)

    left_boundary = torch.where(face_flux[:, :1] < 0.0, face_flux[:, :1] * theta[:, :1], face_flux[:, :1])
    interior = face_flux[:, 1:-1]
    interior = torch.where(interior > 0.0, interior * theta[:, :-1], interior)
    interior = torch.where(interior < 0.0, interior * theta[:, 1:], interior)
    right_boundary = torch.where(face_flux[:, -1:] > 0.0, face_flux[:, -1:] * theta[:, -1:], face_flux[:, -1:])
    diagnostics = {
        "limiter_fraction": float((theta < (1.0 - 1.0e-12)).float().mean().detach().cpu()),
        "limiter_min_theta": float(theta.min().detach().cpu()),
        "limiter_mean_theta": float(theta.mean().detach().cpu()),
    }
    return torch.cat([left_boundary, interior, right_boundary], dim=1), diagnostics


def solve_poisson_torch(rho: torch.Tensor, dx: float, permittivity: float, left_bc: float, right_bc: float) -> torch.Tensor:
    original_device = rho.device
    solve_device = torch.device("cpu") if original_device.type == "mps" else original_device
    rhs_rho = rho.to(solve_device)

    batch_size, num_cells = rhs_rho.shape
    node_potential = torch.empty(batch_size, num_cells + 1, device=solve_device, dtype=rhs_rho.dtype)
    node_potential[:, 0] = left_bc
    node_potential[:, -1] = right_bc
    if num_cells <= 1:
        return node_potential.to(original_device)

    interior_count = num_cells - 1
    main = -2.0 * torch.ones(interior_count, device=solve_device, dtype=rhs_rho.dtype)
    matrix = torch.diag(main)
    if interior_count > 1:
        off = torch.ones(interior_count - 1, device=solve_device, dtype=rhs_rho.dtype)
        matrix = matrix + torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)

    nodal_rho = 0.5 * (rhs_rho[:, :-1] + rhs_rho[:, 1:])
    rhs = -(dx**2 / permittivity) * nodal_rho
    rhs[:, 0] -= left_bc
    rhs[:, -1] -= right_bc
    solution = torch.linalg.solve(matrix, rhs.transpose(0, 1)).transpose(0, 1)
    node_potential[:, 1:-1] = solution
    return node_potential.to(original_device)


def charge_budget_residual_torch(
    current_electron: torch.Tensor,
    current_ion: torch.Tensor,
    next_electron: torch.Tensor,
    next_ion: torch.Tensor,
    electron_flux: torch.Tensor,
    ion_flux: torch.Tensor,
    dt: float,
    dx: float,
) -> torch.Tensor:
    current_charge = torch.sum(current_ion - current_electron, dim=-1) * dx
    next_charge = torch.sum(next_ion - next_electron, dim=-1) * dx
    boundary_charge_flux = (ion_flux[:, -1] - electron_flux[:, -1]) - (ion_flux[:, 0] - electron_flux[:, 0])
    return next_charge - current_charge + dt * boundary_charge_flux


def conservative_predict_next_detailed(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor | dict[str, float]]:
    electron = inputs[:, :, FEATURE_ELECTRON_DENSITY]
    ion = inputs[:, :, FEATURE_ION_DENSITY]
    node_potential = extract_node_potential_from_inputs(inputs)
    dx = config.grid.length / config.grid.num_cells
    face_field = compute_face_electric_field_torch(node_potential, dx)
    electron_flux = compute_face_flux_torch(
        electron,
        face_field,
        mobility=config.physics.electron_mobility,
        diffusivity=config.physics.electron_diffusivity,
        dx=dx,
        charge_sign=-1.0,
    )
    ion_flux = compute_face_flux_torch(
        ion,
        face_field,
        mobility=config.physics.ion_mobility,
        diffusivity=config.physics.ion_diffusivity,
        dx=dx,
        charge_sign=1.0,
    )
    correction = config.model.correction_scale * torch.tanh(model(inputs))
    electron_flux = electron_flux + correction[:, :, 0]
    ion_flux = ion_flux + correction[:, :, 1]
    raw_next_electron = electron - config.time.dt * (electron_flux[:, 1:] - electron_flux[:, :-1]) / dx
    raw_next_ion = ion - config.time.dt * (ion_flux[:, 1:] - ion_flux[:, :-1]) / dx
    electron_flux, electron_diagnostics = limit_face_fluxes_for_positivity_torch(electron, electron_flux, config.time.dt, dx)
    ion_flux, ion_diagnostics = limit_face_fluxes_for_positivity_torch(ion, ion_flux, config.time.dt, dx)
    next_electron, electron_floor_diagnostics = conservative_update_torch_detailed(
        electron, electron_flux, config.time.dt, dx
    )
    next_ion, ion_floor_diagnostics = conservative_update_torch_detailed(
        ion, ion_flux, config.time.dt, dx
    )
    rho = next_ion - next_electron
    next_nodes = solve_poisson_torch(
        rho,
        dx=dx,
        permittivity=config.physics.permittivity,
        left_bc=config.physics.left_potential,
        right_bc=config.physics.right_potential,
    )
    next_potential_cc = 0.5 * (next_nodes[:, :-1] + next_nodes[:, 1:])
    prediction = torch.stack([next_electron, next_ion, next_potential_cc], dim=-1)
    diagnostics = {
        "electron_limiter_fraction": electron_diagnostics["limiter_fraction"],
        "electron_limiter_min_theta": electron_diagnostics["limiter_min_theta"],
        "electron_limiter_mean_theta": electron_diagnostics["limiter_mean_theta"],
        "ion_limiter_fraction": ion_diagnostics["limiter_fraction"],
        "ion_limiter_min_theta": ion_diagnostics["limiter_min_theta"],
        "ion_limiter_mean_theta": ion_diagnostics["limiter_mean_theta"],
        "electron_floor_correction_fraction": electron_floor_diagnostics["floor_correction_fraction"],
        "electron_floor_deficit_mean": electron_floor_diagnostics["floor_deficit_mean"],
        "electron_floor_deficit_max": electron_floor_diagnostics["floor_deficit_max"],
        "electron_floor_final_clamp_fraction": electron_floor_diagnostics["floor_final_clamp_fraction"],
        "electron_floor_final_clamp_mass_mean": electron_floor_diagnostics["floor_final_clamp_mass_mean"],
        "electron_floor_mass_change_mean_abs": electron_floor_diagnostics["floor_mass_change_mean_abs"],
        "ion_floor_correction_fraction": ion_floor_diagnostics["floor_correction_fraction"],
        "ion_floor_deficit_mean": ion_floor_diagnostics["floor_deficit_mean"],
        "ion_floor_deficit_max": ion_floor_diagnostics["floor_deficit_max"],
        "ion_floor_final_clamp_fraction": ion_floor_diagnostics["floor_final_clamp_fraction"],
        "ion_floor_final_clamp_mass_mean": ion_floor_diagnostics["floor_final_clamp_mass_mean"],
        "ion_floor_mass_change_mean_abs": ion_floor_diagnostics["floor_mass_change_mean_abs"],
    }
    diagnostics.update(raw_positivity_diagnostics(torch.stack([raw_next_electron, raw_next_ion], dim=-1)))
    return {
        "prediction": prediction,
        "electron_flux": electron_flux,
        "ion_flux": ion_flux,
        "diagnostics": diagnostics,
        "raw_next_electron": raw_next_electron,
        "raw_next_ion": raw_next_ion,
    }


def conservative_predict_next_with_fluxes(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    detailed = conservative_predict_next_detailed(model, inputs, config)
    return (
        detailed["prediction"],
        detailed["electron_flux"],
        detailed["ion_flux"],
        detailed["diagnostics"],
    )


def conservative_predict_next(model: torch.nn.Module, inputs: torch.Tensor, config: ExperimentConfig) -> torch.Tensor:
    prediction, _, _, _ = conservative_predict_next_with_fluxes(model, inputs, config)
    return prediction


def direct_predict_next_with_aux(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    current = torch.stack(
        [
            inputs[:, :, FEATURE_ELECTRON_DENSITY],
            inputs[:, :, FEATURE_ION_DENSITY],
            extract_cell_center_potential_from_inputs(inputs),
        ],
        dim=-1,
    )
    raw_prediction = current + model(inputs)
    next_electron = torch.clamp_min(raw_prediction[:, :, 0], 0.0)
    next_ion = torch.clamp_min(raw_prediction[:, :, 1], 0.0)
    next_potential_cc = raw_prediction[:, :, 2]
    prediction = torch.stack([next_electron, next_ion, next_potential_cc], dim=-1)
    return prediction, raw_prediction


def direct_predict_next_poisson_recomputed_with_aux(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction, raw_prediction = direct_predict_next_with_aux(model, inputs, config)
    dx = config.grid.length / config.grid.num_cells
    rho = prediction[:, :, 1] - prediction[:, :, 0]
    next_nodes = solve_poisson_torch(
        rho,
        dx=dx,
        permittivity=config.physics.permittivity,
        left_bc=config.physics.left_potential,
        right_bc=config.physics.right_potential,
    )
    next_potential_cc = 0.5 * (next_nodes[:, :-1] + next_nodes[:, 1:])
    return torch.stack([prediction[:, :, 0], prediction[:, :, 1], next_potential_cc], dim=-1), raw_prediction


def direct_predict_next_charge_projected_with_aux(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction, raw_prediction = direct_predict_next_with_aux(model, inputs, config)
    electron = prediction[:, :, 0]
    ion = prediction[:, :, 1]
    current_charge = torch.sum(
        inputs[:, :, FEATURE_ION_DENSITY] - inputs[:, :, FEATURE_ELECTRON_DENSITY],
        dim=-1,
        keepdim=True,
    )
    predicted_charge = torch.sum(ion - electron, dim=-1, keepdim=True)
    charge_excess = predicted_charge - current_charge
    correction = charge_excess / electron.shape[1]
    electron = electron + torch.clamp_min(correction, 0.0)
    ion = ion + torch.clamp_min(-correction, 0.0)
    return torch.stack([electron, ion, prediction[:, :, 2]], dim=-1), raw_prediction


def direct_predict_next(model: torch.nn.Module, inputs: torch.Tensor, config: ExperimentConfig) -> torch.Tensor:
    prediction, _ = direct_predict_next_with_aux(model, inputs, config)
    return prediction


def direct_predict_next_poisson_recomputed(
    model: torch.nn.Module, inputs: torch.Tensor, config: ExperimentConfig
) -> torch.Tensor:
    prediction, _ = direct_predict_next_poisson_recomputed_with_aux(model, inputs, config)
    return prediction


def direct_predict_next_charge_projected(
    model: torch.nn.Module, inputs: torch.Tensor, config: ExperimentConfig
) -> torch.Tensor:
    prediction, _ = direct_predict_next_charge_projected_with_aux(model, inputs, config)
    return prediction


def build_predictor(kind: str) -> Callable[[torch.nn.Module, torch.Tensor, ExperimentConfig], torch.Tensor]:
    if kind == "conservative":
        return conservative_predict_next
    if kind == "baseline":
        return direct_predict_next
    if kind == "baseline_poisson":
        return direct_predict_next_poisson_recomputed
    if kind == "baseline_charge_projected":
        return direct_predict_next_charge_projected
    raise ValueError(f"Unknown predictor kind: {kind}")
