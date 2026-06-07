from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import PhysicsConfig, ReferenceConfig
from .grid import Grid1D
from .physics import (
    compute_cell_electric_field,
    compute_charge_density,
    compute_face_drift_diffusion_flux,
    compute_face_electric_field,
)
from .poisson import solve_poisson_dirichlet
from .transport import apply_conservative_update, limit_face_fluxes_for_positivity


@dataclass
class SheathState:
    electron_density: np.ndarray
    ion_density: np.ndarray
    potential: np.ndarray
    electric_field: np.ndarray


def build_reference_grid(grid: Grid1D, reference: ReferenceConfig) -> Grid1D:
    if reference.teacher_grid_factor <= 0:
        raise ValueError("reference.teacher_grid_factor must be positive")
    return Grid1D(num_cells=grid.num_cells * reference.teacher_grid_factor, length=grid.length)


def project_state_to_grid(
    state: SheathState,
    source_grid: Grid1D,
    target_grid: Grid1D,
    physics: PhysicsConfig,
) -> SheathState:
    if source_grid.length != target_grid.length:
        raise ValueError("source and target grids must span the same physical length")
    if source_grid.num_cells == target_grid.num_cells:
        electron_density = state.electron_density.copy()
        ion_density = state.ion_density.copy()
    else:
        if source_grid.num_cells % target_grid.num_cells != 0:
            raise ValueError("source grid cell count must be an integer multiple of target grid cell count")
        block = source_grid.num_cells // target_grid.num_cells
        electron_density = state.electron_density.reshape(target_grid.num_cells, block).mean(axis=1)
        ion_density = state.ion_density.reshape(target_grid.num_cells, block).mean(axis=1)
    potential = solve_poisson_dirichlet(
        rho=compute_charge_density(ion_density, electron_density),
        dx=target_grid.dx,
        permittivity=physics.permittivity,
        left_bc=physics.left_potential,
        right_bc=physics.right_potential,
    )
    electric_field = compute_cell_electric_field(potential, target_grid.dx)
    return SheathState(
        electron_density=electron_density,
        ion_density=ion_density,
        potential=potential,
        electric_field=electric_field,
    )


class ReferenceSheathSimulator:
    def __init__(self, grid: Grid1D, physics: PhysicsConfig, reference: Optional[ReferenceConfig] = None):
        self.grid = grid
        self.physics = physics
        self.reference = reference or ReferenceConfig()
        if self.physics.species_boundary_condition != "zero_flux":
            raise NotImplementedError(
                "Only species_boundary_condition='zero_flux' is implemented. "
                "Wall collection/emission sheath boundary physics is not implemented yet."
            )

    def initial_state(self, seed: int = 0) -> SheathState:
        rng = np.random.default_rng(seed)
        amplitude = self.reference.initial_profile_amplitude
        noise = self.reference.initial_noise_amplitude
        density_floor = self.reference.minimum_density
        base_electron = 1.0 + amplitude * np.sin(2.0 * np.pi * self.grid.cell_centers / self.grid.length)
        base_ion = 1.0 - amplitude * np.sin(2.0 * np.pi * self.grid.cell_centers / self.grid.length)
        electron_density = np.clip(base_electron + noise * rng.standard_normal(self.grid.num_cells), density_floor, None)
        ion_density = np.clip(base_ion + noise * rng.standard_normal(self.grid.num_cells), density_floor, None)
        potential = self._solve_potential(ion_density, electron_density)
        electric_field = compute_cell_electric_field(potential, self.grid.dx)
        return SheathState(
            electron_density=electron_density,
            ion_density=ion_density,
            potential=potential,
            electric_field=electric_field,
        )

    def _solve_potential(self, ion_density: np.ndarray, electron_density: np.ndarray) -> np.ndarray:
        rho = compute_charge_density(ion_density, electron_density)
        return solve_poisson_dirichlet(
            rho=rho,
            dx=self.grid.dx,
            permittivity=self.physics.permittivity,
            left_bc=self.physics.left_potential,
            right_bc=self.physics.right_potential,
        )

    def _hidden_face_flux_correction(
        self,
        density: np.ndarray,
        face_field: np.ndarray,
        species_weight: float,
    ) -> np.ndarray:
        correction = np.zeros(density.shape[0] + 1, dtype=float)
        if self.reference.hidden_flux_scale == 0.0 or density.shape[0] <= 1:
            return correction
        density_face = 0.5 * (density[:-1] + density[1:])
        density_grad = (density[1:] - density[:-1]) / self.grid.dx
        field_mix = np.tanh(face_field[1:-1])
        correction[1:-1] = (
            self.reference.hidden_flux_scale * species_weight * density_face * density_grad * field_mix
        )
        return correction

    def step(
        self,
        state: SheathState,
        dt: float,
        electron_flux_correction: Optional[np.ndarray] = None,
        ion_flux_correction: Optional[np.ndarray] = None,
    ) -> SheathState:
        face_field = compute_face_electric_field(state.potential, self.grid.dx)
        electron_flux = compute_face_drift_diffusion_flux(
            state.electron_density,
            face_field,
            mobility=self.physics.electron_mobility,
            diffusivity=self.physics.electron_diffusivity,
            dx=self.grid.dx,
            charge_sign=-1.0,
            correction=(
                self._hidden_face_flux_correction(state.electron_density, face_field, species_weight=1.0)
                if electron_flux_correction is None
                else electron_flux_correction
                + self._hidden_face_flux_correction(state.electron_density, face_field, species_weight=1.0)
            ),
        )
        ion_flux = compute_face_drift_diffusion_flux(
            state.ion_density,
            face_field,
            mobility=self.physics.ion_mobility,
            diffusivity=self.physics.ion_diffusivity,
            dx=self.grid.dx,
            charge_sign=1.0,
            correction=(
                self._hidden_face_flux_correction(state.ion_density, face_field, species_weight=-0.6)
                if ion_flux_correction is None
                else ion_flux_correction
                + self._hidden_face_flux_correction(state.ion_density, face_field, species_weight=-0.6)
            ),
        )

        electron_flux = limit_face_fluxes_for_positivity(state.electron_density, electron_flux, dt, self.grid.dx)
        ion_flux = limit_face_fluxes_for_positivity(state.ion_density, ion_flux, dt, self.grid.dx)

        electron_density = apply_conservative_update(state.electron_density, electron_flux, dt, self.grid.dx)
        ion_density = apply_conservative_update(state.ion_density, ion_flux, dt, self.grid.dx)
        electron_density = np.clip(electron_density, 0.0, None)
        ion_density = np.clip(ion_density, 0.0, None)

        potential = self._solve_potential(ion_density, electron_density)
        electric_field = compute_cell_electric_field(potential, self.grid.dx)
        return SheathState(
            electron_density=electron_density,
            ion_density=ion_density,
            potential=potential,
            electric_field=electric_field,
        )

    def rollout(self, state: SheathState, dt: float, num_steps: int) -> Dict[str, np.ndarray]:
        trajectory_electron: List[np.ndarray] = []
        trajectory_ion: List[np.ndarray] = []
        trajectory_potential: List[np.ndarray] = []
        charge_error: List[float] = []
        min_density: List[float] = []

        current = state
        initial_charge = np.sum(current.ion_density - current.electron_density) * self.grid.dx

        for _ in range(num_steps):
            current = self.step(current, dt=dt)
            trajectory_electron.append(current.electron_density.copy())
            trajectory_ion.append(current.ion_density.copy())
            trajectory_potential.append(current.potential.copy())
            total_charge = np.sum(current.ion_density - current.electron_density) * self.grid.dx
            charge_error.append(total_charge - initial_charge)
            min_density.append(min(float(current.electron_density.min()), float(current.ion_density.min())))

        return {
            "electron_density": np.stack(trajectory_electron, axis=0),
            "ion_density": np.stack(trajectory_ion, axis=0),
            "potential": np.stack(trajectory_potential, axis=0),
            "charge_error": np.asarray(charge_error),
            "min_density": np.asarray(min_density),
        }
