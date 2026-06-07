from __future__ import annotations

from typing import Optional

import numpy as np


def compute_charge_density(
    ion_density: np.ndarray,
    electron_density: np.ndarray,
) -> np.ndarray:
    return np.asarray(ion_density, dtype=float) - np.asarray(electron_density, dtype=float)


def compute_cell_electric_field(potential: np.ndarray, dx: float) -> np.ndarray:
    potential = np.asarray(potential, dtype=float)
    return -(potential[1:] - potential[:-1]) / dx


def compute_face_electric_field(potential: np.ndarray, dx: float) -> np.ndarray:
    cell_field = compute_cell_electric_field(potential, dx)
    face_field = np.zeros(cell_field.shape[0] + 1, dtype=float)
    face_field[0] = cell_field[0]
    face_field[-1] = cell_field[-1]
    if cell_field.shape[0] > 1:
        face_field[1:-1] = 0.5 * (cell_field[:-1] + cell_field[1:])
    return face_field


def compute_face_drift_diffusion_flux(
    density: np.ndarray,
    face_field: np.ndarray,
    mobility: float,
    diffusivity: float,
    dx: float,
    charge_sign: float,
    correction: Optional[np.ndarray] = None,
) -> np.ndarray:
    density = np.asarray(density, dtype=float)
    face_flux = np.zeros(density.shape[0] + 1, dtype=float)
    if density.shape[0] <= 1:
        return face_flux

    density_face = 0.5 * (density[:-1] + density[1:])
    density_grad = (density[1:] - density[:-1]) / dx
    drift_flux = charge_sign * mobility * density_face * face_field[1:-1]
    diffusion_flux = -diffusivity * density_grad
    face_flux[1:-1] = drift_flux + diffusion_flux
    if correction is not None:
        face_flux = face_flux + np.asarray(correction, dtype=float)
    return face_flux
