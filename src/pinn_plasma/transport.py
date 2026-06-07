from __future__ import annotations

import numpy as np


def enforce_density_floor(
    density: np.ndarray,
    floor: float = 0.0,
) -> np.ndarray:
    density = np.asarray(density, dtype=float)
    floored = np.maximum(density, floor)
    deficit = float(floored.sum() - density.sum())
    if deficit <= 0.0:
        return floored

    available = floored - floor
    total_available = float(available.sum())
    if total_available <= deficit:
        return floored

    corrected = floored - deficit * (available / total_available)
    corrected = np.maximum(corrected, floor)

    residual = float(corrected.sum() - density.sum())
    if residual > 0.0:
        index = int(np.argmax(corrected))
        corrected[index] = max(floor, corrected[index] - residual)
    return corrected


def apply_conservative_update(
    density: np.ndarray,
    face_flux: np.ndarray,
    dt: float,
    dx: float,
) -> np.ndarray:
    density = np.asarray(density, dtype=float)
    face_flux = np.asarray(face_flux, dtype=float)
    divergence = (face_flux[1:] - face_flux[:-1]) / dx
    updated = density - dt * divergence
    return enforce_density_floor(updated)


def limit_face_fluxes_for_positivity(
    density: np.ndarray,
    face_flux: np.ndarray,
    dt: float,
    dx: float,
) -> np.ndarray:
    density = np.asarray(density, dtype=float)
    limited = np.asarray(face_flux, dtype=float).copy()
    num_cells = density.shape[0]

    if num_cells == 0:
        return limited

    outgoing = np.zeros(num_cells, dtype=float)
    outgoing += np.maximum(limited[1:], 0.0)
    outgoing += np.maximum(-limited[:-1], 0.0)
    outgoing_mass = dt * outgoing / dx

    theta = np.ones(num_cells, dtype=float)
    mask = outgoing_mass > density
    safe_outgoing = np.maximum(outgoing_mass[mask], 1.0e-14)
    theta[mask] = density[mask] / safe_outgoing

    if limited[0] < 0.0:
        limited[0] *= theta[0]
    if limited[-1] > 0.0:
        limited[-1] *= theta[-1]

    for face in range(1, num_cells):
        flux = limited[face]
        if flux > 0.0:
            limited[face] *= theta[face - 1]
        elif flux < 0.0:
            limited[face] *= theta[face]

    return limited
