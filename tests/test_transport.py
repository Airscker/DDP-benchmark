import numpy as np

from pinn_plasma.physics import compute_face_drift_diffusion_flux
from pinn_plasma.transport import (
    apply_conservative_update,
    enforce_density_floor,
    limit_face_fluxes_for_positivity,
)


def test_conservative_update_preserves_total_mass():
    density = np.array([1.0, 2.0, 3.0])
    face_flux = np.array([0.0, 0.1, -0.2, 0.0])
    updated = apply_conservative_update(density, face_flux, dt=0.5, dx=1.0)
    assert np.isclose(updated.sum(), density.sum())


def test_flux_limiter_preserves_nonnegativity():
    density = np.array([0.05, 0.01])
    face_flux = np.array([0.0, 1.0, 0.0])
    limited = limit_face_fluxes_for_positivity(density, face_flux, dt=0.1, dx=1.0)
    updated = apply_conservative_update(density, limited, dt=0.1, dx=1.0)
    assert np.all(updated >= -1.0e-12)


def test_flux_limiter_scales_boundary_outflow():
    density = np.array([0.01, 1.0])
    face_flux = np.array([-1.0, 0.0, 0.0])
    limited = limit_face_fluxes_for_positivity(density, face_flux, dt=0.1, dx=1.0)
    updated = apply_conservative_update(density, limited, dt=0.1, dx=1.0)
    assert np.all(updated >= -1.0e-12)
    assert np.isclose(limited[0], -0.1)


def test_boundary_flux_corrections_are_preserved():
    density = np.ones(3)
    face_field = np.zeros(4)
    correction = np.array([0.2, 0.0, 0.0, -0.1])
    flux = compute_face_drift_diffusion_flux(
        density=density,
        face_field=face_field,
        mobility=0.0,
        diffusivity=0.0,
        dx=1.0,
        charge_sign=1.0,
        correction=correction,
    )
    assert np.allclose(flux, correction)


def test_density_floor_preserves_total_mass_when_clipping_tiny_negative():
    density = np.array([-1.0e-6, 0.4, 0.6])
    corrected = enforce_density_floor(density)
    assert np.all(corrected >= 0.0)
    assert np.isclose(corrected.sum(), density.sum())
