import numpy as np

from pinn_plasma.config import PhysicsConfig
from pinn_plasma.grid import Grid1D
from pinn_plasma.simulator import ReferenceSheathSimulator


def test_reference_step_preserves_nonnegative_densities():
    grid = Grid1D(num_cells=16, length=1.0)
    physics = PhysicsConfig(
        electron_mobility=1.0,
        ion_mobility=0.4,
        electron_diffusivity=1.0,
        ion_diffusivity=0.2,
        permittivity=1.0,
        left_potential=0.0,
        right_potential=-3.0,
    )
    simulator = ReferenceSheathSimulator(grid=grid, physics=physics)
    state = simulator.initial_state()
    stepped = simulator.step(state, dt=1.0e-3)
    assert np.all(stepped.electron_density >= 0.0)
    assert np.all(stepped.ion_density >= 0.0)


def test_reference_rollout_tracks_charge_budget():
    grid = Grid1D(num_cells=12, length=1.0)
    physics = PhysicsConfig(
        electron_mobility=1.0,
        ion_mobility=0.5,
        electron_diffusivity=1.0,
        ion_diffusivity=0.25,
        permittivity=1.0,
        left_potential=0.0,
        right_potential=-2.0,
    )
    simulator = ReferenceSheathSimulator(grid=grid, physics=physics)
    state = simulator.initial_state()
    rollout = simulator.rollout(state, dt=5.0e-4, num_steps=10)
    assert rollout["charge_error"].shape == (10,)
