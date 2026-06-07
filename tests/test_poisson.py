import numpy as np

from pinn_plasma.grid import Grid1D
from pinn_plasma.poisson import solve_poisson_dirichlet


def test_grid_has_expected_spacing():
    grid = Grid1D(num_cells=4, length=2.0)
    assert np.isclose(grid.dx, 0.5)
    assert grid.face_positions.shape == (5,)


def test_poisson_respects_dirichlet_boundaries():
    grid = Grid1D(num_cells=8, length=1.0)
    rho = np.zeros(grid.num_cells)
    phi = solve_poisson_dirichlet(
        rho=rho,
        dx=grid.dx,
        permittivity=1.0,
        left_bc=0.0,
        right_bc=-2.0,
    )
    assert np.isclose(phi[0], 0.0)
    assert np.isclose(phi[-1], -2.0)
