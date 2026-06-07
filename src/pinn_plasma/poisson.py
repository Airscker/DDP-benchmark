from __future__ import annotations

import numpy as np


def solve_poisson_dirichlet(
    rho: np.ndarray,
    dx: float,
    permittivity: float,
    left_bc: float,
    right_bc: float,
) -> np.ndarray:
    rho = np.asarray(rho, dtype=float)
    num_cells = rho.shape[0]
    num_nodes = num_cells + 1

    if num_cells == 0:
        return np.array([left_bc, right_bc], dtype=float)

    interior_count = max(num_nodes - 2, 0)
    phi = np.empty(num_nodes, dtype=float)
    phi[0] = left_bc
    phi[-1] = right_bc

    if interior_count == 0:
        return phi

    main = -2.0 * np.ones(interior_count, dtype=float)
    off = np.ones(interior_count - 1, dtype=float)
    matrix = np.diag(main)
    if interior_count > 1:
        matrix += np.diag(off, k=1) + np.diag(off, k=-1)

    nodal_rho = 0.5 * (rho[:-1] + rho[1:])
    rhs = -(dx**2 / permittivity) * nodal_rho
    rhs[0] -= left_bc
    rhs[-1] -= right_bc

    phi[1:-1] = np.linalg.solve(matrix, rhs)
    return phi
