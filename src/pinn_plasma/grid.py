from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid1D:
    num_cells: int
    length: float

    def __post_init__(self) -> None:
        if self.num_cells <= 0:
            raise ValueError("num_cells must be positive")
        if self.length <= 0.0:
            raise ValueError("length must be positive")

    @property
    def dx(self) -> float:
        return self.length / self.num_cells

    @property
    def node_positions(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.num_cells + 1)

    @property
    def face_positions(self) -> np.ndarray:
        return self.node_positions

    @property
    def cell_centers(self) -> np.ndarray:
        return 0.5 * (self.node_positions[:-1] + self.node_positions[1:])
