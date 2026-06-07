import numpy as np
import torch

from pinn_plasma.config import (
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
    GridConfig,
    ModelConfig,
    PhysicsConfig,
    TimeConfig,
    TrainingConfig,
)
from pinn_plasma.dataset import generate_dataset, state_to_features
from pinn_plasma.grid import Grid1D
from pinn_plasma.simulator import ReferenceSheathSimulator
from pinn_plasma.torch_backend import extract_node_potential_from_inputs


def test_generate_dataset_produces_expected_shapes():
    config = ExperimentConfig(
        seed=3,
        device="cpu",
        grid=GridConfig(num_cells=8, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=6),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.4,
            electron_diffusivity=1.0,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-3.0,
        ),
        dataset=DatasetConfig(num_trajectories=2, warmup_steps=1),
        model=ModelConfig(hidden_size=16, num_layers=2),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=3),
    )

    dataset = generate_dataset(config)

    assert dataset.inputs.ndim == 3
    assert dataset.targets.ndim == 3
    assert dataset.metadata["num_trajectories"] == 2
    assert dataset.metadata["num_channels"] == 7
    assert dataset.metadata["total_supervised_samples"] == 12
    assert dataset.metadata["formal_ready"] is False


def test_state_features_preserve_exact_node_potential():
    grid = Grid1D(num_cells=8, length=1.0)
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
    state = simulator.initial_state(seed=4)
    features = state_to_features(state, grid)
    reconstructed = extract_node_potential_from_inputs(torch.from_numpy(features).float().unsqueeze(0))[0].numpy()
    assert np.allclose(reconstructed, state.potential)
