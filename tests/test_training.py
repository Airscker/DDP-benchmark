import json

import numpy as np
import pytest
import torch

from pinn_plasma.config import (
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
    GridConfig,
    ModelConfig,
    PhysicsConfig,
    ReferenceConfig,
    TimeConfig,
    TrainingConfig,
    summarize_experiment_config,
)
from pinn_plasma.dataset import PlasmaDataset, generate_dataset, split_dataset
from pinn_plasma.evaluate import build_evaluation_summary, evaluate_one_step
from pinn_plasma.losses import conservation_penalty, positivity_penalty, supervised_rollout_loss
from pinn_plasma.models import ConservativeFluxModel
from pinn_plasma.train import (
    build_model,
    build_rollout_start_indices,
    predicted_state_to_features,
    train_baseline_model,
)
from pinn_plasma.torch_backend import (
    conservative_update_torch_detailed,
    conservative_predict_next,
    conservative_predict_next_detailed,
    conservative_predict_next_with_fluxes,
    direct_predict_next_charge_projected_with_aux,
    direct_predict_next_poisson_recomputed_with_aux,
    direct_predict_next_with_aux,
    raw_positivity_diagnostics,
)


def test_conservation_penalty_zero_for_balanced_charge():
    electron = torch.ones(2, 4)
    ion = torch.ones(2, 4)
    penalty = conservation_penalty(electron, ion)
    assert torch.isclose(penalty, torch.tensor(0.0))


def test_split_dataset_keeps_validation_nonempty():
    dataset = PlasmaDataset(
        inputs=torch.zeros(2, 4, 7).numpy(),
        targets=torch.zeros(2, 4, 3).numpy(),
        metadata={},
    )
    train, val = split_dataset(dataset, validation_fraction=0.2)
    assert train.inputs.shape[0] == 1
    assert val.inputs.shape[0] == 1


def test_conservative_predict_next_preserves_charge_with_positivity_limiting():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=2, correction_scale=1.0),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class DummyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1] + 1, 2)
            output[:, 1, 0] = 10.0
            return output

    inputs = torch.tensor(
        [[[0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.25], [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.75]]]
    )
    prediction = conservative_predict_next(DummyModel(), inputs, config)
    current_charge = torch.sum(inputs[:, :, 1] - inputs[:, :, 0], dim=-1)
    next_charge = torch.sum(prediction[:, :, 1] - prediction[:, :, 0], dim=-1)
    assert torch.allclose(next_charge, current_charge)
    assert torch.all(prediction[:, :, :2] >= 0.0)


def test_conservative_predict_next_reports_limiter_activity():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=2, correction_scale=1.0),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class DummyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1] + 1, 2)
            output[:, 1, 0] = 10.0
            return output

    inputs = torch.tensor(
        [[[0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.25], [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.75]]]
    )
    _, _, _, diagnostics = conservative_predict_next_with_fluxes(DummyModel(), inputs, config)
    assert diagnostics["electron_limiter_fraction"] > 0.0
    assert diagnostics["electron_limiter_min_theta"] < 1.0
    assert diagnostics["ion_limiter_fraction"] == 0.0


def test_conservative_predict_next_floors_tiny_negative_densities():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=2, correction_scale=1.0),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class TinyNegativeFluxModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1] + 1, 2)
            output[:, 1, 0] = 1.0e-6
            return output

    inputs = torch.tensor(
        [[[1.0e-7, 0.2, 0.0, 0.0, 0.0, 0.0, 0.25], [1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.75]]],
        dtype=torch.float32,
    )
    prediction = conservative_predict_next(TinyNegativeFluxModel(), inputs, config)
    assert torch.all(prediction[:, :, :2] >= 0.0)

    detailed = conservative_predict_next_detailed(TinyNegativeFluxModel(), inputs, config)
    raw_species = torch.stack([detailed["raw_next_electron"], detailed["raw_next_ion"]], dim=-1)
    assert positivity_penalty(raw_species) > 0.0
    assert detailed["diagnostics"]["raw_negative_fraction"] > 0.0


def test_direct_predict_next_with_aux_exposes_negative_raw_densities():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=4, correction_scale=1.0),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class DummyBaseline(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1], 3)
            output[:, :, 0] = -0.5
            return output

    inputs = torch.tensor(
        [[[0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.25], [0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.75]]],
        dtype=torch.float32,
    )
    prediction, raw_prediction = direct_predict_next_with_aux(DummyBaseline(), inputs, config)
    assert torch.all(prediction[:, :, :2] >= 0.0)
    assert positivity_penalty(raw_prediction[:, :, :2]) > 0.0


def test_direct_charge_projected_prediction_preserves_current_charge():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=4),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class ChargeBiasedBaseline(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1], 3)
            output[:, :, 1] = 0.5
            return output

    inputs = torch.tensor(
        [[[0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.25], [0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.75]]],
        dtype=torch.float32,
    )
    prediction, _ = direct_predict_next_charge_projected_with_aux(ChargeBiasedBaseline(), inputs, config)
    current_charge = torch.sum(inputs[:, :, 1] - inputs[:, :, 0], dim=-1)
    projected_charge = torch.sum(prediction[:, :, 1] - prediction[:, :, 0], dim=-1)
    assert torch.allclose(projected_charge, current_charge)
    assert torch.all(prediction[:, :, :2] >= 0.0)


def test_direct_poisson_recomputed_prediction_uses_density_charge_for_potential():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=4),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class PotentialBiasedBaseline(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1], 3)
            output[:, :, 2] = 100.0
            return output

    inputs = torch.tensor(
        [[[0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.25], [0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.75]]],
        dtype=torch.float32,
    )
    prediction, raw_prediction = direct_predict_next_poisson_recomputed_with_aux(
        PotentialBiasedBaseline(), inputs, config
    )
    assert torch.max(torch.abs(raw_prediction[:, :, 2])) > 1.0
    assert torch.allclose(prediction[:, :, 2], torch.zeros_like(prediction[:, :, 2]))


def test_raw_positivity_diagnostics_reports_negative_activity():
    raw_species = torch.tensor(
        [[[-0.2, 0.3], [0.1, -0.4]]],
        dtype=torch.float32,
    )
    diagnostics = raw_positivity_diagnostics(raw_species)
    assert diagnostics["raw_negative_fraction"] > 0.0
    assert diagnostics["raw_negative_mean_magnitude"] > 0.0
    assert diagnostics["raw_negative_max_magnitude"] == pytest.approx(0.4)
    assert diagnostics["raw_min_density"] == pytest.approx(-0.4)
    assert diagnostics["raw_electron_negative_fraction"] > 0.0
    assert diagnostics["raw_ion_negative_fraction"] > 0.0


def test_conservative_update_reports_floor_safeguard_activity():
    density = torch.tensor([[0.1, 1.0]], dtype=torch.float32)
    face_flux = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
    updated, diagnostics = conservative_update_torch_detailed(density, face_flux, dt=1.0, dx=1.0)

    assert torch.all(updated >= 0.0)
    assert diagnostics["floor_correction_fraction"] > 0.0
    assert diagnostics["floor_deficit_mean"] > 0.0
    assert diagnostics["floor_mass_change_mean_abs"] == pytest.approx(0.0)


def test_build_rollout_start_indices_stays_inside_trajectories():
    starts = build_rollout_start_indices(num_samples=12, steps_per_trajectory=4, rollout_horizon=3)
    assert starts.tolist() == [0, 1, 4, 5, 8, 9]


def test_predicted_state_to_features_is_differentiable():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=3, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-1.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=2),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )
    prediction = torch.tensor(
        [[[0.9, 1.1, -0.1], [1.0, 1.0, -0.5], [1.1, 0.9, -0.9]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    features = predicted_state_to_features(prediction, config)
    assert features.shape == (1, 3, 7)
    loss = features.sum()
    loss.backward()
    assert prediction.grad is not None


def test_conservative_predictor_supports_backward_pass():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=4, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.4,
            electron_diffusivity=0.8,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-1.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=8, num_layers=2, correction_scale=0.1),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )
    model = ConservativeFluxModel(num_channels=7, hidden_size=8, num_layers=2)
    inputs = torch.rand(2, 4, 7)
    inputs[:, :, 2] = torch.tensor([[0.0, -0.2, -0.4, -0.7], [0.0, -0.1, -0.3, -0.6]])
    inputs[:, :, 3] = torch.tensor([[-0.2, -0.4, -0.7, -1.0], [-0.1, -0.3, -0.6, -1.0]])
    prediction, _, _, _ = conservative_predict_next_with_fluxes(model, inputs, config)
    target = torch.zeros_like(prediction)
    loss = supervised_rollout_loss(prediction, target)
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert all(grad is not None for grad in grads)


def test_conservative_predictor_supports_backward_pass_on_mps():
    if not torch.backends.mps.is_available():
        return

    config = ExperimentConfig(
        seed=0,
        device="mps",
        grid=GridConfig(num_cells=4, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.4,
            electron_diffusivity=0.8,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-1.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=8, num_layers=2, correction_scale=0.1),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )
    model = ConservativeFluxModel(num_channels=7, hidden_size=8, num_layers=2).to("mps")
    inputs = torch.rand(2, 4, 7, device="mps")
    inputs[:, :, 2] = torch.tensor([[0.0, -0.2, -0.4, -0.7], [0.0, -0.1, -0.3, -0.6]], device="mps")
    inputs[:, :, 3] = torch.tensor([[-0.2, -0.4, -0.7, -1.0], [-0.1, -0.3, -0.6, -1.0]], device="mps")
    prediction, _, _, _ = conservative_predict_next_with_fluxes(model, inputs, config)
    target = torch.zeros_like(prediction)
    loss = supervised_rollout_loss(prediction, target)
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert all(grad is not None for grad in grads)


def test_evaluation_summary_records_boundary_assumption():
    config = ExperimentConfig(
        seed=1,
        device="cpu",
        grid=GridConfig(num_cells=8, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=4),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.5,
            electron_diffusivity=1.0,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-3.0,
            species_boundary_condition="zero_flux",
        ),
        dataset=DatasetConfig(num_trajectories=2, warmup_steps=1),
        model=ModelConfig(hidden_size=8, num_layers=2),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=2),
    )
    summary = build_evaluation_summary(
        conservative_metrics={"rollout_mse": 0.1},
        baseline_metrics={"rollout_mse": 0.2},
        config=config,
        dataset_metadata={"formal_ready": True, "total_supervised_samples": 2048},
    )
    assert summary["metadata"]["species_boundary_condition"] == "zero_flux"
    assert "wall physics" in summary["metadata"]["boundary_condition_note"].lower()
    assert summary["metadata"]["dataset_formal_ready"] is True
    assert summary["metadata"]["dataset_total_supervised_samples"] == 2048
    assert summary["metadata"]["experiment_formal_ready"] is False
    assert any("below 50" in warning for warning in summary["metadata"]["experiment_config_warnings"])


def test_evaluate_one_step_includes_baseline_raw_negativity_diagnostics():
    config = ExperimentConfig(
        seed=0,
        device="cpu",
        grid=GridConfig(num_cells=2, length=1.0),
        time=TimeConfig(dt=1.0, num_steps=1),
        physics=PhysicsConfig(
            electron_mobility=0.0,
            ion_mobility=0.0,
            electron_diffusivity=0.0,
            ion_diffusivity=0.0,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=0.0,
        ),
        dataset=DatasetConfig(num_trajectories=1, warmup_steps=0),
        model=ModelConfig(hidden_size=4, num_layers=2),
        training=TrainingConfig(batch_size=1, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=1),
    )

    class DummyBaseline(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = torch.zeros(x.shape[0], x.shape[1], 3)
            output[:, :, 0] = -0.5
            return output

    dataset = PlasmaDataset(
        inputs=torch.tensor(
            [[[0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.25], [0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.75]]],
            dtype=torch.float32,
        ).numpy(),
        targets=torch.zeros(1, 2, 3).numpy(),
        metadata={},
    )
    metrics = evaluate_one_step(DummyBaseline(), dataset, config, kind="baseline")
    assert metrics["raw_negative_fraction"] > 0.0
    assert metrics["raw_negative_max_magnitude"] > 0.0
    assert metrics["raw_min_density"] < 0.0


def test_generate_dataset_supports_hidden_teacher_flux_benchmark():
    base_config = ExperimentConfig(
        seed=11,
        device="cpu",
        grid=GridConfig(num_cells=4, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=3),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.4,
            electron_diffusivity=0.8,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-2.0,
        ),
        reference=ReferenceConfig(
            teacher_grid_factor=2,
            hidden_flux_scale=0.2,
            initial_profile_amplitude=0.15,
            initial_noise_amplitude=0.05,
            minimum_density=1.0e-5,
        ),
        dataset=DatasetConfig(num_trajectories=2, warmup_steps=1),
        model=ModelConfig(hidden_size=8, num_layers=2),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=1),
        evaluation=EvaluationConfig(rollout_steps=4),
    )
    teacher_dataset = generate_dataset(base_config)
    no_teacher_dataset = generate_dataset(
        ExperimentConfig(
            seed=base_config.seed,
            device=base_config.device,
            grid=base_config.grid,
            time=base_config.time,
            physics=base_config.physics,
            reference=ReferenceConfig(
                teacher_grid_factor=1,
                hidden_flux_scale=0.0,
                initial_profile_amplitude=0.15,
                initial_noise_amplitude=0.05,
                minimum_density=1.0e-5,
            ),
            dataset=base_config.dataset,
            model=base_config.model,
            training=base_config.training,
            evaluation=base_config.evaluation,
        )
    )

    assert teacher_dataset.inputs.shape == no_teacher_dataset.inputs.shape
    assert teacher_dataset.targets.shape == no_teacher_dataset.targets.shape
    assert teacher_dataset.metadata["teacher_grid_factor"] == 2
    assert teacher_dataset.metadata["hidden_flux_scale"] == 0.2
    assert not np.allclose(teacher_dataset.targets, no_teacher_dataset.targets)


def test_train_model_writes_detailed_histories_and_logs(tmp_path):
    config = ExperimentConfig(
        seed=2,
        device="cpu",
        grid=GridConfig(num_cells=4, length=1.0),
        time=TimeConfig(dt=1.0e-3, num_steps=2),
        physics=PhysicsConfig(
            electron_mobility=1.0,
            ion_mobility=0.5,
            electron_diffusivity=1.0,
            ion_diffusivity=0.2,
            permittivity=1.0,
            left_potential=0.0,
            right_potential=-1.0,
        ),
        dataset=DatasetConfig(num_trajectories=2, warmup_steps=0, validation_fraction=0.25),
        model=ModelConfig(hidden_size=8, num_layers=2),
        training=TrainingConfig(batch_size=2, learning_rate=1.0e-3, epochs=2),
        evaluation=EvaluationConfig(rollout_steps=1),
    )
    dataset = PlasmaDataset(
        inputs=np.zeros((4, 4, 7), dtype=np.float32),
        targets=np.zeros((4, 4, 3), dtype=np.float32),
        metadata={"num_samples": 4},
    )

    train_baseline_model(config, dataset, tmp_path)

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["history"]["train"]) == 2
    assert "supervised_loss" in summary["history"]["train"][0]
    assert "total_loss" in summary["history"]["val"][0]
    assert (tmp_path / "train.log").exists()
    metrics_lines = (tmp_path / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) >= 2
