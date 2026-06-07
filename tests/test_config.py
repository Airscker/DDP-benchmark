from pathlib import Path

from pinn_plasma.config import ExperimentConfig, load_config, summarize_experiment_config


def test_load_config_round_trip(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "seed: 7\n"
        "device: mps\n"
        "grid:\n"
        "  num_cells: 16\n"
        "  length: 1.0\n"
        "time:\n"
        "  dt: 1.0e-3\n"
        "  num_steps: 8\n"
        "physics:\n"
        "  electron_mobility: 1.0\n"
        "  ion_mobility: 0.4\n"
        "  electron_diffusivity: 1.0\n"
        "  ion_diffusivity: 0.2\n"
        "  permittivity: 1.0\n"
        "  left_potential: 0.0\n"
        "  right_potential: -3.0\n"
        "dataset:\n"
        "  num_trajectories: 2\n"
        "  warmup_steps: 2\n"
        "model:\n"
        "  hidden_size: 32\n"
        "  num_layers: 2\n"
        "training:\n"
        "  batch_size: 2\n"
        "  learning_rate: 1.0e-3\n"
        "  epochs: 1\n"
        "evaluation:\n"
        "  rollout_steps: 4\n"
    )

    config = load_config(config_path)

    assert isinstance(config, ExperimentConfig)
    assert config.grid.num_cells == 16
    assert config.time.num_steps == 8
    assert config.physics.right_potential == -3.0
    assert config.physics.species_boundary_condition == "zero_flux"


def test_default_config_is_formal_ready():
    config = load_config(Path("configs/10_headline/core_formal.yaml"))
    summary = summarize_experiment_config(config)
    assert summary.total_supervised_samples == 4096
    assert summary.formal_ready is True


def test_formal_harder_regime_configs_are_formal_ready():
    for path in [
        Path("configs/18_harder_regimes/bias_stronger.yaml"),
        Path("configs/18_harder_regimes/stiff_transport_formal.yaml"),
        Path("configs/18_harder_regimes/positivity_stress_formal.yaml"),
    ]:
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_learned_value_v2_configs_are_formal_ready():
    for path in [
        Path("configs/23_learned_value_v2/teacher_flux_formal_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml"),
    ]:
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_generalization_v2_configs_are_formal_ready():
    for path in sorted(Path("configs/31_generalization_v2").glob("*.yaml")):
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_data_regime_v2_configs_have_expected_formal_thresholds():
    expected = {
        "trajectories_004.yaml": False,
        "trajectories_008.yaml": False,
        "trajectories_016.yaml": False,
        "trajectories_032.yaml": True,
        "trajectories_064.yaml": True,
    }
    for name, formal_ready in expected.items():
        path = Path("configs/51_data_regime_v2") / name
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is formal_ready, str(path)


def test_mesh_resolution_v2_configs_are_formal_ready():
    for path in sorted(Path("configs/41_mesh_resolution_v2").glob("*.yaml")):
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_training_duration_v2_configs_have_expected_formal_thresholds():
    expected = {
        "epochs_002.yaml": False,
        "epochs_010.yaml": False,
        "epochs_025.yaml": False,
        "epochs_050.yaml": True,
        "epochs_100.yaml": True,
    }
    for name, formal_ready in expected.items():
        path = Path("configs/61_training_duration_v2") / name
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is formal_ready, str(path)


def test_model_capacity_v2_configs_are_formal_ready():
    for path in sorted(Path("configs/71_model_capacity_v2").glob("*.yaml")):
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_loss_weight_v2_configs_are_formal_ready():
    for path in sorted(Path("configs/81_loss_weights_v2").glob("*.yaml")):
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_positivity_activation_v3_configs_are_formal_ready():
    for path in sorted(Path("configs/82_positivity_activation_v3").glob("*.yaml")):
        config = load_config(path)
        summary = summarize_experiment_config(config)
        assert summary.formal_ready is True, str(path)


def test_smoke_config_is_not_formal_ready():
    config = load_config(Path("configs/00_profiles/smoke.yaml"))
    summary = summarize_experiment_config(config)
    assert summary.total_supervised_samples == 32
    assert summary.formal_ready is False
    assert any("below 2048" in warning for warning in summary.warnings)


def test_configs_are_organized_under_subfolders():
    assert list(Path("configs").glob("*.yaml")) == []


def test_all_checked_in_experiment_configs_load():
    for path in sorted(Path("configs").rglob("*.yaml")):
        config = load_config(path)
        assert isinstance(config, ExperimentConfig), str(path)
