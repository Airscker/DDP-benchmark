from pathlib import Path


def test_experiment_runbook_includes_pre_sweep_gates():
    runbook = Path("docs/experiment-cli-matrix.md").read_text(encoding="utf-8")
    assert "Stage 1A: Multi-Seed Headline Repeat" in runbook
    assert "Stage 1B: Harder-Regime Stress Tests" in runbook
    assert "Stage 1C: Classical-Core vs Learned-Correction Ablation" in runbook
    assert "Stage 2.5: Learned-Value Benchmark Family" in runbook
    assert "Stage 2.5b: Learned-Value Benchmark Family V2" in runbook
    assert "complete Stage 2.5b first" in runbook
    assert 'baseline_peer="teacher_flux_formal_v2"' in runbook
    assert 'baseline_peer="teacher_flux_positivity_stress_formal_v2"' in runbook
    assert "configs/31_generalization_v2/" in runbook
    assert "outputs/23_learned_value_v2/teacher_flux_formal_v2/conservative/best.pt" in runbook
    assert "outputs/23_learned_value_v2/teacher_flux_formal_v2/baseline/best.pt" in runbook
    assert "configs/51_data_regime_v2/" in runbook
    assert "outputs/51_data_regime_v2/${name}/dataset.npz" in runbook
    assert "configs/41_mesh_resolution_v2/" in runbook
    assert "outputs/41_mesh_resolution_v2/${name}/dataset.npz" in runbook
    assert "configs/61_training_duration_v2/" in runbook
    assert "outputs/61_training_duration_v2/${name}/eval_summary.json" in runbook
    assert "configs/71_model_capacity_v2/" in runbook
    assert "outputs/71_model_capacity_v2/${name}/eval_summary.json" in runbook
    assert "configs/81_loss_weights_v2/" in runbook
    assert "outputs/81_loss_weights_v2/${name}/eval_summary.json" in runbook
    assert "configs/82_positivity_activation_v3/" in runbook
    assert "outputs/82_positivity_activation_v3/${name}/eval_summary.json" in runbook
    assert "raw_negative_fraction" in runbook


def test_pre_sweep_gate_configs_exist():
    expected = [
        Path("configs/15_multi_seed/seed_001.yaml"),
        Path("configs/15_multi_seed/seed_005.yaml"),
        Path("configs/18_harder_regimes/bias_stronger.yaml"),
        Path("configs/18_harder_regimes/positivity_stress_formal.yaml"),
        Path("configs/19_core_ablation/classical_core_only.yaml"),
        Path("configs/19_core_ablation/correction_scale_small.yaml"),
        Path("configs/22_learned_value/teacher_flux_formal.yaml"),
        Path("configs/22_learned_value/teacher_flux_classical_core_only.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_formal_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2.yaml"),
        Path("configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml"),
        Path("configs/31_generalization_v2/bias_strong.yaml"),
        Path("configs/31_generalization_v2/dt_large.yaml"),
        Path("configs/31_generalization_v2/ion_mobility_low.yaml"),
        Path("configs/51_data_regime_v2/trajectories_004.yaml"),
        Path("configs/51_data_regime_v2/trajectories_032.yaml"),
        Path("configs/51_data_regime_v2/trajectories_064.yaml"),
        Path("configs/41_mesh_resolution_v2/grid_008.yaml"),
        Path("configs/41_mesh_resolution_v2/grid_032.yaml"),
        Path("configs/41_mesh_resolution_v2/grid_064.yaml"),
        Path("configs/61_training_duration_v2/epochs_002.yaml"),
        Path("configs/61_training_duration_v2/epochs_050.yaml"),
        Path("configs/61_training_duration_v2/epochs_100.yaml"),
        Path("configs/71_model_capacity_v2/hidden_016.yaml"),
        Path("configs/71_model_capacity_v2/layers_4.yaml"),
        Path("configs/81_loss_weights_v2/conservation_10p0.yaml"),
        Path("configs/82_positivity_activation_v3/positivity_0p0.yaml"),
        Path("configs/82_positivity_activation_v3/positivity_10p0.yaml"),
    ]
    for path in expected:
        assert path.exists(), f"missing config: {path}"
