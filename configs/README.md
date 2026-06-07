# Experiment Config Tree

Date: 2026-05-11

## Directory Order

The config tree is organized to match the execution order in
[docs/experiment-cli-matrix.md](/Users/airskcer/PersonalDrive/StonyBrook/AI4SCI/PINN/docs/experiment-cli-matrix.md:1).

```text
configs/
  00_profiles/
  10_headline/
  15_multi_seed/
  18_harder_regimes/
  19_core_ablation/
  20_stability/
  22_learned_value/
  23_learned_value_v2/
  30_generalization/
  31_generalization_v2/
  40_mesh_resolution/
  41_mesh_resolution_v2/
  50_data_regime/
  51_data_regime_v2/
  60_training_duration/
  61_training_duration_v2/
  70_model_capacity/
  71_model_capacity_v2/
  80_loss_weights/
  81_loss_weights_v2/
  82_positivity_activation_v3/
```

## Folder Purposes

- `configs/00_profiles/`
  - quick sanity presets
  - `smoke.yaml`
  - `pilot.yaml`

- `configs/10_headline/`
  - primary formal single-seed headline run
  - `core_formal.yaml`

- `configs/15_multi_seed/`
  - seed robustness gate for the headline setup
  - repeated full reruns with the same physics and training setup but different seeds

- `configs/18_harder_regimes/`
  - benchmark-difficulty gate
  - stronger bias, positivity-stress, stiffer transport, and sparse pilot variants
  - use the `*_formal.yaml` variants for paper-grade evidence

- `configs/19_core_ablation/`
  - classical-core versus learned-correction gate
  - tests whether the learned flux correction materially helps beyond the conservative numerical backbone

- `configs/20_stability/`
  - rollout-horizon evaluation-only sweeps
  - reuses the core headline dataset and checkpoints

- `configs/22_learned_value/`
  - teacher-grid and hidden-flux benchmark family
  - preserved as the failed first learned-value benchmark family
  - keep for provenance and paper narrative, but do not use as the active Stage 3 gate

- `configs/23_learned_value_v2/`
  - strengthened teacher-grid and hidden-flux benchmark family
  - active learned-value gate after `22` failed to show rollout benefit from the learned correction
  - includes matched classical-core controls for both the formal and positivity-stress variants

- `configs/30_generalization/`
  - archived out-of-distribution parameter-shift configs for the old headline family
  - keep for provenance only; do not use as the active Stage 3 gate

- `configs/31_generalization_v2/`
  - active out-of-distribution parameter-shift evaluation configs
  - generate shifted datasets from the `23_learned_value_v2` teacher-mismatch family
  - evaluate the fixed `teacher_flux_formal_v2` conservative and baseline checkpoints

- `configs/40_mesh_resolution/`
  - archived grid-resolution rerun configs for the old headline family
  - keep for provenance only; do not use as the active Stage 5 gate

- `configs/41_mesh_resolution_v2/`
  - active grid-resolution rerun configs
  - uses the same physics base and `reference:` teacher-mismatch setup as `23_learned_value_v2/teacher_flux_formal_v2.yaml`
  - still treated as full reruns rather than strict cross-grid baseline transfer

- `configs/50_data_regime/`
  - archived dataset-size sweeps for the old headline family
  - keep for provenance only; do not use as the active Stage 4 gate

- `configs/51_data_regime_v2/`
  - active dataset-size sweeps through `dataset.num_trajectories`
  - uses the same coarse grid, physics base, and `reference:` teacher-mismatch setup as `23_learned_value_v2/teacher_flux_formal_v2.yaml`
  - `trajectories_032` and `trajectories_064` are formal-ready; smaller variants are pilot-scale by design

- `configs/60_training_duration/`
  - archived training-epoch sweeps for the old headline family
  - keep for provenance only; do not use as the active Stage 6 gate

- `configs/61_training_duration_v2/`
  - active training-epoch sweeps
  - reuses the active `23_learned_value_v2/teacher_flux_formal_v2` dataset
  - `epochs_050` and `epochs_100` are formal-ready; shorter durations are pilot-scale by design

- `configs/70_model_capacity/`
  - archived hidden-size and layer-count sweeps for the old headline family
  - keep for provenance only; do not use as the active Stage 7 gate

- `configs/71_model_capacity_v2/`
  - active hidden-size and layer-count sweeps
  - reuses the active `23_learned_value_v2/teacher_flux_formal_v2` dataset
  - baseline depth is now configurable too, so `layers_*` is a valid two-model sweep
  - interpret this stage as `capacity vs physical guarantees`; a strong baseline can still win rollout MSE while drifting in charge

- `configs/80_loss_weights/`
  - archived positivity-weight and conservation-weight sweeps for the old headline family
  - keep for provenance only; do not use as the active Stage 8 gate

- `configs/81_loss_weights_v2/`
  - active conservation-weight sweeps
  - conservation configs reuse the active `23_learned_value_v2/teacher_flux_formal_v2` dataset

- `configs/82_positivity_activation_v3/`
  - active positivity-weight activation sweep
  - uses a harsher teacher family with near-floor initial densities and stronger hidden teacher flux mismatch
  - intended to activate raw pre-projection negativity so positivity-weight effects become measurable

## Recommended Entry Points

- Local smoke check:
  - `configs/00_profiles/smoke.yaml`

- Faster iteration:
  - `configs/00_profiles/pilot.yaml`

- Formal single-seed headline run:
  - `configs/10_headline/core_formal.yaml`

- Reproducibility gate:
  - `configs/15_multi_seed/seed_001.yaml` through `seed_005.yaml`

- Difficulty gate:
  - `configs/18_harder_regimes/bias_stronger.yaml`
  - `configs/18_harder_regimes/positivity_stress_formal.yaml`
  - `configs/18_harder_regimes/stiff_transport_formal.yaml`

- Learned-correction ablation gate:
  - `configs/19_core_ablation/classical_core_only.yaml`
  - `configs/19_core_ablation/correction_scale_small.yaml`

- Learned-value validation:
  - archived v1:
    `configs/22_learned_value/teacher_flux_formal.yaml`
    `configs/22_learned_value/teacher_flux_classical_core_only.yaml`
    `configs/22_learned_value/teacher_flux_positivity_stress_formal.yaml`
  - active v2:
    `configs/23_learned_value_v2/teacher_flux_formal_v2.yaml`
    `configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml`
    `configs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2.yaml`
    `configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml`

- Active Stage 3 generalization:
  - `configs/31_generalization_v2/bias_mild.yaml`
  - `configs/31_generalization_v2/bias_strong.yaml`
  - `configs/31_generalization_v2/dt_small.yaml`
  - `configs/31_generalization_v2/dt_large.yaml`

- Active Stage 4 data regime:
  - `configs/51_data_regime_v2/trajectories_004.yaml`
  - `configs/51_data_regime_v2/trajectories_008.yaml`
  - `configs/51_data_regime_v2/trajectories_016.yaml`
  - `configs/51_data_regime_v2/trajectories_032.yaml`
  - `configs/51_data_regime_v2/trajectories_064.yaml`

- Active Stage 5 mesh resolution:
  - `configs/41_mesh_resolution_v2/grid_008.yaml`
  - `configs/41_mesh_resolution_v2/grid_016.yaml`
  - `configs/41_mesh_resolution_v2/grid_032.yaml`
  - `configs/41_mesh_resolution_v2/grid_064.yaml`

- Active Stage 6 training duration:
  - `configs/61_training_duration_v2/epochs_002.yaml`
  - `configs/61_training_duration_v2/epochs_010.yaml`
  - `configs/61_training_duration_v2/epochs_025.yaml`
  - `configs/61_training_duration_v2/epochs_050.yaml`
  - `configs/61_training_duration_v2/epochs_100.yaml`

- Active Stage 7 model capacity:
  - `configs/71_model_capacity_v2/hidden_016.yaml`
  - `configs/71_model_capacity_v2/hidden_032.yaml`
  - `configs/71_model_capacity_v2/hidden_064.yaml`
  - `configs/71_model_capacity_v2/layers_2.yaml`
  - `configs/71_model_capacity_v2/layers_3.yaml`
  - `configs/71_model_capacity_v2/layers_4.yaml`

- Active Stage 8 conservation weights:
  - `configs/81_loss_weights_v2/conservation_0p0.yaml`
  - `configs/81_loss_weights_v2/conservation_0p1.yaml`
  - `configs/81_loss_weights_v2/conservation_1p0.yaml`
  - `configs/81_loss_weights_v2/conservation_10p0.yaml`

- Active Stage 8 positivity activation:
  - `configs/82_positivity_activation_v3/positivity_0p0.yaml`
  - `configs/82_positivity_activation_v3/positivity_0p1.yaml`
  - `configs/82_positivity_activation_v3/positivity_1p0.yaml`
  - `configs/82_positivity_activation_v3/positivity_10p0.yaml`

## Current Limitation

All configs still declare:

- `physics.species_boundary_condition: zero_flux`

This means the current stack does not yet model physical sheath wall collection or emission boundary physics.
