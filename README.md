# DDP Benchmark

Structure-preserving experiment stack for **sheath-like 1D drift-diffusion-Poisson plasma transport**.

This repository contains the code, configs, and tests needed to reproduce the experiment program behind the conservative learned solver:

- a **conservative flux model** that learns corrections on a finite-volume transport path,
- a **direct state-regression baseline**,
- dataset generation, training, evaluation, and report-building CLIs,
- the full staged experiment matrix used during development.

This public code release is intentionally **artifact-free**. It does **not** ship precomputed logs, checkpoints, datasets, plots, manuscript sources, or bibliography PDFs. All of those are generated locally under `outputs/` when you run the experiments below.

## Scope and current limitation

The current benchmark is a **structure-preserving plasma-transport prototype**, not a full wall-physics sheath simulator.

- Electrostatic potential uses Dirichlet boundary conditions.
- Species transport currently uses `zero_flux` wall boundaries.
- Physical wall collection, emission, and Bohm-like closure are **not** implemented in this release.

## What is in the repo

- `src/pinn_plasma/`
  - simulator, transport, Poisson solve, training, evaluation, reporting
- `scripts/`
  - command-line entry points for dataset generation, training, evaluation, and plotting
- `configs/`
  - the full experiment config tree, including active and archived provenance families
- `tests/`
  - regression and smoke tests for the experiment stack

## Installation

```bash
git clone https://github.com/Airscker/DDP-benchmark.git
cd PINN

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e .
```

Optional but recommended on Apple Silicon / MPS:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Quick verification

Run the test suite:

```bash
pytest -v
```

Run the smoke profile:

```bash
export PYTHONPATH=src

python scripts/generate_dataset.py \
  --config configs/00_profiles/smoke.yaml \
  --output outputs/00_smoke/dataset.npz

python scripts/train_conservative_model.py \
  --config configs/00_profiles/smoke.yaml \
  --dataset outputs/00_smoke/dataset.npz \
  --output-dir outputs/00_smoke/conservative

python scripts/train_baseline_model.py \
  --config configs/00_profiles/smoke.yaml \
  --dataset outputs/00_smoke/dataset.npz \
  --output-dir outputs/00_smoke/baseline

python scripts/evaluate_models.py \
  --config configs/00_profiles/smoke.yaml \
  --dataset outputs/00_smoke/dataset.npz \
  --conservative-checkpoint outputs/00_smoke/conservative/best.pt \
  --baseline-checkpoint outputs/00_smoke/baseline/best.pt \
  --output outputs/00_smoke/eval_summary.json

python scripts/plot_experiment_report.py \
  --conservative-summary outputs/00_smoke/conservative/summary.json \
  --baseline-summary outputs/00_smoke/baseline/summary.json \
  --evaluation-summary outputs/00_smoke/eval_summary.json \
  --output-dir outputs/00_smoke/report
```

## Output artifacts

Each completed run writes into `outputs/<family>/<run_name>/`:

- `dataset.npz`
- `dataset.metadata.json`
- `conservative/`
  - `best.pt`
  - `summary.json`
  - `train.log`
  - `train_metrics.jsonl`
- `baseline/`
  - `best.pt`
  - `summary.json`
  - `train.log`
  - `train_metrics.jsonl`
- `eval_summary.json`
- `evaluation.log`
- `evaluation_metrics.jsonl`
- `report/`
  - CSV summaries
  - rollout plots
  - metric bar charts

Evaluation-only sweeps reuse upstream datasets and checkpoints, so those runs do not regenerate every artifact class.

## Common shell setup

All commands below assume execution from the repository root:

```bash
set -euo pipefail
export PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Reusable shell helpers

The experiment families follow only three execution patterns.

### 1. Full rerun family

Use this when a stage generates a fresh dataset and trains both models.

```bash
run_full_family() {
  local cfg="$1"
  local family_root="$2"
  local name
  name=$(basename "$cfg" .yaml)

  python scripts/generate_dataset.py \
    --config "$cfg" \
    --output "${family_root}/${name}/dataset.npz"

  python scripts/train_conservative_model.py \
    --config "$cfg" \
    --dataset "${family_root}/${name}/dataset.npz" \
    --output-dir "${family_root}/${name}/conservative"

  python scripts/train_baseline_model.py \
    --config "$cfg" \
    --dataset "${family_root}/${name}/dataset.npz" \
    --output-dir "${family_root}/${name}/baseline"

  python scripts/evaluate_models.py \
    --config "$cfg" \
    --dataset "${family_root}/${name}/dataset.npz" \
    --conservative-checkpoint "${family_root}/${name}/conservative/best.pt" \
    --baseline-checkpoint "${family_root}/${name}/baseline/best.pt" \
    --output "${family_root}/${name}/eval_summary.json"

  python scripts/plot_experiment_report.py \
    --conservative-summary "${family_root}/${name}/conservative/summary.json" \
    --baseline-summary "${family_root}/${name}/baseline/summary.json" \
    --evaluation-summary "${family_root}/${name}/eval_summary.json" \
    --output-dir "${family_root}/${name}/report"
}
```

### 2. Reuse-dataset family

Use this when a stage reuses an existing dataset but retrains both models.

```bash
run_reuse_dataset_family() {
  local cfg="$1"
  local family_root="$2"
  local dataset_path="$3"
  local name
  name=$(basename "$cfg" .yaml)

  python scripts/train_conservative_model.py \
    --config "$cfg" \
    --dataset "$dataset_path" \
    --output-dir "${family_root}/${name}/conservative"

  python scripts/train_baseline_model.py \
    --config "$cfg" \
    --dataset "$dataset_path" \
    --output-dir "${family_root}/${name}/baseline"

  python scripts/evaluate_models.py \
    --config "$cfg" \
    --dataset "$dataset_path" \
    --conservative-checkpoint "${family_root}/${name}/conservative/best.pt" \
    --baseline-checkpoint "${family_root}/${name}/baseline/best.pt" \
    --output "${family_root}/${name}/eval_summary.json"

  python scripts/plot_experiment_report.py \
    --conservative-summary "${family_root}/${name}/conservative/summary.json" \
    --baseline-summary "${family_root}/${name}/baseline/summary.json" \
    --evaluation-summary "${family_root}/${name}/eval_summary.json" \
    --output-dir "${family_root}/${name}/report"
}
```

### 3. Evaluation-only family

Use this when a stage generates new datasets but evaluates fixed checkpoints.

```bash
run_eval_only_family() {
  local cfg="$1"
  local family_root="$2"
  local conservative_checkpoint="$3"
  local baseline_checkpoint="$4"
  local conservative_summary="$5"
  local baseline_summary="$6"
  local name
  name=$(basename "$cfg" .yaml)

  python scripts/generate_dataset.py \
    --config "$cfg" \
    --output "${family_root}/${name}/dataset.npz"

  python scripts/evaluate_models.py \
    --config "$cfg" \
    --dataset "${family_root}/${name}/dataset.npz" \
    --conservative-checkpoint "$conservative_checkpoint" \
    --baseline-checkpoint "$baseline_checkpoint" \
    --output "${family_root}/${name}/eval_summary.json"

  python scripts/plot_experiment_report.py \
    --conservative-summary "$conservative_summary" \
    --baseline-summary "$baseline_summary" \
    --evaluation-summary "${family_root}/${name}/eval_summary.json" \
    --output-dir "${family_root}/${name}/report"
}
```

## Experiment order

The completed program was run in this order:

1. `00_profiles`
2. `10_headline`
3. `15_multi_seed`
4. `18_harder_regimes`
5. `19_core_ablation`
6. `20_stability`
7. `22_learned_value`
8. `23_learned_value_v2`
9. `31_generalization_v2`
10. `51_data_regime_v2`
11. `41_mesh_resolution_v2`
12. `61_training_duration_v2`
13. `71_model_capacity_v2`
14. `81_loss_weights_v2`
15. `82_positivity_activation_v3`

Archived provenance families are retained in `configs/30_*`, `40_*`, `50_*`, `60_*`, `70_*`, and `80_*`, but they are **not** the final active stack.

## Reproducing every experiment family

### Stage 0: smoke profiles

Already shown above. Use:

- `configs/00_profiles/smoke.yaml`
- `configs/00_profiles/pilot.yaml`

### Stage 1: headline formal run

```bash
run_full_family configs/10_headline/core_formal.yaml outputs/10_headline
```

### Stage 1A: multi-seed repeat

```bash
for cfg in configs/15_multi_seed/seed_*.yaml; do
  run_full_family "$cfg" outputs/15_multi_seed
done
```

### Stage 1B: harder-regime stress tests

```bash
for cfg in \
  configs/18_harder_regimes/bias_stronger.yaml \
  configs/18_harder_regimes/positivity_stress_formal.yaml \
  configs/18_harder_regimes/stiff_transport_formal.yaml \
  configs/18_harder_regimes/data_sparse.yaml \
  configs/18_harder_regimes/long_horizon_sparse.yaml
do
  run_full_family "$cfg" outputs/18_harder_regimes
done
```

### Stage 1C: classical-core ablation

```bash
for cfg in \
  configs/19_core_ablation/classical_core_only.yaml \
  configs/19_core_ablation/correction_scale_small.yaml
do
  run_full_family "$cfg" outputs/19_core_ablation
done
```

### Stage 2: rollout stability sweep

This stage reuses the headline dataset and checkpoints.

```bash
for cfg in configs/20_stability/rollout_*.yaml; do
  run_eval_only_family \
    "$cfg" \
    outputs/20_stability \
    outputs/10_headline/conservative/best.pt \
    outputs/10_headline/baseline/best.pt \
    outputs/10_headline/conservative/summary.json \
    outputs/10_headline/baseline/summary.json
done
```

### Stage 2.5: learned-value family v1

Main runs:

```bash
for cfg in \
  configs/22_learned_value/teacher_flux_formal.yaml \
  configs/22_learned_value/teacher_flux_positivity_stress_formal.yaml
do
  run_full_family "$cfg" outputs/22_learned_value
done
```

Matched classical-core control:

```bash
python scripts/generate_dataset.py \
  --config configs/22_learned_value/teacher_flux_classical_core_only.yaml \
  --output outputs/22_learned_value/teacher_flux_classical_core_only/dataset.npz

python scripts/train_conservative_model.py \
  --config configs/22_learned_value/teacher_flux_classical_core_only.yaml \
  --dataset outputs/22_learned_value/teacher_flux_classical_core_only/dataset.npz \
  --output-dir outputs/22_learned_value/teacher_flux_classical_core_only/conservative

python scripts/evaluate_models.py \
  --config configs/22_learned_value/teacher_flux_classical_core_only.yaml \
  --dataset outputs/22_learned_value/teacher_flux_classical_core_only/dataset.npz \
  --conservative-checkpoint outputs/22_learned_value/teacher_flux_classical_core_only/conservative/best.pt \
  --baseline-checkpoint outputs/22_learned_value/teacher_flux_formal/baseline/best.pt \
  --output outputs/22_learned_value/teacher_flux_classical_core_only/eval_summary.json

python scripts/plot_experiment_report.py \
  --conservative-summary outputs/22_learned_value/teacher_flux_classical_core_only/conservative/summary.json \
  --baseline-summary outputs/22_learned_value/teacher_flux_formal/baseline/summary.json \
  --evaluation-summary outputs/22_learned_value/teacher_flux_classical_core_only/eval_summary.json \
  --output-dir outputs/22_learned_value/teacher_flux_classical_core_only/report
```

### Stage 2.5b: learned-value family v2

Main runs:

```bash
for cfg in \
  configs/23_learned_value_v2/teacher_flux_formal_v2.yaml \
  configs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2.yaml
do
  run_full_family "$cfg" outputs/23_learned_value_v2
done
```

Matched classical-core controls:

```bash
python scripts/generate_dataset.py \
  --config configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml \
  --output outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/dataset.npz

python scripts/train_conservative_model.py \
  --config configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml \
  --dataset outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/dataset.npz \
  --output-dir outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/conservative

python scripts/evaluate_models.py \
  --config configs/23_learned_value_v2/teacher_flux_classical_core_only_v2.yaml \
  --dataset outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/dataset.npz \
  --conservative-checkpoint outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/conservative/best.pt \
  --baseline-checkpoint outputs/23_learned_value_v2/teacher_flux_formal_v2/baseline/best.pt \
  --output outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/eval_summary.json

python scripts/plot_experiment_report.py \
  --conservative-summary outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/conservative/summary.json \
  --baseline-summary outputs/23_learned_value_v2/teacher_flux_formal_v2/baseline/summary.json \
  --evaluation-summary outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/eval_summary.json \
  --output-dir outputs/23_learned_value_v2/teacher_flux_classical_core_only_v2/report

python scripts/generate_dataset.py \
  --config configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml \
  --output outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/dataset.npz

python scripts/train_conservative_model.py \
  --config configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml \
  --dataset outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/dataset.npz \
  --output-dir outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/conservative

python scripts/evaluate_models.py \
  --config configs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2.yaml \
  --dataset outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/dataset.npz \
  --conservative-checkpoint outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/conservative/best.pt \
  --baseline-checkpoint outputs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2/baseline/best.pt \
  --output outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/eval_summary.json

python scripts/plot_experiment_report.py \
  --conservative-summary outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/conservative/summary.json \
  --baseline-summary outputs/23_learned_value_v2/teacher_flux_positivity_stress_formal_v2/baseline/summary.json \
  --evaluation-summary outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/eval_summary.json \
  --output-dir outputs/23_learned_value_v2/teacher_flux_positivity_stress_classical_core_only_v2/report
```

### Stage 3: parameter generalization sweep

This stage evaluates the fixed `teacher_flux_formal_v2` checkpoints on shifted datasets.

```bash
for cfg in configs/31_generalization_v2/*.yaml; do
  run_eval_only_family \
    "$cfg" \
    outputs/31_generalization_v2 \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/conservative/best.pt \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/baseline/best.pt \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/conservative/summary.json \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/baseline/summary.json
done
```

### Stage 4: data-regime sweep

```bash
for cfg in configs/51_data_regime_v2/*.yaml; do
  run_full_family "$cfg" outputs/51_data_regime_v2
done
```

Notes:

- `trajectories_004`, `trajectories_008`, and `trajectories_016` are pilot-scale.
- `trajectories_032` and `trajectories_064` are the formal-ready points.

### Stage 5: mesh-resolution sweep

```bash
for cfg in configs/41_mesh_resolution_v2/*.yaml; do
  run_full_family "$cfg" outputs/41_mesh_resolution_v2
done
```

### Stage 6: training-duration sweep

This stage reuses `outputs/23_learned_value_v2/teacher_flux_formal_v2/dataset.npz`.

```bash
for cfg in configs/61_training_duration_v2/*.yaml; do
  run_reuse_dataset_family \
    "$cfg" \
    outputs/61_training_duration_v2 \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/dataset.npz
done
```

Notes:

- `epochs_002`, `epochs_010`, and `epochs_025` are pilot-scale.
- `epochs_050` and `epochs_100` are the formal-ready points.

### Stage 7: model-capacity sweep

This stage also reuses `outputs/23_learned_value_v2/teacher_flux_formal_v2/dataset.npz`.

```bash
for cfg in configs/71_model_capacity_v2/*.yaml; do
  run_reuse_dataset_family \
    "$cfg" \
    outputs/71_model_capacity_v2 \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/dataset.npz
done
```

Interpretation note:

- treat this stage as **capacity vs physical guarantees**
- a high-capacity baseline can outperform the conservative solver on MSE while still drifting in charge

### Stage 8A: conservation-weight sweep

```bash
for cfg in configs/81_loss_weights_v2/conservation_*.yaml; do
  run_reuse_dataset_family \
    "$cfg" \
    outputs/81_loss_weights_v2 \
    outputs/23_learned_value_v2/teacher_flux_formal_v2/dataset.npz
done
```

### Stage 8B: positivity-activation sweep v3

```bash
for cfg in configs/82_positivity_activation_v3/*.yaml; do
  run_full_family "$cfg" outputs/82_positivity_activation_v3
done
```

Use the raw-negativity diagnostics in training/evaluation summaries when interpreting this stage:

- `raw_negative_fraction`
- `raw_negative_mean_magnitude`
- `raw_negative_max_magnitude`
- `raw_min_density`

## Archived provenance families

These config folders are kept so the full experiment history remains reproducible:

- `configs/22_learned_value/`
- `configs/30_generalization/`
- `configs/40_mesh_resolution/`
- `configs/50_data_regime/`
- `configs/60_training_duration/`
- `configs/70_model_capacity/`
- `configs/80_loss_weights/`

They are **not** the final active paper stack, but they are still part of the development record.

## Minimal public release checklist

If you are packaging this repository into a fresh public repo, keep at minimum:

- `src/`
- `scripts/`
  - keep the experiment/runtime scripts
  - omit manuscript-only helpers such as `scripts/build_manuscript_tables.py` and `scripts/plot_manuscript_figures.py`
- `configs/`
- `tests/`
  - omit `tests/test_experiment_plan.py` unless you also publish the private docs tree it depends on
- `pyproject.toml`
- `.gitignore`
- `README.md`

Everything else can be omitted from the public release if you do not want to expose internal research artifacts.
