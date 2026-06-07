import json
import subprocess
import sys


def test_generate_dataset_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "scripts/generate_dataset.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "config" in result.stdout.lower()


def test_plot_experiment_report_bundle_outputs_expected_files(tmp_path):
    conservative_dir = tmp_path / "conservative"
    baseline_dir = tmp_path / "baseline"
    conservative_dir.mkdir()
    baseline_dir.mkdir()

    training_history = {
        "history": {
            "train": [
                {
                    "total_loss": 1.0,
                    "supervised_loss": 0.8,
                    "positivity_penalty": 0.1,
                    "conservation_penalty": 0.1,
                },
                {
                    "total_loss": 0.5,
                    "supervised_loss": 0.35,
                    "positivity_penalty": 0.08,
                    "conservation_penalty": 0.07,
                },
            ],
            "val": [
                {
                    "total_loss": 1.2,
                    "supervised_loss": 0.95,
                    "positivity_penalty": 0.15,
                    "conservation_penalty": 0.1,
                },
                {
                    "total_loss": 0.6,
                    "supervised_loss": 0.4,
                    "positivity_penalty": 0.1,
                    "conservation_penalty": 0.08,
                },
            ],
        }
    }
    (conservative_dir / "summary.json").write_text(json.dumps(training_history), encoding="utf-8")
    baseline_history = {
        "history": {
            "train": [
                {
                    "total_loss": 1.3,
                    "supervised_loss": 1.1,
                    "positivity_penalty": 0.12,
                    "conservation_penalty": 0.08,
                },
                {
                    "total_loss": 0.9,
                    "supervised_loss": 0.7,
                    "positivity_penalty": 0.11,
                    "conservation_penalty": 0.09,
                },
            ],
            "val": [
                {
                    "total_loss": 1.4,
                    "supervised_loss": 1.15,
                    "positivity_penalty": 0.14,
                    "conservation_penalty": 0.11,
                },
                {
                    "total_loss": 1.0,
                    "supervised_loss": 0.78,
                    "positivity_penalty": 0.12,
                    "conservation_penalty": 0.1,
                },
            ],
        }
    }
    (baseline_dir / "summary.json").write_text(json.dumps(baseline_history), encoding="utf-8")

    evaluation_summary = {
        "metadata": {"species_boundary_condition": "zero_flux"},
        "conservative": {
            "one_step_mse": 1.0e-3,
            "minimum_density": 0.8,
            "charge_step_error": 1.0e-6,
            "rollout_mse": 2.0e-3,
            "rollout_charge_error": 3.0e-6,
            "rollout_min_density": 0.75,
            "history": {
                "mean_mse_per_step": [0.001, 0.002, 0.003],
                "mean_charge_error_per_step": [0.0, 1.0e-6, 2.0e-6],
                "mean_min_density_per_step": [0.9, 0.85, 0.8],
                "per_trajectory": [
                    {
                        "trajectory_index": 0,
                        "mse_per_step": [0.001, 0.002, 0.003],
                        "charge_error_per_step": [0.0, 1.0e-6, 2.0e-6],
                        "min_density_per_step": [0.9, 0.85, 0.8],
                    },
                    {
                        "trajectory_index": 1,
                        "mse_per_step": [0.0015, 0.0025, 0.0035],
                        "charge_error_per_step": [0.0, 1.5e-6, 2.5e-6],
                        "min_density_per_step": [0.88, 0.83, 0.79],
                    },
                ],
            },
        },
        "baseline": {
            "one_step_mse": 5.0e-3,
            "minimum_density": 0.2,
            "charge_step_error": 4.0e-4,
            "rollout_mse": 1.0e-2,
            "rollout_charge_error": 3.0e-4,
            "rollout_min_density": 0.0,
            "history": {
                "mean_mse_per_step": [0.005, 0.008, 0.012],
                "mean_charge_error_per_step": [0.0, 2.0e-4, 4.0e-4],
                "mean_min_density_per_step": [0.6, 0.3, 0.0],
                "per_trajectory": [
                    {
                        "trajectory_index": 0,
                        "mse_per_step": [0.005, 0.008, 0.012],
                        "charge_error_per_step": [0.0, 2.0e-4, 4.0e-4],
                        "min_density_per_step": [0.6, 0.3, 0.0],
                    },
                    {
                        "trajectory_index": 1,
                        "mse_per_step": [0.006, 0.009, 0.013],
                        "charge_error_per_step": [0.0, 2.5e-4, 4.5e-4],
                        "min_density_per_step": [0.58, 0.28, 0.0],
                    },
                ],
            },
        },
    }
    evaluation_path = tmp_path / "eval_summary.json"
    evaluation_path.write_text(json.dumps(evaluation_summary), encoding="utf-8")

    output_dir = tmp_path / "report"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/plot_experiment_report.py",
            "--conservative-summary",
            str(conservative_dir / "summary.json"),
            "--baseline-summary",
            str(baseline_dir / "summary.json"),
            "--evaluation-summary",
            str(evaluation_path),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    expected_files = [
        "training_total_loss.png",
        "training_supervised_loss.png",
        "training_constraint_penalties.png",
        "rollout_mean_mse.png",
        "rollout_charge_error.png",
        "rollout_min_density.png",
        "final_metric_bars.png",
        "trajectory_examples.png",
        "training_history_conservative.csv",
        "training_history_baseline.csv",
        "one_step_metrics.csv",
        "rollout_summary_metrics.csv",
        "rollout_mean_histories.csv",
        "trajectory_metrics_long.csv",
    ]
    for name in expected_files:
        assert (output_dir / name).exists(), name
