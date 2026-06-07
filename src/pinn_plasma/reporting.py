from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt


def load_json(path: Path) -> Dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def flatten_training_history(summary: Dict[str, object], model_family: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    history = summary["history"]
    for split in ("train", "val"):
        for epoch_index, metrics in enumerate(history[split], start=1):
            rows.append(
                {
                    "model_family": model_family,
                    "epoch": epoch_index,
                    "split": split,
                    "total_loss": metrics["total_loss"],
                    "supervised_loss": metrics["supervised_loss"],
                    "positivity_penalty": metrics["positivity_penalty"],
                    "conservation_penalty": metrics["conservation_penalty"],
                }
            )
    return rows


def flatten_one_step_metrics(evaluation_summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for model_family in ("conservative", "baseline"):
        metrics = evaluation_summary[model_family]
        rows.append(
            {
                "model_family": model_family,
                "one_step_mse": metrics["one_step_mse"],
                "minimum_density": metrics["minimum_density"],
                "charge_step_error": metrics["charge_step_error"],
            }
        )
    return rows


def flatten_rollout_summary_metrics(evaluation_summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for model_family in ("conservative", "baseline"):
        metrics = evaluation_summary[model_family]
        rows.append(
            {
                "model_family": model_family,
                "rollout_mse": metrics["rollout_mse"],
                "rollout_charge_error": metrics["rollout_charge_error"],
                "rollout_min_density": metrics["rollout_min_density"],
            }
        )
    return rows


def flatten_rollout_mean_histories(evaluation_summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for model_family in ("conservative", "baseline"):
        history = evaluation_summary[model_family]["history"]
        for step_index, (mean_mse, mean_charge_error, mean_min_density) in enumerate(
            zip(
                history["mean_mse_per_step"],
                history["mean_charge_error_per_step"],
                history["mean_min_density_per_step"],
            ),
            start=1,
        ):
            rows.append(
                {
                    "model_family": model_family,
                    "step": step_index,
                    "mean_mse": mean_mse,
                    "mean_charge_error": mean_charge_error,
                    "mean_min_density": mean_min_density,
                }
            )
    return rows


def flatten_trajectory_metrics(evaluation_summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for model_family in ("conservative", "baseline"):
        history = evaluation_summary[model_family]["history"]
        for trajectory in history["per_trajectory"]:
            for step_index, (mse, charge_error, min_density) in enumerate(
                zip(
                    trajectory["mse_per_step"],
                    trajectory["charge_error_per_step"],
                    trajectory["min_density_per_step"],
                ),
                start=1,
            ):
                rows.append(
                    {
                        "model_family": model_family,
                        "trajectory_index": trajectory["trajectory_index"],
                        "step": step_index,
                        "mse": mse,
                        "charge_error": charge_error,
                        "min_density": min_density,
                    }
                )
    return rows


def _plot_training_metric(
    conservative_summary: Dict[str, object],
    baseline_summary: Dict[str, object],
    metric_name: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model_family, summary, color in (
        ("conservative", conservative_summary, "tab:blue"),
        ("baseline", baseline_summary, "tab:orange"),
    ):
        for split, linestyle in (("train", "-"), ("val", "--")):
            values = [entry[metric_name] for entry in summary["history"][split]]
            epochs = list(range(1, len(values) + 1))
            ax.plot(epochs, values, linestyle=linestyle, color=color, label=f"{model_family}:{split}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} History")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_training_total_loss(
    conservative_summary: Dict[str, object], baseline_summary: Dict[str, object], output_path: Path
) -> None:
    _plot_training_metric(conservative_summary, baseline_summary, "total_loss", "Total Loss", output_path)


def plot_training_supervised_loss(
    conservative_summary: Dict[str, object], baseline_summary: Dict[str, object], output_path: Path
) -> None:
    _plot_training_metric(conservative_summary, baseline_summary, "supervised_loss", "Supervised Loss", output_path)


def plot_training_constraint_penalties(
    conservative_summary: Dict[str, object], baseline_summary: Dict[str, object], output_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric_name, title in (
        (axes[0], "positivity_penalty", "Positivity Penalty"),
        (axes[1], "conservation_penalty", "Conservation Penalty"),
    ):
        for model_family, summary, color in (
            ("conservative", conservative_summary, "tab:blue"),
            ("baseline", baseline_summary, "tab:orange"),
        ):
            for split, linestyle in (("train", "-"), ("val", "--")):
                values = [entry[metric_name] for entry in summary["history"][split]]
                epochs = list(range(1, len(values) + 1))
                axis.plot(epochs, values, linestyle=linestyle, color=color, label=f"{model_family}:{split}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_rollout_mean_metric(
    evaluation_summary: Dict[str, object],
    history_key: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model_family, color in (("conservative", "tab:blue"), ("baseline", "tab:orange")):
        values = evaluation_summary[model_family]["history"][history_key]
        steps = list(range(1, len(values) + 1))
        ax.plot(steps, values, color=color, label=model_family)
    ax.set_xlabel("Rollout Step")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs Rollout Step")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_rollout_mean_mse(evaluation_summary: Dict[str, object], output_path: Path) -> None:
    _plot_rollout_mean_metric(evaluation_summary, "mean_mse_per_step", "Mean Rollout MSE", output_path)


def plot_rollout_charge_error(evaluation_summary: Dict[str, object], output_path: Path) -> None:
    _plot_rollout_mean_metric(evaluation_summary, "mean_charge_error_per_step", "Mean Charge Error", output_path)


def plot_rollout_min_density(evaluation_summary: Dict[str, object], output_path: Path) -> None:
    _plot_rollout_mean_metric(evaluation_summary, "mean_min_density_per_step", "Mean Minimum Density", output_path)


def plot_final_metric_bars(evaluation_summary: Dict[str, object], output_path: Path) -> None:
    metric_specs = [
        ("one_step_mse", "One-Step MSE"),
        ("rollout_mse", "Rollout MSE"),
        ("rollout_charge_error", "Rollout Charge Error"),
        ("rollout_min_density", "Rollout Min Density"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes_flat = axes.flatten()
    for axis, (metric_key, title) in zip(axes_flat, metric_specs):
        values = [evaluation_summary["conservative"][metric_key], evaluation_summary["baseline"][metric_key]]
        axis.bar(["conservative", "baseline"], values, color=["tab:blue", "tab:orange"])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_trajectory_examples(evaluation_summary: Dict[str, object], output_path: Path, max_trajectories: int = 2) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    metric_specs = [
        ("mse_per_step", "Trajectory Rollout MSE"),
        ("charge_error_per_step", "Trajectory Charge Error"),
        ("min_density_per_step", "Trajectory Minimum Density"),
    ]
    for axis, (metric_key, title) in zip(axes, metric_specs):
        for model_family, color in (("conservative", "tab:blue"), ("baseline", "tab:orange")):
            for trajectory in evaluation_summary[model_family]["history"]["per_trajectory"][:max_trajectories]:
                values = trajectory[metric_key]
                steps = list(range(1, len(values) + 1))
                axis.plot(
                    steps,
                    values,
                    color=color,
                    alpha=0.65,
                    linestyle="-" if trajectory["trajectory_index"] == 0 else "--",
                    label=f"{model_family}:traj{trajectory['trajectory_index']}",
                )
        axis.set_ylabel(title)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Rollout Step")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def export_experiment_report(
    conservative_summary_path: Path,
    baseline_summary_path: Path,
    evaluation_summary_path: Path,
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conservative_summary = load_json(conservative_summary_path)
    baseline_summary = load_json(baseline_summary_path)
    evaluation_summary = load_json(evaluation_summary_path)

    _write_csv(
        output_dir / "training_history_conservative.csv",
        ["model_family", "epoch", "split", "total_loss", "supervised_loss", "positivity_penalty", "conservation_penalty"],
        flatten_training_history(conservative_summary, "conservative"),
    )
    _write_csv(
        output_dir / "training_history_baseline.csv",
        ["model_family", "epoch", "split", "total_loss", "supervised_loss", "positivity_penalty", "conservation_penalty"],
        flatten_training_history(baseline_summary, "baseline"),
    )
    _write_csv(
        output_dir / "one_step_metrics.csv",
        ["model_family", "one_step_mse", "minimum_density", "charge_step_error"],
        flatten_one_step_metrics(evaluation_summary),
    )
    _write_csv(
        output_dir / "rollout_summary_metrics.csv",
        ["model_family", "rollout_mse", "rollout_charge_error", "rollout_min_density"],
        flatten_rollout_summary_metrics(evaluation_summary),
    )
    _write_csv(
        output_dir / "rollout_mean_histories.csv",
        ["model_family", "step", "mean_mse", "mean_charge_error", "mean_min_density"],
        flatten_rollout_mean_histories(evaluation_summary),
    )
    _write_csv(
        output_dir / "trajectory_metrics_long.csv",
        ["model_family", "trajectory_index", "step", "mse", "charge_error", "min_density"],
        flatten_trajectory_metrics(evaluation_summary),
    )

    plot_training_total_loss(conservative_summary, baseline_summary, output_dir / "training_total_loss.png")
    plot_training_supervised_loss(conservative_summary, baseline_summary, output_dir / "training_supervised_loss.png")
    plot_training_constraint_penalties(
        conservative_summary, baseline_summary, output_dir / "training_constraint_penalties.png"
    )
    plot_rollout_mean_mse(evaluation_summary, output_dir / "rollout_mean_mse.png")
    plot_rollout_charge_error(evaluation_summary, output_dir / "rollout_charge_error.png")
    plot_rollout_min_density(evaluation_summary, output_dir / "rollout_min_density.png")
    plot_final_metric_bars(evaluation_summary, output_dir / "final_metric_bars.png")
    plot_trajectory_examples(evaluation_summary, output_dir / "trajectory_examples.png")
