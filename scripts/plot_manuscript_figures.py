#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import sys
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pinn_plasma.config import load_config
from pinn_plasma.dataset import state_to_features
from pinn_plasma.evaluate import _load_model, _tensor_to_state
from pinn_plasma.grid import Grid1D
from pinn_plasma.simulator import ReferenceSheathSimulator, build_reference_grid, project_state_to_grid
from pinn_plasma.torch_backend import conservative_predict_next_detailed, direct_predict_next_with_aux

OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "manuscript" / "figures"
BUILD_METADATA = ROOT / "manuscript" / "build_metadata.tex"
MANIFEST = FIGURES / "manifest.json"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def copy_figure(source_relative: str, target_name: str, manifest: dict[str, dict[str, str]]) -> None:
    source = OUTPUTS / source_relative
    target = FIGURES / target_name
    shutil.copy2(source, target)
    manifest[target_name] = {
        "kind": "copied",
        "source": source_relative,
        "target": str(target.relative_to(ROOT)),
    }


def plot_stability_sweep() -> None:
    horizons = [16, 32, 64, 128]
    conservative_rollout_mse: list[float] = []
    baseline_rollout_mse: list[float] = []
    conservative_charge_error: list[float] = []
    baseline_charge_error: list[float] = []
    conservative_min_density: list[float] = []
    baseline_min_density: list[float] = []

    for horizon in horizons:
        path = OUTPUTS / "20_stability" / f"rollout_{horizon:03d}" / "eval_summary.json"
        payload = load_json(path)
        conservative = payload["conservative"]
        baseline = payload["baseline"]
        conservative_rollout_mse.append(conservative["rollout_mse"])
        baseline_rollout_mse.append(baseline["rollout_mse"])
        conservative_charge_error.append(conservative["rollout_charge_error"])
        baseline_charge_error.append(baseline["rollout_charge_error"])
        conservative_min_density.append(conservative["rollout_min_density"])
        baseline_min_density.append(baseline["rollout_min_density"])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.suptitle("Rollout Stability Sweep", fontsize=12)

    axes[0].plot(horizons, conservative_rollout_mse, marker="o", linewidth=2, label="Conservative")
    axes[0].plot(horizons, baseline_rollout_mse, marker="s", linewidth=2, label="Baseline")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Rollout Horizon")
    axes[0].set_ylabel("Rollout MSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(horizons, conservative_charge_error, marker="o", linewidth=2, label="Conservative")
    axes[1].plot(horizons, baseline_charge_error, marker="s", linewidth=2, label="Baseline")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Rollout Horizon")
    axes[1].set_ylabel("Rollout Charge Error")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(horizons, conservative_min_density, marker="o", linewidth=2, label="Conservative")
    axes[2].plot(horizons, baseline_min_density, marker="s", linewidth=2, label="Baseline")
    axes[2].set_xlabel("Rollout Horizon")
    axes[2].set_ylabel("Rollout Minimum Density")
    axes[2].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIGURES / "stability_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_positivity_activation() -> None:
    weights = [0.0, 0.1, 1.0, 10.0]
    labels = ["0", "0.1", "1", "10"]
    conservative_negative_fraction: list[float] = []
    baseline_negative_fraction: list[float] = []
    conservative_raw_min_density: list[float] = []
    baseline_raw_min_density: list[float] = []
    conservative_charge_error: list[float] = []
    baseline_charge_error: list[float] = []

    for weight in weights:
        label = str(weight).replace(".", "p")
        path = OUTPUTS / "82_positivity_activation_v3" / f"positivity_{label}" / "eval_summary.json"
        payload = load_json(path)
        conservative = payload["conservative"]
        baseline = payload["baseline"]
        conservative_negative_fraction.append(conservative["raw_negative_fraction"])
        baseline_negative_fraction.append(baseline["raw_negative_fraction"])
        conservative_raw_min_density.append(conservative["raw_min_density"])
        baseline_raw_min_density.append(baseline["raw_min_density"])
        conservative_charge_error.append(conservative["rollout_charge_error"])
        baseline_charge_error.append(baseline["rollout_charge_error"])

    positions = list(range(len(weights)))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.suptitle("Positivity-Activation Diagnostics", fontsize=12)

    axes[0].plot(positions, conservative_negative_fraction, marker="o", linewidth=2, label="Conservative")
    axes[0].plot(positions, baseline_negative_fraction, marker="s", linewidth=2, label="Baseline")
    axes[0].set_xticks(positions, labels)
    axes[0].set_xlabel("Positivity Weight")
    axes[0].set_ylabel("Raw Negative Fraction")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(positions, conservative_raw_min_density, marker="o", linewidth=2, label="Conservative")
    axes[1].plot(positions, baseline_raw_min_density, marker="s", linewidth=2, label="Baseline")
    axes[1].axhline(0.0, color="black", linewidth=1, linestyle="--", alpha=0.7)
    axes[1].set_xticks(positions, labels)
    axes[1].set_xlabel("Positivity Weight")
    axes[1].set_ylabel("Raw Minimum Density")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(positions, conservative_charge_error, marker="o", linewidth=2, label="Conservative")
    axes[2].plot(positions, baseline_charge_error, marker="s", linewidth=2, label="Baseline")
    axes[2].set_yscale("log")
    axes[2].set_xticks(positions, labels)
    axes[2].set_xlabel("Positivity Weight")
    axes[2].set_ylabel("Rollout Charge Error")
    axes[2].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIGURES / "positivity_activation_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_headline_profiles() -> None:
    config = replace(load_config(ROOT / "configs" / "10_headline" / "core_formal.yaml"), device="cpu")
    grid = Grid1D(num_cells=config.grid.num_cells, length=config.grid.length)
    reference_grid = build_reference_grid(grid, config.reference)
    simulator = ReferenceSheathSimulator(
        grid=reference_grid,
        physics=config.physics,
        reference=config.reference,
    )
    conservative_model = _load_model(
        OUTPUTS / "10_headline" / "conservative" / "best.pt",
        "conservative",
        config,
    )
    baseline_model = _load_model(
        OUTPUTS / "10_headline" / "baseline" / "best.pt",
        "baseline",
        config,
    )

    selected_steps = [0, 32, 64, 128]
    fine_reference_state = simulator.initial_state(seed=config.seed + 100)
    reference_state = project_state_to_grid(fine_reference_state, reference_grid, grid, config.physics)
    conservative_state = reference_state
    baseline_state = reference_state
    snapshots = {0: (reference_state, conservative_state, baseline_state)}

    for step in range(1, max(selected_steps) + 1):
        for kind, model, state_name in [
            ("conservative", conservative_model, "conservative_state"),
            ("baseline", baseline_model, "baseline_state"),
        ]:
            current_state = conservative_state if kind == "conservative" else baseline_state
            features = state_to_features(current_state, grid)
            inputs = torch.from_numpy(features).float().unsqueeze(0)
            with torch.no_grad():
                if kind == "conservative":
                    prediction = conservative_predict_next_detailed(model, inputs, config)["prediction"]
                else:
                    prediction, _ = direct_predict_next_with_aux(model, inputs, config)
            next_state = _tensor_to_state(prediction, config, kind)
            if state_name == "conservative_state":
                conservative_state = next_state
            else:
                baseline_state = next_state

        fine_reference_state = simulator.step(fine_reference_state, dt=config.time.dt)
        reference_state = project_state_to_grid(fine_reference_state, reference_grid, grid, config.physics)
        if step in selected_steps:
            snapshots[step] = (reference_state, conservative_state, baseline_state)

    cell_x = grid.cell_centers
    variables = [
        ("$n_e$", lambda state: state.electron_density),
        ("$n_i$", lambda state: state.ion_density),
        ("$\\phi_{cc}$", lambda state: 0.5 * (state.potential[:-1] + state.potential[1:])),
        ("$E$", lambda state: state.electric_field),
    ]
    colors = {
        "Reference": "black",
        "Conservative": "#1b9e77",
        "Baseline": "#d95f02",
    }

    fig, axes = plt.subplots(len(variables), len(selected_steps), figsize=(12.0, 8.6), sharex=True)
    for col, step in enumerate(selected_steps):
        reference, conservative, baseline = snapshots[step]
        states = {
            "Reference": reference,
            "Conservative": conservative,
            "Baseline": baseline,
        }
        for row, (ylabel, accessor) in enumerate(variables):
            ax = axes[row, col]
            for label, state in states.items():
                linestyle = "--" if label == "Baseline" else "-"
                linewidth = 1.7 if label == "Reference" else 1.4
                ax.plot(cell_x, accessor(state), label=label, color=colors[label], linestyle=linestyle, linewidth=linewidth)
            if row == 0:
                ax.set_title(f"step {step}", fontsize=10)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == len(variables) - 1:
                ax.set_xlabel("$x$")
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Headline Rollout Profile Snapshots", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(FIGURES / "headline_profile_snapshots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def git_short_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def write_build_metadata() -> None:
    content = (
        f"\\renewcommand{{\\artifactcommit}}{{{git_short_hash()}}}\n"
        f"\\renewcommand{{\\artifactbuilddate}}{{{datetime.now().strftime('%Y-%m-%d %H:%M')}}}\n"
    )
    BUILD_METADATA.write_text(content, encoding="utf-8")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, str]] = {}
    copy_figure("10_headline/report/final_metric_bars.png", "headline_metric_bars.png", manifest)
    copy_figure("10_headline/report/rollout_mean_mse.png", "headline_rollout_mse.png", manifest)
    copy_figure("10_headline/report/rollout_charge_error.png", "headline_charge_error.png", manifest)
    copy_figure("10_headline/report/rollout_min_density.png", "headline_min_density.png", manifest)
    copy_figure("10_headline/report/trajectory_examples.png", "headline_trajectory_examples.png", manifest)
    copy_figure("71_model_capacity_v2/layers_4/report/final_metric_bars.png", "layers4_tradeoff_bars.png", manifest)
    copy_figure(
        "82_positivity_activation_v3/positivity_1p0/report/final_metric_bars.png",
        "positivity1_tradeoff_bars.png",
        manifest,
    )
    plot_stability_sweep()
    manifest["stability_sweep.png"] = {
        "kind": "generated",
        "source": "20_stability/rollout_*/eval_summary.json",
        "target": str((FIGURES / "stability_sweep.png").relative_to(ROOT)),
    }
    plot_positivity_activation()
    manifest["positivity_activation_diagnostics.png"] = {
        "kind": "generated",
        "source": "82_positivity_activation_v3/positivity_*/eval_summary.json",
        "target": str((FIGURES / "positivity_activation_diagnostics.png").relative_to(ROOT)),
    }
    plot_headline_profiles()
    manifest["headline_profile_snapshots.png"] = {
        "kind": "generated",
        "source": "outputs/10_headline/{conservative,baseline}/best.pt and configs/10_headline/core_formal.yaml",
        "target": str((FIGURES / "headline_profile_snapshots.png").relative_to(ROOT)),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    write_build_metadata()
    print(FIGURES)


if __name__ == "__main__":
    main()
