from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
CONFIGS = ROOT / "configs"
TABLE_DIR = ROOT / "manuscript" / "tables"

ACTIVE_FAMILIES = [
    "10_headline",
    "15_multi_seed",
    "18_harder_regimes",
    "19_core_ablation",
    "20_stability",
    "23_learned_value_v2",
    "31_generalization_v2",
    "41_mesh_resolution_v2",
    "51_data_regime_v2",
    "61_training_duration_v2",
    "71_model_capacity_v2",
    "81_loss_weights_v2",
    "82_positivity_activation_v3",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _config_for_output(output_path: Path) -> Path:
    relative = output_path.parent.relative_to(OUTPUTS)
    if str(relative) == "10_headline":
        return CONFIGS / "10_headline" / "core_formal.yaml"
    return CONFIGS / relative.with_suffix(".yaml")


def _float(value: Any) -> float:
    return float(value)


def _fmt(value: float) -> str:
    if abs(value) >= 1.0e3 or (abs(value) > 0.0 and abs(value) < 1.0e-2):
        return f"{value:.2e}"
    return f"{value:.3g}"


def collect_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in ACTIVE_FAMILIES:
        for summary_path in sorted((OUTPUTS / family).glob("**/eval_summary.json")):
            config_path = _config_for_output(summary_path)
            if not config_path.exists():
                raise FileNotFoundError(f"Missing config for {summary_path}: {config_path}")
            summary = _load_json(summary_path)
            config = _load_yaml(config_path)
            case = str(summary_path.parent.relative_to(OUTPUTS))
            conservative = summary["conservative"]
            baseline = summary["baseline"]
            grid = config["grid"]
            time = config["time"]
            dataset = config["dataset"]
            training = config["training"]
            evaluation = config["evaluation"]
            model = config["model"]
            physics = config["physics"]
            reference = config.get("reference", {})
            rows.append(
                {
                    "case": case,
                    "config": str(config_path.relative_to(ROOT)),
                    "seed": config["seed"],
                    "grid_cells": grid["num_cells"],
                    "dt": time["dt"],
                    "train_steps": time["num_steps"],
                    "train_trajectories": dataset["num_trajectories"],
                    "supervised_samples": int(dataset["num_trajectories"]) * int(time["num_steps"]),
                    "eval_trajectories": evaluation["num_trajectories"],
                    "rollout_steps": evaluation["rollout_steps"],
                    "epochs": training["epochs"],
                    "hidden_size": model["hidden_size"],
                    "num_layers": model["num_layers"],
                    "correction_scale": model.get("correction_scale", 0.0),
                    "positivity_weight": training["positivity_weight"],
                    "conservation_weight": training["conservation_weight"],
                    "left_potential": physics["left_potential"],
                    "right_potential": physics["right_potential"],
                    "electron_mobility": physics["electron_mobility"],
                    "ion_mobility": physics["ion_mobility"],
                    "electron_diffusivity": physics["electron_diffusivity"],
                    "ion_diffusivity": physics["ion_diffusivity"],
                    "teacher_grid_factor": reference.get("teacher_grid_factor", 1),
                    "hidden_flux_scale": reference.get("hidden_flux_scale", 0.0),
                    "conservative_one_step_mse": conservative["one_step_mse"],
                    "baseline_one_step_mse": baseline["one_step_mse"],
                    "conservative_rollout_mse": conservative["rollout_mse"],
                    "baseline_rollout_mse": baseline["rollout_mse"],
                    "conservative_charge_error": conservative["rollout_charge_error"],
                    "baseline_charge_error": baseline["rollout_charge_error"],
                    "conservative_min_density": conservative["rollout_min_density"],
                    "baseline_min_density": baseline["rollout_min_density"],
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "all_active_evaluations.csv"
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, Any]]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "all_active_evaluations.tex"
    lines = [
        "\\scriptsize",
        "\\begin{longtable}{@{}p{0.32\\linewidth}rrrrrrrr@{}}",
        "\\caption{Complete active comparative evaluation registry. Full configuration fields and all four metrics for both models are stored in the companion CSV file. Abbreviations: Cons., conservative model; Base., direct baseline; CE, rollout charge error.} \\label{tab:all-active-evaluations}\\\\",
        "\\toprule",
        "Case & $N_x$ & Steps & Traj. & Eval & Cons. MSE & Base MSE & Cons. CE & Base CE \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "Case & $N_x$ & Steps & Traj. & Eval & Cons. MSE & Base MSE & Cons. CE & Base CE \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for index, row in enumerate(rows, start=1):
        case = str(row["case"]).replace("_", " ").replace("/", " / ")
        lines.append(
            f"{index}. {case} & "
            f"{row['grid_cells']} & {row['train_steps']} & {row['train_trajectories']} & {row['rollout_steps']} & "
            f"{_fmt(_float(row['conservative_rollout_mse']))} & {_fmt(_float(row['baseline_rollout_mse']))} & "
            f"{_fmt(_float(row['conservative_charge_error']))} & {_fmt(_float(row['baseline_charge_error']))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{longtable}", "\\normalsize", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = collect_rows()
    if len(rows) != 64:
        raise RuntimeError(f"Expected 64 active evaluation rows, found {len(rows)}")
    write_csv(rows)
    write_latex(rows)
    print(f"Wrote {len(rows)} rows to {TABLE_DIR}")


if __name__ == "__main__":
    main()
