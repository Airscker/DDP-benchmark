from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pinn_plasma.config import load_config
from pinn_plasma.dataset import load_dataset
from pinn_plasma.train import train_rollout_baseline_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the direct-state baseline with autoregressive rollout loss.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to saved dataset .npz file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store checkpoints and metrics.")
    parser.add_argument("--rollout-horizon", type=int, default=4, help="Number of autoregressive steps per training sample.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = load_dataset(args.dataset)
    result = train_rollout_baseline_model(
        config,
        dataset,
        args.output_dir,
        rollout_horizon=args.rollout_horizon,
    )
    print(result["best_checkpoint"])


if __name__ == "__main__":
    main()
