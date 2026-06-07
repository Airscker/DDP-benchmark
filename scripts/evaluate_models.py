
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
from pinn_plasma.evaluate import evaluate_models_to_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate conservative and baseline plasma models.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to saved dataset .npz file.")
    parser.add_argument("--conservative-checkpoint", type=Path, required=True, help="Checkpoint for conservative model.")
    parser.add_argument("--baseline-checkpoint", type=Path, required=True, help="Checkpoint for baseline model.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON summary path.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = load_dataset(args.dataset)
    evaluate_models_to_path(
        config=config,
        dataset=dataset,
        conservative_checkpoint=args.conservative_checkpoint,
        baseline_checkpoint=args.baseline_checkpoint,
        output_path=args.output,
    )
    print(args.output)


if __name__ == "__main__":
    main()
