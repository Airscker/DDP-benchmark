
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pinn_plasma.config import load_config
from pinn_plasma.dataset import generate_dataset, save_dataset
from pinn_plasma.logging_utils import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transient plasma sheath training dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz dataset path.")
    args = parser.parse_args()

    config = load_config(args.config)
    log_path = args.output.parent / "dataset_generation.log"
    logger = setup_logger(log_path, f"pinn_plasma.dataset.{args.output}")
    logger.info("Starting dataset generation")
    dataset = generate_dataset(config, logger=logger)
    save_dataset(dataset, args.output)
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(dataset.metadata, indent=2), encoding="utf-8")
    logger.info("Saved dataset to %s", args.output)
    logger.info("Saved metadata to %s", metadata_path)
    print(f"Saved dataset to {args.output}")


if __name__ == "__main__":
    main()
