#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pinn_plasma.reporting import export_experiment_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a paper-style figure and CSV bundle from completed experiment artifacts.")
    parser.add_argument("--conservative-summary", type=Path, required=True, help="Path to conservative training summary.json.")
    parser.add_argument("--baseline-summary", type=Path, required=True, help="Path to baseline training summary.json.")
    parser.add_argument("--evaluation-summary", type=Path, required=True, help="Path to evaluation summary JSON.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for figure and CSV outputs.")
    args = parser.parse_args()

    export_experiment_report(
        conservative_summary_path=args.conservative_summary,
        baseline_summary_path=args.baseline_summary,
        evaluation_summary_path=args.evaluation_summary,
        output_dir=args.output_dir,
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
