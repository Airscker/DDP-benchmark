
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot rollout metrics from an evaluation summary JSON file.")
    parser.add_argument("--summary", type=Path, required=True, help="Path to evaluation summary JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Output plot path.")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    labels = list(summary.keys())
    values = [summary[label]["rollout_mse"] for label in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values)
    ax.set_ylabel("Rollout MSE")
    ax.set_title("Model Rollout Error")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
