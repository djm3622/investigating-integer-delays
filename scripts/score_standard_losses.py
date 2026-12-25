"""Rates of exact recovery from run_standard_losses.py, with bootstrap intervals over the targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from data.cases import ROOT
from fitting.standard_losses import STANDARD_LOSSES

FOUR_EFFECTS = ("reflection", "echo", "schroeder", "damped")
INPUTS = ("impulse", "noise", "sweep")


def exact_by_target(folder: Path, loss: str) -> np.ndarray:
    """(targets, starts) of exact fits over every batch of one model, input and loss."""
    runs = [json.loads(path.read_text()) for path in sorted(folder.glob(f"{loss}_*.json"))]
    if not runs:
        return np.empty((0, 1))
    starts = 4 if runs[0]["input"] is None else 1
    return np.concatenate([np.array(run["exact"], float).reshape(-1, starts) for run in runs])


def interval(groups: list[np.ndarray], draws: int = 5000) -> tuple[float, float, float]:
    """Mean over models of the rate, and its 95% interval from resampling targets within each model."""
    generator = np.random.default_rng(0)
    samples = [g.mean(1)[generator.integers(0, len(g), (draws, len(g)))].mean(1) for g in groups]
    return (float(np.mean([g.mean() for g in groups])), *np.quantile(np.mean(samples, 0), [0.025, 0.975]))


def columns() -> dict[str, list[str]]:
    table = {"comb": ["comb"], "triangle": ["triangle"]}
    for name in INPUTS:
        table[f"effects {name}"] = [f"{model}_{name}" for model in FOUR_EFFECTS]
    for name in INPUTS:
        table[f"pitch {name}"] = [f"pitch_predictor_{name}"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/standard_losses")
    parser.add_argument("--runs", nargs="+", default=["reduced_clean", "extended_clean"])
    args = parser.parse_args()
    for run in args.runs:
        print(f"\n## {run}\n\n| loss | " + " | ".join(columns()) + " |\n|" + "---|" * (len(columns()) + 1))
        for loss in STANDARD_LOSSES:
            cells = []
            for folders in columns().values():
                groups = [exact_by_target(args.output / run / folder, loss) for folder in folders]
                if any(len(g) == 0 for g in groups):    # a mean needs every model
                    cells.append("")
                else:
                    cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*interval(groups)))
            print(f"| {loss} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
