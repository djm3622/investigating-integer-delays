"""Loss and share of correct delays against the step, for each system, from run_standard_losses.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.cases import ROOT
from fitting.standard_losses import FAMILIES, FORMS

COLOURS = {"std": "#2a78d6", "lin": "#eb6834", "tilt": "#1baf7a"}
LABELS = {"std": "Published", "lin": "Linear", "tilt": "Tilted"}
SYSTEMS = {"comb": "Comb string", "triangle": "Triangle string", "reflection": "Single reflection", "echo": "Echo",
           "schroeder": "Schroeder comb", "damped": "Damped comb", "pitch_predictor": "Pitch predictor"}


def load(folder: Path, loss: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Steps, losses (steps, fits) and absolute delay errors (steps, fits) over the batches."""
    runs = [json.loads(path.read_text()) for path in sorted(folder.glob(f"{loss}_*.json"))]
    if not runs:
        return None
    losses = np.hstack([run["trace"]["loss"] for run in runs])
    errors = np.hstack([np.array([row[0] for row in run["trace"]["delays"]]) - run["true_delay"] for run in runs])
    return np.array(runs[0]["trace"]["step"]), losses, abs(errors)


def draw(root: Path, family: str, name: str, path: Path) -> None:
    figure, axes = plt.subplots(2, len(SYSTEMS), figsize=(16.5, 4.9), sharey="row", layout="constrained")
    for column, (system, title) in zip(axes.T, SYSTEMS.items()):
        folder = root / (system if system in ("comb", "triangle") else f"{system}_{name}")
        for form in FORMS:
            curves = load(folder, f"{family}-{form}")
            if curves is None:
                continue
            step, losses, errors = curves
            relative = losses / losses[0]
            column[0].plot(step, np.median(relative, 1), color=COLOURS[form], lw=2, label=LABELS[form])
            column[0].fill_between(step, *np.quantile(relative, [0.25, 0.75], 1), color=COLOURS[form], alpha=0.15, lw=0)
            column[1].plot(step, (errors <= 0.5).mean(1), color=COLOURS[form], lw=2)
        column[0].set(yscale="log", title=title)
        column[1].set(ylim=(0, 1.02), xlabel="Step")
        for axis in column:
            axis.grid(axis="y", color="#e6e6e6", lw=0.7)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Loss / loss at start")
    axes[1, 0].set_ylabel("Share within half a sample")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "output/standard_losses/reduced_clean")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--inputs", nargs="+", default=["impulse", "noise", "sweep"])
    parser.add_argument("--output", type=Path, default=ROOT / "output/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.families:
        for name in args.inputs:
            draw(args.runs, family, name, args.output / f"loss_curves_{args.runs.name}_{family}_{name}.pdf")


if __name__ == "__main__":
    main()
