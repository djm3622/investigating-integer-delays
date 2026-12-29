"""Loss and share of correct delays against the step, for each system, from run_standard_losses.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fitting.losses import FAMILIES, FORMS
from scripts.figures.output import FIGURES, save_figure
from scripts.runs import INPUTS, RUNS, load_runs, system_name

COLOURS = {"std": "#2a78d6", "lin": "#eb6834", "tilt": "#1baf7a", "logtilt": "#7b3fb5"}
LABELS = {"std": "Published", "lin": "Linear", "tilt": "Tilted", "logtilt": "Tilted log"}
SYSTEMS = {"comb": "Comb string", "triangle": "Triangle string", "reflection": "Single reflection", "echo": "Echo",
           "schroeder": "Schroeder comb", "damped": "Damped comb", "pitch_predictor": "Pitch predictor"}


def curves(runs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps, losses (steps, fits) and absolute delay errors (steps, fits) over the batches."""
    losses = np.hstack([run["trace"]["loss"] for run in runs])
    errors = np.hstack([np.array([row[0] for row in run["trace"]["delays"]]) - run["true_delay"] for run in runs])
    return np.array(runs[0]["trace"]["step"]), losses, abs(errors)


def draw(root: Path, family: str, name: str, path: Path) -> None:
    figure, axes = plt.subplots(2, len(SYSTEMS), figsize=(16.5, 4.9), sharey="row", layout="constrained")
    for column, (system, title) in zip(axes.T, SYSTEMS.items()):
        for form in FORMS:
            runs = load_runs(root / system_name(system, name), f"{family}-{form}")
            if not runs:
                continue
            step, losses, errors = curves(runs)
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
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    save_figure(path, figure)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS / "reduced_clean", help="Folder of one run")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--inputs", nargs="+", default=INPUTS)
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    if not any(args.runs.glob("*/*.json")):
        parser.error(f"no runs in {args.runs}")
    for family in args.families:
        for name in args.inputs:
            draw(args.runs, family, name, args.output / f"loss_curves_{args.runs.name}_{family}_{name}.pdf")


if __name__ == "__main__":
    main()
