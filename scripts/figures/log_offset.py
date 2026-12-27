"""Ablation of the offset inside the log: exact recovery, and how often the slope points to the true loop delay.

The loss is the single-spectrum log distance with log(offset + magnitude). The recovery comes from
run_standard_losses.py; the slope is computed here, with the other parameters at the truth.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from data.cases import ROOT
from fitting.losses import EPS
from fitting.standard_losses import StandardLoss
from model.batched import DTYPE, BatchedString
from scripts.score_standard_losses import exact_by_target, interval

OFFSETS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
SETTINGS = (EPS, *OFFSETS, None)                    # None: linear magnitudes, the limit of a large offset
POSITIONS = (-1.4, 0, 1, 2, 3, 4, 5, 6.4)
LABELS = ("$10^{-7}$", "0.001", "0.01", "0.1", "1", "10", "100", "Linear")
KINDS = {"comb": ("Comb", "#4d4d4d", "s"), "triangle": ("Triangle", "#7b3fb5", "o")}
RANGES = {"reduced": ("-", None), "extended": ("--", "white")}
DRAWS = 64          # delays per string
NEAR = 2            # samples around the truth that are left out
CONFIG = ROOT / "configs/standard_losses.yaml"


def recovery(root: Path, range_name: str, kind: str, offset: float | None) -> np.ndarray:
    """(strings, starts) of exact fits."""
    suffix = "" if offset in (EPS, None) else f"_offset{offset:g}"
    folder = root / f"{range_name}_clean{suffix}" / kind
    exact = exact_by_target(folder, "one-lin" if offset is None else "one-std")
    if len(exact) == 0:
        raise SystemExit(f"No runs in {folder}")
    return exact


def slope_directions(job: tuple[str, str]) -> np.ndarray:
    """(settings, strings) share of drawn delays from which descent moves L toward the truth."""
    torch.set_num_threads(1)
    range_name, kind = job
    config = yaml.safe_load(CONFIG.read_text())["strings"]
    low, high = config["ranges"][range_name]["L"]
    synthesize = BatchedString(kind, config["n_samples"], high)
    generator = torch.Generator().manual_seed(1)
    shares = []
    for case in json.loads((ROOT / config["cases"]).read_text())[range_name][kind]:
        truth = torch.tensor(case, dtype=DTYPE)[:, None]
        L_true, p, K, a = truth
        L = low + (high - low) * torch.rand(DRAWS, generator=generator, dtype=DTYPE)
        L = L[(L > p + 4) & ((L - L_true).abs() > NEAR)].requires_grad_()
        signal, target = synthesize(L, *(v.expand(len(L)) for v in (p, K, a))), synthesize(*truth)
        row = []
        for offset in SETTINGS:
            loss = (StandardLoss("one-lin", target, len(L)) if offset is None
                    else StandardLoss("one-std", target, len(L), offset=offset))
            slope, = torch.autograd.grad(loss(signal).sum(), L, retain_graph=True)
            row.append((slope * (L.detach() - L_true) > 0).to(DTYPE).mean().item())
        shares.append(row)
    return np.array(shares).T


def draw(rows: list[dict], path: Path) -> None:
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True, layout="constrained")
    for axis, measure in zip(axes, ("exact", "toward_truth")):
        for shift, (range_name, (line, face)) in zip((-0.07, 0.07), RANGES.items()):
            for kind, (label, colour, marker) in KINDS.items():
                values = np.array([[r["mean"], r["low"], r["high"]] for r in rows if r["measure"] == measure
                                   and r["range"] == range_name and r["kind"] == kind])
                x = np.array(POSITIONS) + shift
                axis.plot(x[1:-1], values[1:-1, 0], line, color=colour, lw=1.3)
                axis.errorbar(x, values[:, 0], abs(values[:, 1:] - values[:, :1]).T, fmt=marker, color=colour,
                              mfc=face or colour, ms=4, elinewidth=0.8, label=f"{label}, {range_name} range")
        axis.grid(axis="y", color="#e6e6e6", lw=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set(ylabel="Exact recovery", ylim=(-0.04, 1.0), yticks=np.arange(0, 1.1, 0.25))
    axes[1].set(ylabel="Slope toward true $L$", ylim=(0.35, 1.0), yticks=np.arange(0.4, 1.1, 0.2),
                xticks=POSITIONS, xlim=(-1.8, 6.9), xlabel=r"Offset $\varepsilon$ in $\log(\varepsilon+|X|)$")
    axes[1].set_xticklabels(LABELS)
    axes[1].axhline(0.5, color="#8a8a8a", ls=":", lw=1, zorder=0)
    axes[1].annotate("chance", (6.75, 0.5), xytext=(0, 2), textcoords="offset points", ha="right", fontsize=7,
                     color="#5f5f5f")
    for axis, letter in zip(axes, "ab"):
        axis.set_title(f"({letter})", loc="left", fontsize=8)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False,
                  columnspacing=1.2, handletextpad=0.3)
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "output/standard_losses")
    parser.add_argument("--output", type=Path, default=ROOT / "output/figures/log_offset.pdf")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(range_name, kind) for range_name in RANGES for kind in KINDS]
    exact = {job: [recovery(args.runs, *job, offset) for offset in SETTINGS] for job in jobs}
    with ProcessPoolExecutor(args.workers) as pool:
        slopes = dict(zip(jobs, pool.map(slope_directions, jobs)))
    rows = []
    for job in jobs:
        for measure, groups in (("exact", exact[job]), ("toward_truth", [s[:, None] for s in slopes[job]])):
            for offset, group in zip(SETTINGS, groups):
                mean, low, high = interval([group])
                rows.append({"measure": measure, "range": job[0], "kind": job[1],
                             "offset": "linear" if offset is None else f"{offset:g}", "mean": mean, "low": low,
                             "high": high})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for measure in ("exact", "toward_truth"):
        for job in jobs:
            print(measure, *job, *(f"{r['offset']} {r['mean']:.2f}" for r in rows
                                   if r["measure"] == measure and (r["range"], r["kind"]) == job))
    draw(rows, args.output)


if __name__ == "__main__":
    main()
