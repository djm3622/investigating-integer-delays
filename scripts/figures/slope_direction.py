"""Figure 2: how often the loss slope points toward the true delay, by loss, excitation and delay.

Each case moves one delay, the loop delay L or the pluck position p, with the other parameters at truth.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.signals import magnitude, make_loss, single_source_cases, synth

LOSSES = ("log", "lin", "tilt", "whitened")
DELAYS = ("L", "p")
STEP = 1e-3
DRAWS = 150  # delays per case, delay and regime


def delay_range(case: dict, delay: str) -> tuple[float, float]:
    """Where the drawn delays may lie: the L grid, or pluck positions below L."""
    if delay == "L":
        return 100.0, 200.0
    return (1.5 if case["kind"] == "triangle" else 3.0), min(100.0, case["L"] - 1.0)


def directions(case: dict) -> list[dict]:
    """Fraction of drawn delays whose slope points to the truth, the other parameters at truth."""
    rng = np.random.default_rng(1000 * case["instance"] + (case["kind"] == "triangle"))
    K, a = case["K"], case["a"]
    target = magnitude(synth(case["kind"], float(case["L"]), float(case["p"]), K, a))
    losses = [make_loss(name, target) for name in LOSSES]
    rows = []
    for delay in DELAYS:
        true = float(case[delay])

        def signal(value):
            L, p = (value, float(case["p"])) if delay == "L" else (float(case["L"]), value)
            return magnitude(synth(case["kind"], L, p, K, a))

        def toward(value):
            up, down = signal(value + STEP), signal(value - STEP)
            return [(f(up) - f(down)) * (value - true) > 0 for f in losses]

        low, high = delay_range(case, delay)
        for regime, (start, stop) in (("coarse", (low, high)),
                                      ("fine", (max(low, 0.9 * true), min(high, 1.1 * true)))):
            values = rng.uniform(start, stop, 4 * DRAWS)
            values = values[np.abs(values - true) >= 0.5][:DRAWS]
            fractions = np.mean([toward(value) for value in values], axis=0)
            rows += [{**case, "delay": delay, "loss": name, "regime": regime, "toward_truth": float(value)}
                     for name, value in zip(LOSSES, fractions)]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/figures/slope_direction.pdf"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(directions, single_source_cases()) for row in result]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
    for row_axes, delay in zip(axes, DELAYS):
        for axis, kind in zip(row_axes, ("comb", "triangle")):
            for offset, regime in ((-0.2, "coarse"), (0.2, "fine")):
                def mean(name, keep=lambda K: True):
                    values = [r["toward_truth"] for r in rows if r["kind"] == kind and r["delay"] == delay
                              and r["loss"] == name and r["regime"] == regime and keep(r["K"])]
                    return np.mean(values) if values else np.nan
                x = np.arange(len(LOSSES)) + offset
                axis.bar(x, [mean(name) for name in LOSSES], 0.38, label=regime)
                axis.plot(x, [mean(name, lambda K: K < 0.9) for name in LOSSES], "k^", ms=4,
                          label="K < 0.9" if regime == "fine" else None)
                axis.plot(x, [mean(name, lambda K: K >= 0.96) for name in LOSSES], "kv", ms=4, mfc="w",
                          label="K ≥ 0.96" if regime == "fine" else None)
                print(kind, delay, regime, *(f"{name} {mean(name):.2f}" for name in LOSSES))
            axis.axhline(0.5, color="k", ls="--", lw=0.8)
            axis.set_xticks(range(len(LOSSES)), LOSSES)
            axis.set_title(f"{kind}, {delay}")
        row_axes[0].set(ylabel=f"Slope toward the true {delay}", ylim=(0, 1.02))
    axes[0, 0].legend(fontsize=6, loc="upper left")
    figure.tight_layout()
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
