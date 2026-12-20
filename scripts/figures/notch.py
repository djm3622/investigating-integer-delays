"""Figure 1: the log loss along integer delay errors, against the closed form, and its notch width.

(a) Loop delay L, comb: squared log loss over P(K), with the closed-form value at +/-1.
(b) Pluck position p, comb: squared log loss over pi^2/6 (1 - gcd(p, p0)^2 / (p p0)), the closed form of
    the pluck 1 - z^-p; the triangle has no closed form and is shown over its own median plateau.
(c) Half-width of the L notch across windows and signal lengths, and with no window at all.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.signals import (dilogarithm, infinite_magnitude, magnitude, make_loss, plateau,
                                     pluck_plateau, single_source_cases, synth)

ERRORS = np.round(np.arange(-8, 8.0001, 0.05), 2)
WINDOWS = {"rectangular": np.ones, "Hann": lambda n: 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n),
           "Blackman": lambda n: (0.42 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
                                  + 0.08 * np.cos(4 * np.pi * np.arange(n) / n))}
LENGTHS = {"rectangular": (2048, 4096, 8192, 16384, 32768), "Hann": (2048, 8192, 32768), "Blackman": (8192,)}
SPECTRA = ((lambda kind, L, p, K, a: magnitude(synth(kind, L, p, K, a)), "o-", "8,192 samples"),
           (infinite_magnitude, "x", "infinite response"))


def half_width(loss: np.ndarray) -> float:
    """Half the width of the notch at half the depth of the plateau."""
    half = np.median(loss[np.abs(ERRORS) >= 4]) / 2
    center = int(np.argmin(np.abs(ERRORS)))
    right = left = center
    while right < len(ERRORS) - 1 and loss[right] < half:
        right += 1
    while left > 0 and loss[left] < half:
        left -= 1
    return (ERRORS[right] - ERRORS[left]) / 2


def notch_widths(case: dict) -> dict:
    """Half-width of the log-loss notch in L per (window, length), and for the infinite response."""
    parameters = case["p"], case["K"], case["a"]
    widths = {}
    for name, lengths in LENGTHS.items():
        for n in lengths:
            window = WINDOWS[name](n)
            loss = make_loss("log", magnitude(synth(case["kind"], case["L"], *parameters, n) * window))
            widths[name, n] = half_width(np.array(
                [loss(magnitude(synth(case["kind"], case["L"] + d, *parameters, n) * window)) for d in ERRORS]))
    loss = make_loss("log", infinite_magnitude(case["kind"], case["L"], *parameters))
    widths["none", 8192] = half_width(np.array(
        [loss(infinite_magnitude(case["kind"], case["L"] + d, *parameters)) for d in ERRORS]))
    return widths


def loop_delay_panel(axis, cases: list[dict], instances: list[int]) -> None:
    for color, instance in zip(("C0", "C3"), instances):
        case = next(c for c in cases if c["kind"] == "comb" and c["instance"] == instance)
        K, a, p, errors = case["K"], case["a"], case["p"], np.arange(-12, 13)
        delays = case["L"] + errors
        keep = (delays >= 100) & (delays <= 200)
        for spectrum, marker, label in SPECTRA:
            loss = make_loss("log_squared", spectrum("comb", case["L"], p, K, a))
            axis.plot(errors[keep], [loss(spectrum("comb", L, p, K, a)) / plateau(K) for L in delays[keep]],
                      marker, color=color, ms=4, lw=1, label=f"K = {K:g}, {label}")
        axis.plot([-1, 1], [1 - dilogarithm(K * K / 4) / plateau(K)] * 2, "_", color=color, ms=14)
    axis.axhline(1, color="k", lw=0.6)
    axis.set(xlabel="Integer error in L", ylabel="Squared log loss / P(K)", title="(a) loop delay, comb")
    axis.legend(fontsize=6)


def pluck_panel(axis, cases: list[dict], instances: list[int]) -> None:
    for color, (kind, instance) in zip(("C0", "C3", "C1"), [("comb", i) for i in instances] + [("triangle", 0)]):
        case = next(c for c in cases if c["kind"] == kind and c["instance"] == instance)
        L, p0, K, a = case["L"], case["p"], case["K"], case["a"]
        positions = np.arange(max(3, p0 - 12), min(100, L - 2, p0 + 12) + 1)
        for spectrum, marker, label in SPECTRA:
            loss = make_loss("log_squared", spectrum(kind, L, p0, K, a))
            values = np.array([loss(spectrum(kind, L, p, K, a)) for p in positions])
            if kind == "comb":
                scale = np.array([pluck_plateau(p, p0) if p != p0 else 1.0 for p in positions])
            else:
                scale = np.median(values[np.abs(positions - p0) >= 2])
            axis.plot(positions - p0, values / scale, marker, color=color, ms=4, lw=1,
                      label=f"{kind}, p0 = {p0}, {label}")
    axis.axhline(1, color="k", lw=0.6)
    axis.set(xlabel="Integer error in p", ylabel="Squared log loss / plateau", title="(b) pluck position")
    axis.legend(fontsize=6)


def width_panel(axis, cases: list[dict]) -> None:
    widths = [(case["kind"], notch_widths(case)) for case in cases]
    for color, kind in (("C0", "comb"), ("C1", "triangle")):
        for name, style in (("rectangular", "o-"), ("Hann", "s--"), ("Blackman", "^"), ("none", "x")):
            lengths = LENGTHS.get(name, (8192,))
            axis.plot(lengths, [np.median([w[name, n] for k, w in widths if k == kind]) for n in lengths], style,
                      color=color, ms=4, lw=1, label=f"{kind}, {'no window' if name == 'none' else name}")
    axis.set_xscale("log", base=2)
    axis.set(xlabel="Signal length", ylabel="L notch half-width (samples)", ylim=(0, 2), title="(c) leakage")
    axis.legend(fontsize=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/figures/notch.pdf"))
    parser.add_argument("--comb-instances", type=int, nargs="+", default=[1, 29],
                        help="Single-source comb cases to draw: one well damped, one lightly damped")
    args = parser.parse_args()
    cases = single_source_cases()
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 2.9))
    loop_delay_panel(axes[0], cases, args.comb_instances)
    pluck_panel(axes[1], cases, args.comb_instances)
    width_panel(axes[2], cases)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
