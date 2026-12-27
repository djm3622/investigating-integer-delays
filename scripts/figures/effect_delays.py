"""The log-loss result for delays outside strings: feedback echo, Schroeder comb, damped comb.

Each system is H = E / (1 - g G e^{-j omega D}), with an excitation E that does not depend on D. For G = 1
the squared log loss is Li2(g^2) for every D != D0. The slope test is that of slope_direction.py, on D.
Signals are 16,384 samples: the infinite response is built on a 16x finer grid, inverse-transformed and
truncated, so the delay is an exact fractional delay.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from data.excitations import SAMPLE_RATE
from scripts.figures.output import save_figure, write_csv
from scripts.figures.signals import dilogarithm, loop_response, magnitude, make_loss, slopes_toward_truth

N = 16384
FINE = 16 * N
GAINS = (0.5, 0.7, 0.9, 0.95, 0.98)
LOSSES = ("log", "log_squared", "lin", "tilt", "whitened")
CASES = 8            # true delays per system and gain
DRAWS = 50           # delays per case and regime
SYSTEMS = {          # name: (damping of the loop, excitation)
    "echo, white": (0.0, "white"),
    "echo, speech-like": (0.0, "speech"),
    "echo, omega^-2": (0.0, "red"),
    "Schroeder comb": (0.0, "impulse"),
    "damped comb": (0.3, "impulse"),
}


def burst(kind: str, rng: np.random.Generator) -> np.ndarray:
    """The excitation: an impulse, a white or omega^-2 noise burst, or a speech-like burst."""
    if kind == "impulse":
        return np.array([1.0])
    if kind == "white":
        return rng.standard_normal(512)
    if kind == "red":  # two leaky integrators: |E| falls as omega^-2, like the triangle pluck
        return lfilter([1.0], [1.0, -0.995], lfilter([1.0], [1.0, -0.995], rng.standard_normal(512)))
    x = rng.standard_normal(2048)
    for formant in (700, 1220, 2600):  # resonances of 100 Hz bandwidth at fs = 16 kHz
        r, theta = np.exp(-np.pi * 100 / SAMPLE_RATE), 2 * np.pi * formant / SAMPLE_RATE
        x = lfilter([1 - r], [1, -2 * r * np.cos(theta), r * r], x)
    return lfilter([1.0], [1.0, -0.9], x) * np.hanning(2048)


def run(job: tuple[str, float, int]) -> dict:
    system, g, index = job
    damping, excitation = SYSTEMS[system]
    rng = np.random.default_rng([list(SYSTEMS).index(system), GAINS.index(g), index])
    e = burst(excitation, rng)
    E_fine, E = np.fft.rfft(e, FINE), np.fft.rfft(e, N)
    D0 = float(rng.uniform(150, 500))

    def infinite(D):
        return np.abs(E * loop_response(D, g, damping, N))

    def finite(D):
        return magnitude(np.fft.irfft(E_fine * loop_response(D, g, damping, FINE), FINE)[:N])

    row = {"system": system, "g": g, "case": index, "D0": D0}
    for version, spectrum in (("infinite", infinite), ("finite", finite)):
        loss = make_loss("log_squared", spectrum(D0))
        far = [loss(spectrum(D0 + error)) for error in (7, -9, 13)]
        row[f"{version}_plateau_over_Li2"] = float(np.median(far) / dilogarithm(g * g))
    shares = slopes_toward_truth(LOSSES, finite, D0, 100.0, 600.0, DRAWS, rng)
    return row | {f"{regime}_{name}": share for (regime, name), share in shares.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/figures/effect_delays.pdf"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(system, g, index) for system in SYSTEMS for g in GAINS for index in range(CASES)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    write_csv(args.output.with_suffix(".csv"), rows)

    def mean(key, system, gains):
        return np.mean([r[key] for r in rows if r["system"] == system and r["g"] in gains])

    low_gains = (0.5, 0.7, 0.9)
    print("Slope toward the true D, g <= 0.9, coarse / fine")
    for system in SYSTEMS:
        print(f"  {system:18s}", *(f"{name} {mean('coarse_' + name, system, low_gains):.2f}/"
                                   f"{mean('fine_' + name, system, low_gains):.2f}" for name in LOSSES))
    print("Squared log plateau / Li2(g^2), infinite | finite, by g")
    for system in SYSTEMS:
        print(f"  {system:18s}", *(f"{g}: {mean('infinite_plateau_over_Li2', system, (g,)):.3f} | "
                                   f"{mean('finite_plateau_over_Li2', system, (g,)):.3f}" for g in GAINS))
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x = np.arange(len(SYSTEMS))
    for offset, name in zip(np.linspace(-0.3, 0.3, 4), ("log", "lin", "tilt", "whitened")):
        right.bar(x + offset, [mean("fine_" + name, s, low_gains) for s in SYSTEMS], 0.2, label=name)
    right.axhline(0.5, color="k", ls="--", lw=0.8)
    right.set_xticks(x, [s.replace(", ", "\n").replace(" comb", "\ncomb") for s in SYSTEMS], fontsize=6)
    right.set(ylabel="Slope toward the true D", title="fine, g ≤ 0.9", ylim=(0, 1.02))
    right.legend(fontsize=6, loc="lower right")
    for system in SYSTEMS:
        left.plot(GAINS, [mean("infinite_plateau_over_Li2", system, (g,)) for g in GAINS], "o-", ms=4, lw=1,
                  label=system)
    left.axhline(1, color="k", lw=0.6)
    left.set(xlabel="Loop gain g", ylabel="Squared log plateau / Li$_2$(g$^2$)")
    left.legend(fontsize=6)
    figure.tight_layout()
    save_figure(args.output, figure)


if __name__ == "__main__":
    main()
