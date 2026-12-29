"""Draws Figs. 1 to 3 and writes the rows of Table I.

Figs. 2 and 3 and the table read the fits of scripts/letter/fits.py.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np

from scripts.figures.output import FIGURES, save_figure
from scripts.figures.signals import magnitude, make_loss, plateau, synth
from scripts.letter.fits import OFFSETS
from scripts.letter.results import EFFECTS, FORMS, SIGNALS, load
from scripts.letter.theory import FIGURE_STRING, HIGH, LOW, midpoints
from scripts.runs import RUNS, interval

COLUMN, TEXT = 3.45, 7.1    # widths in inches
TEAL, ORANGE, MAGENTA = "#2E86AB", "#F18F01", "#A23B72"
COLOURS = {"std": TEAL, "logtilt": "#BFDDE8", "lin": ORANGE, "tilt": MAGENTA}
HATCHES = {"logtilt": ("//////", TEAL), "tilt": ("\\\\\\\\\\\\", "#C98AA8")}
PLUCKS = {"triangle": "Triangle pluck", "comb": "Flat pluck"}
FAMILIES = {"mr": "Multi-res.", "ddsp": "DDSP", "smooth": "Smooth", "one": "Single spec."}
MODELS = {"reflection": "Reflection", "echo": "Echo", "schroeder": "Schroeder comb", "damped": "Damped comb",
          "pitch_predictor": "Pitch predictor"}
TRUE_DELAY = 140            # of Fig. 1
STYLE = {"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.direction": "in",
         "ytick.direction": "in", "axes.grid": True, "grid.color": "#d9d9d9", "grid.linestyle": "--",
         "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.frameon": False, "hatch.linewidth": 0.5,
         "savefig.bbox": "tight", "savefig.pad_inches": 0.01}
LATEX = {"text.usetex": True,
         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}"}


def percent_axis(axis) -> None:
    axis.set(ylim=(0, 1.05), yticks=(0, 0.5, 1), yticklabels=("0", "50", "100"))


def bar(axis, x: float, estimate: tuple[float, float, float], width: float, form: str) -> None:
    mean, low, high = estimate
    axis.bar(x, mean, width, color=COLOURS[form])
    if form in HATCHES:
        hatch, colour = HATCHES[form]
        axis.bar(x, mean, width, color="none", edgecolor=colour, lw=0, hatch=hatch)
    axis.bar(x, mean, width, color="none", edgecolor="k", lw=0.4)
    axis.errorbar(x, mean, [[mean - low], [high - mean]], color="k", lw=0.6, capsize=1.3)


def form_handles() -> list[tuple[Patch, ...]]:
    """Legend keys, drawn on top of each other: the colour, the hatch if there is one, and the outline."""
    handles = []
    for form, colour in COLOURS.items():
        patches = [Patch(facecolor=colour)]
        if form in HATCHES:
            hatch, hatch_colour = HATCHES[form]
            patches.append(Patch(facecolor="none", edgecolor=hatch_colour, lw=0, hatch=hatch))
        handles.append((*patches, Patch(facecolor="none", edgecolor="k", lw=0.4)))
    return handles


def spectrum(job: tuple[str, float]) -> np.ndarray:
    kind, L = job
    return magnitude(synth(kind, L, **FIGURE_STRING))


def draw_landscape(slopes: list[dict], workers: int) -> Figure:
    """Fig. 1: loss against L for both plucks, the log loss near the truth, and the slope directions."""
    figure, axes = plt.subplots(1, 4, figsize=(TEXT, 1.75), width_ratios=(1.2, 1.15, 1.0, 1.05), layout="constrained")
    grid = np.arange(LOW, HIGH + 0.01, 0.25)
    with ProcessPoolExecutor(workers) as pool:
        for axis, (kind, title), letter in zip(axes, PLUCKS.items(), "ab"):
            target = spectrum((kind, TRUE_DELAY))
            spectra = list(pool.map(spectrum, [(kind, L) for L in grid], chunksize=50))
            for name, form, line in (("tilt", "tilt", "--"), ("lin", "lin", "-"), ("log", "std", "-")):
                values = np.array([make_loss(name, target)(M) for M in spectra])
                axis.plot(grid, values / values.max(), line, color=COLOURS[form], lw=0.9)
            axis.axvline(TRUE_DELAY, color="k", lw=0.6, ls=":")
            axis.set(title=f"({letter}) Loss, {title.lower()}", xlabel="Loop delay $L$ (samples)", xlim=(LOW, HIGH),
                     ylim=(0, 1.05), xticks=(70, 105, 140, 175, 210, 245), yticks=(0, 0.5, 1))
        axes[0].set_ylabel("Loss / maximum")
        errors = np.arange(-8, 9)
        spectra = list(pool.map(spectrum, [("comb", TRUE_DELAY + e) for e in errors]))
    target, K = spectrum(("comb", TRUE_DELAY)), FIGURE_STRING["K"]
    squared, absolute = (np.array([make_loss(name, target)(M) for M in spectra]) for name in ("log_squared", "log"))
    fine, w = np.linspace(-8, 8, 1601), midpoints(2048)
    closed = sum(K ** (2 * m) / m ** 2 * np.mean(np.cos(w / 2) ** (2 * m) * (1 - np.cos(np.outer(fine, w) * m)), 1)
                 for m in range(1, 60))
    axes[2].plot(fine, closed / plateau(K), "k", lw=0.8, label=r"$S(\Delta)$")
    axes[2].plot(errors, squared / plateau(K), "o", color=TEAL, ms=3, label="Squared")
    axes[2].plot(errors, absolute / np.median(absolute[abs(errors) >= 2]), "s", mfc="w", color=TEAL, ms=2.8, mew=0.7,
                 label="Absolute")
    axes[2].set(title="(c) Log loss near $L_0$", xlabel=r"Delay error $\Delta=L-L_0$", ylabel="Loss / plateau",
                ylim=(0, 1.12), yticks=(0, 0.5, 1), xticks=(-8, -4, 0, 4, 8))
    axes[2].legend(loc="lower left", fontsize=6.5, handlelength=0.8)
    for group, kind in enumerate(PLUCKS):
        for index, form in enumerate(COLOURS):
            shares = np.array([float(row["toward_truth"]) for row in slopes
                               if (row["kind"], row["family"], row["form"]) == (kind, "one", form)])
            bar(axes[3], index + 4.9 * group, interval([shares[:, None]]), 0.84, form)
    axes[3].axhline(0.5, color="k", lw=0.7, ls=":")
    percent_axis(axes[3])
    axes[3].set_xticks((1.5, 6.4), ("Triangle", "Flat"))
    axes[3].set(title="(d) Slope toward $L_0$", ylabel=f"Share of random $L$ ({percent_sign()})")
    figure.legend(form_handles(), ["Log", *list(FORMS.values())[1:]], loc="outside upper center", ncols=4)
    return figure


def percent_sign() -> str:
    return r"\%" if plt.rcParams["text.usetex"] else "%"


def draw_strings(root: Path) -> Figure:
    """Fig. 2: both delays (filled) and the loop delay alone (open), for four losses in four forms."""
    figure, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.1), sharex=True, layout="constrained")
    for axis, (kind, title), letter in zip(axes, PLUCKS.items(), "ab"):
        for group, family in enumerate(FAMILIES):
            for index, form in enumerate(COLOURS):
                x, loss = group + (index - 1.5) * 0.21, f"{family}-{form}"
                both, loop = interval([load(root, kind, loss)]), load(root, kind, loss, key="delay_exact").mean()
                colour = TEAL if form == "logtilt" else COLOURS[form]
                if loop > both[0]:
                    axis.bar(x, loop, 0.195, color="w", edgecolor=colour, lw=0.7)
                if both[0] > 0:
                    bar(axis, x, both, 0.195, form)
                else:
                    axis.text(x, 0.02, "0", ha="center", va="bottom", fontsize=6, color=colour)
        percent_axis(axis)
        axis.set(title=f"({letter}) {title}", xlim=(-0.5, 3.5), ylabel=f"Found ({percent_sign()})")
        axis.grid(axis="x", visible=False)
    axes[1].set_xticks(range(len(FAMILIES)), FAMILIES.values())
    figure.legend([*form_handles(), Patch(facecolor="w", edgecolor="k", lw=0.7)], [*FORMS.values(), "Loop alone"],
                  loc="outside upper center", ncols=5, handlelength=1, columnspacing=0.8)
    return figure


def wilson(found: np.ndarray) -> tuple[float, float, float]:
    """Rate and its 95% Wilson interval."""
    p, n, z = found.mean(), len(found), 1.96
    centre = (p + z * z / 2 / n) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return p, max(centre - half, 0), centre + half


def draw_dials(root: Path) -> Figure:
    """Fig. 3: the offset inside the log of the single spectrum, and the distance of the start."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.35), layout="constrained")
    positions = np.array([0, 1.8, 2.8, 3.8, 4.8, 5.8, 6.8, 8.6])
    for kind, colour, marker, line in (("triangle", "k", "s", "-"), ("comb", "0.5", "D", "--")):
        groups = [load(root, kind, "one-std"), *(load(root, kind, "one-std", offset=offset) for offset in OFFSETS),
                  load(root, kind, "one-lin")]
        rates = np.array([interval([group]) for group in groups])
        print(f"Fig. 3(a), {PLUCKS[kind]}:", *(f"{100 * rate:.0f}" for rate in rates[:, 0]))
        left.errorbar(positions, rates[:, 0], abs(rates[:, 1:] - rates[:, :1]).T, fmt=marker, color=colour, ms=3,
                      elinewidth=0.6, capsize=1.3)
        left.plot(positions[1:-1], rates[1:-1, 0], line, marker=marker, color=colour, lw=0.8, ms=3, label=PLUCKS[kind])
    left.set_xticks(positions, ["Log", "", "$-2$", "", "$0$", "", "$2$", "Lin."])
    left.set(title="(a) Offset", xlabel=r"$\log_{10}\varepsilon$")
    edges = (0, 0.1, 0.25, 0.5, 1, np.inf)
    for kind, form, label, marker, shift in (("triangle", "lin", "Triangle, linear", "s", -0.06),
                                             ("comb", "tilt", "Flat, tilted linear", "D", 0.06)):
        found, distance = (load(root, kind, f"mr-{form}", key=key).ravel() for key in ("exact", "start_distance"))
        rates = np.array([wilson(found[(distance >= low) & (distance < high)]) for low, high in zip(edges, edges[1:])])
        print(f"Fig. 3(b), {label}:", *(f"{100 * rate:.0f}" for rate in rates[:, 0]))
        right.errorbar(np.arange(5) + shift, rates[:, 0], abs(rates[:, 1:] - rates[:, :1]).T, fmt=marker,
                       color=COLOURS[form], ms=3, elinewidth=0.6, capsize=1.3, label=label)
    right.set_xticks((0.5, 1.5, 2.5, 3.5), ("10", "25", "50", "100"))
    right.set(title="(b) Reach", xlabel=rf"$|L_{{\mathrm{{start}}}}-L_0|/L_0$ ({percent_sign()})")
    for axis in (left, right):
        percent_axis(axis)
        axis.set(ylabel=f"Found ({percent_sign()})", ylim=(-0.05, 1.05))
        axis.legend(fontsize=6, handletextpad=0.4, borderaxespad=0.3)
    return figure


def table(root: Path) -> str:
    """Rows of Table I in LaTeX, the best form of each column in bold."""
    rates = {form: [load(root, model, f"mr-{form}", signal, integer_slope=True).mean() for model in EFFECTS
                    for signal in SIGNALS] for form in FORMS}
    rows = {form: [int(100 * v + 0.5) for v in (*values, np.mean(values[::2]), np.mean(values[1::2]))]
            for form, values in rates.items()}
    best = [max(column) for column in zip(*rows.values())]
    lines = ["% " + ", ".join(f"{MODELS[model]} {signal}" for model in EFFECTS for signal in SIGNALS)
             + ", average impulse, average noise"]
    for form, row in rows.items():
        cells = [rf"\textbf{{{value}}}" if value == top else str(value) for value, top in zip(row, best)]
        lines.append(" & ".join([FORMS[form], *cells]) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--slopes", type=Path, default=FIGURES / "slope_shares.csv",
                        help="Table written by scripts.figures.slope_shares, for Fig. 1")
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--parts", nargs="+", choices=("1", "2", "3", "table"), default=("1", "2", "3", "table"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plt.rcParams.update(STYLE | (LATEX if shutil.which("latex") else {}))
    if "1" in args.parts:
        if not args.slopes.exists():
            parser.error(f"no {args.slopes}: run scripts.figures.slope_shares first")
        with args.slopes.open(newline="") as stream:
            save_figure(args.output / "letter_fig1.pdf", draw_landscape(list(csv.DictReader(stream)), args.workers))
    if "2" in args.parts:
        save_figure(args.output / "letter_fig2.pdf", draw_strings(args.runs))
    if "3" in args.parts:
        save_figure(args.output / "letter_fig3.pdf", draw_dials(args.runs))
    if "table" in args.parts:
        args.output.mkdir(parents=True, exist_ok=True)
        rows = table(args.runs)
        (args.output / "letter_table1.tex").write_text(rows)
        print(rows, end="")


if __name__ == "__main__":
    main()
