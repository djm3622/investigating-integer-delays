"""How often each loss's slope in L points to the true loop delay on the extended range, and what the envelope does.

The loop delay is drawn uniformly, at least two samples from the truth, with the other parameters at the truth. The
triangle is also tested with both spectra divided by the tilt (whitened), with outputs of equal energy, and with the
length of the excitation held at the true loop delay.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from data import load_strings
from fitting.losses import FORMS, StandardLoss, tilt_weight
from model import DTYPE
from model.strings import BatchedString
from scripts.figures.output import FIGURES, save_figure, write_csv
from scripts.runs import CONFIG, STRINGS, interval

FAMILIES = ("one", "mr")
LABELS = {"std": "Published", "logtilt": "Tilted log", "lin": "Linear", "tilt": "Tilted linear",
          "whitened": "Whitened", "equal energy": "Equal energy", "fixed length": "Fixed length"}
COLOURS = {"comb": "#4d4d4d", "triangle": "#7b3fb5"}
DRAWN, KEPT = 400, 200  # delays per string, before and after the exclusions
NEAR = 2                # samples around the truth that are left out
CHUNK = 25              # delays computed at once


class FixedLengthString(BatchedString):
    """Strings whose excitation keeps the length of the true loop delay when L moves."""

    def __init__(self, *args, length: torch.Tensor) -> None:
        super().__init__(*args)
        self.length = length

    def _pluck(self, L: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return super()._pluck(self.length.expand(len(L)), p)


def whitened_distance(signal: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    weight = tilt_weight(2 * torch.pi * torch.arange(signal.shape[1] // 2 + 1, dtype=DTYPE) / signal.shape[1])
    return ((torch.fft.rfft(signal).abs() - torch.fft.rfft(target).abs()) / weight).abs().mean(1)


def shares(job: tuple[str, int, list[float]]) -> list[dict]:
    """Share of the drawn delays from which descent moves L toward the truth, by loss."""
    torch.set_num_threads(1)
    kind, instance, values = job
    config = yaml.safe_load(CONFIG.read_text())["strings"]
    low, high = config["ranges"]["extended"]["L"]
    synthesize = BatchedString(kind, config["n_samples"], high)
    truth = torch.tensor(values, dtype=DTYPE)[:, None]
    L_true, p, K, a = truth
    generator = torch.Generator().manual_seed(1000 * instance + 1)
    L = low + (high - low) * torch.rand(DRAWN, generator=generator, dtype=DTYPE)
    L = L[(L > p + 4) & ((L - L_true).abs() >= NEAR)][:KEPT]
    target = synthesize(*truth)
    systems = {(family, form): (synthesize, StandardLoss(f"{family}-{form}", target))
               for family in FAMILIES for form in FORMS}
    if kind == "triangle":
        equal_energy = StandardLoss("one-lin", target / target.norm())
        systems["one", "whitened"] = synthesize, lambda x: whitened_distance(x, target)
        systems["one", "equal energy"] = synthesize, lambda x: equal_energy(x / x.norm(dim=1, keepdim=True))
        systems["one", "fixed length"] = (FixedLengthString(kind, config["n_samples"], high, length=L_true),
                                          StandardLoss("one-lin", target))
    toward = {name: [] for name in systems}
    for chunk in L.split(CHUNK):
        others = [v.expand(len(chunk)) for v in (p, K, a)]
        # each string's signals and their derivative in L, shared by its losses
        signals = {string: torch.func.jvp(lambda L: string(L, *others), (chunk,), (torch.ones_like(chunk),))
                   for string in {string for string, _ in systems.values()}}
        for name, (string, loss) in systems.items():
            signal, derivative = signals[string]
            signal = signal.detach().requires_grad_()
            gradient, = torch.autograd.grad(loss(signal).sum(), signal)
            toward[name].append((gradient * derivative).sum(1) * (chunk - L_true) > 0)
    return [{"kind": kind, "instance": instance, "L": L_true.item(), "K": K.item(), "family": family, "form": form,
             "toward_truth": torch.cat(values).to(DTYPE).mean().item()} for (family, form), values in toward.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURES / "slope_shares.pdf")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(kind, i, case) for kind in STRINGS for i, case in enumerate(load_strings("extended", kind))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(shares, jobs) for row in result]
    write_csv(args.output.with_suffix(".csv"), rows)
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained")
    for axis, family in zip(axes, FAMILIES):
        forms = [form for form in LABELS if any((r["family"], r["form"]) == (family, form) for r in rows)]
        for shift, kind in zip((-0.2, 0.2), STRINGS):
            for x, form in enumerate(forms):
                values = np.array([r["toward_truth"] for r in rows
                                   if (r["kind"], r["family"], r["form"]) == (kind, family, form)])
                if len(values):
                    mean, low, high = interval([values[:, None]])
                    axis.bar(x + shift, mean, 0.38, color=COLOURS[kind], label=kind if x == 0 else None)
                    axis.errorbar(x + shift, mean, [[mean - low], [high - mean]], color="k", elinewidth=0.8)
                    print(f"{family} {kind} {form}: {mean:.3f} [{low:.3f}, {high:.3f}]")
        axis.axhline(0.5, color="k", ls="--", lw=0.8)
        axis.set_xticks(range(len(forms)), [LABELS[form] for form in forms], rotation=30, ha="right", fontsize=7)
        axis.set_title("Single spectrum" if family == "one" else "Multi-resolution", fontsize=9)
    axes[0].set(ylabel="Slope toward the true L", ylim=(0, 1.02))
    axes[0].legend(fontsize=7)
    save_figure(args.output, figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
