"""Prints every rate, gap and interval of the letter from the fits of scripts/letter/fits.py, in percent.

The intervals come from random resampling, so a limit can differ from the letter by one point.
"""

import argparse
from math import floor
from pathlib import Path

import numpy as np

from data import load_strings
from scripts.letter.fits import EFFECT_RATES, PERIODS, STRING_RATES
from scripts.letter.results import EFFECTS, FORMS, SIGNALS, delay_limits, load
from scripts.runs import FOUR_EFFECTS, RUNS, interval, load_runs, paired_gap, run_name, system_name

FAMILIES = {"mr": "Multi-resolution", "ddsp": "DDSP", "smooth": "Smooth", "one": "Single spectrum"}
PLUCKS = {"triangle": "Triangle pluck", "comb": "Flat pluck"}


def percent(values: tuple[float, float, float]) -> str:
    mean, low, high = (whole(v) for v in values)
    return f"{mean} [{low}, {high}]"


def whole(share: float) -> int:
    """A share in percent, halves rounded up."""
    return floor(100 * share + 0.5 + 1e-9)


def strings(root: Path) -> None:
    def rate(model, loss, **options):
        return f"{whole(load(root, model, loss, **options).mean())}"

    print("## Strings: both delays with 95% interval / loop alone (Fig. 2)")
    for kind, pluck in PLUCKS.items():
        for family, title in FAMILIES.items():
            cells = [f"{label} {percent(interval([load(root, kind, f'{family}-{form}')]))}"
                     f" / {rate(kind, f'{family}-{form}', key='delay_exact')}" for form, label in FORMS.items()]
            print(f"{pluck}, {title}: " + ", ".join(cells))
    print("\n## Triangle pluck, multi-resolution loss")
    for longer in (1, 3):
        for key, label in (("exact", "both delays"), ("delay_exact", "loop alone")):
            first, second = (load(root, "triangle", f"mr-{form}", key=key, longer=longer) for form in ("lin", "std"))
            gap = percent(paired_gap([first], [second]))
            print(f"linear minus published, {longer} times the steps, {label}: {gap}")
    print(f"spectral convergence alone {rate('triangle', 'mr-conv')}, log term alone {rate('triangle', 'mr-log')}")
    position = load(root, "triangle", "mr-lin", key="true_p") / load(root, "triangle", "mr-lin", key="true_delay")
    off_centre = abs(position[:, 0] - 0.5) > 0.05
    print("without mid-string plucks: " + ", ".join(
        f"{FORMS[form]} {whole(load(root, 'triangle', f'mr-{form}')[off_centre].mean())}" for form in ("std", "lin")))
    print("\n## Controls, multi-resolution loss")
    for kind, forms in (("triangle", ("std", "lin")), ("comb", ("logtilt", "tilt"))):
        rates = ", ".join(f"{FORMS[form]} {rate(kind, f'mr-{form}', snr_db=40)}" for form in forms)
        print(f"noise at -40 dB, {PLUCKS[kind]}: {rates}")
    for kind, pluck in PLUCKS.items():
        integer = rate(kind, "mr-std", integer_slope=True)
        print(f"{pluck}, published: integer-difference slope {integer}, usual gradient over the first two starts"
              f" {whole(load(root, kind, 'mr-std')[:, :2].mean())}")
    found = load(root, "comb", "mr-tilt")
    gain = true_gains(root, "comb")
    print(f"flat, tilted linear: K < 0.96 {whole(found[gain < 0.96].mean())}, K >= 0.96 "
          f"{whole(found[gain >= 0.96].mean())}")


def true_gains(root: Path, kind: str) -> np.ndarray:
    """Loop gains of the scored strings."""
    low, high = delay_limits(kind)
    return np.array([K for L, _, K, _ in load_strings("extended", kind) if low < L < high])


def effects(root: Path) -> None:
    def group(models, signal, loss, **options):
        return [load(root, model, loss, signal, **options) for model in models]

    print("\n## Other delay models, integer-difference slope: impulse, noise")
    groups = {"all five": EFFECTS, "pitch predictor": EFFECTS[4:], "other four": FOUR_EFFECTS}
    for title, models in groups.items():
        for first, second in (("lin", "std"), ("logtilt", "std"), ("tilt", "lin")):
            gaps = [percent(paired_gap(*(group(models, signal, f"mr-{form}", integer_slope=True)
                                         for form in (first, second)))) for signal in SIGNALS]
            print(f"{title}, {FORMS[first]} minus {FORMS[second]}: " + ", ".join(gaps))
    for family, options in (("smooth", {"integer_slope": True}), ("mr", {})):
        title = "smooth loss" if family == "smooth" else "multi-resolution loss, fractional-delay derivative"
        for form in ("std", "lin") if family == "smooth" else FORMS:
            means = [interval(group(EFFECTS, signal, f"{family}-{form}", **options))[0] for signal in SIGNALS]
            print(f"{title}, {FORMS[form]}: " + ", ".join(f"{whole(mean)}" for mean in means))
    found, distance = (np.concatenate([load(root, model, "mr-tilt", signal, key=key, integer_slope=True)
                                       for model in EFFECTS for signal in SIGNALS])
                       for key in ("exact", "start_distance"))
    print(f"tilted linear: start within half the true delay {whole(found[distance < 0.5].mean())}, "
          f"beyond {whole(found[distance >= 0.5].mean())}")


def tuning(root: Path) -> None:
    print("\n## Tuning targets: rates found at multiples of the learning rates")
    for kind, pluck in PLUCKS.items():
        for loss in [f"mr-{form}" for form in FORMS] + ["ddsp-std", "smooth-std", "one-std"]:
            print(f"{pluck}, {loss}: " + ", ".join(
                f"x{rate:.2g} {whole(load(root, kind, loss, tuning=True, rate=rate).mean())}" for rate in STRING_RATES))
    print("Flat pluck, mr-tilt, period of the cutoff: " + ", ".join(
        f"{period} {whole(load(root, 'comb', 'mr-tilt', tuning=True, rate=1, period=period).mean())}"
        for period in PERIODS))
    for integer_slope, rates in ((True, EFFECT_RATES), (False, EFFECT_RATES[:4])):
        print("Delay models, " + ("integer-difference slope" if integer_slope else "fractional-delay derivative")
              + ", delays found of 120")
        for loss in [f"mr-{form}" for form in FORMS] + (["smooth-std", "smooth-lin"] if integer_slope else []):
            print(f"{loss}: " + ", ".join(f"x{rate:.2g} {tuned_hits(root, loss, rate, integer_slope)}"
                                          for rate in rates))


def tuned_hits(root: Path, loss: str, rate: float, integer_slope: bool) -> int:
    """Delays found over every model and input, with the targets on a limit of the range."""
    run = root / run_name("extended", tuning=True, rate=rate, integer_slope=integer_slope)
    batches = [load_runs(run / system_name(model, signal), loss) for model in EFFECTS for signal in SIGNALS]
    if not all(batches):
        raise SystemExit(f"No {loss} runs of every model in {run}: run scripts.letter.fits first")
    return sum(sum(batch["exact"]) for group in batches for batch in group)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--parts", nargs="+", choices=("strings", "effects", "tuning"),
                        default=("strings", "effects", "tuning"))
    args = parser.parse_args()
    for part, function in (("strings", strings), ("effects", effects), ("tuning", tuning)):
        if part in args.parts:
            function(args.runs)


if __name__ == "__main__":
    main()
