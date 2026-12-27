"""Rates of exact recovery from run_standard_losses.py, with bootstrap intervals over the targets."""

import argparse
from pathlib import Path

from fitting.losses import STANDARD_LOSSES
from scripts.runs import FOUR_EFFECTS, INPUTS, RUNS, STRINGS, exact_by_target, interval, system_name


def columns() -> dict[str, list[str]]:
    table = {kind: [kind] for kind in STRINGS}
    for name in INPUTS:
        table[f"effects {name}"] = [system_name(model, name) for model in FOUR_EFFECTS]
    for name in INPUTS:
        table[f"pitch {name}"] = [system_name("pitch_predictor", name)]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS)
    parser.add_argument("--runs", nargs="+", default=["reduced_clean", "extended_clean"])
    args = parser.parse_args()
    table = columns()
    for run in args.runs:
        print(f"\n## {run}\n\n| loss | " + " | ".join(table) + " |\n|" + "---|" * (len(table) + 1))
        for loss in STANDARD_LOSSES:
            cells = []
            for folders in table.values():
                groups = [exact_by_target(args.output / run / folder, loss) for folder in folders]
                if any(len(g) == 0 for g in groups):    # a mean needs every model
                    cells.append("")
                else:
                    cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*interval(groups)))
            print(f"| {loss} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
