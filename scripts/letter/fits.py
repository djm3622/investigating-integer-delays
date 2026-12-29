"""Every fit behind the letter, as calls of run_standard_losses.py: --list prints them, otherwise they run in turn.

Finished batches are skipped, so the script can be stopped and resumed. The groups are

strings   Figs. 2 and 3 and the results on the strings
effects   Table I and the results on the other delay models
tuning    multiples of the base learning rates and cutoff of the tilt, on separate targets
"""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts.runs import FOUR_EFFECTS, RUNS

THIRD = 0.3333333333333333
STRING_RATES = (0.1, THIRD, 1, 3.3333333333333335)
EFFECT_RATES = (0.1, THIRD, 1, 3, 10)
OFFSETS = (0.001, 0.01, 0.1, 1, 10, 100)
PERIODS = (100, 200, 1600)
FORMS = "mr-std mr-logtilt mr-lin mr-tilt"
EFFECTS = f"--models {' '.join(FOUR_EFFECTS)} pitch_predictor --inputs impulse noise"

GROUPS = {
    "strings": [
        "--models comb triangle",
        "--models triangle --losses mr-conv mr-log",
        *(f"--models comb triangle --losses one-std --offset {offset}" for offset in OFFSETS),
        "--models triangle --losses mr-std mr-lin --longer 3",
        "--models triangle --losses mr-std mr-lin --snr-db 40",
        "--models comb --losses mr-tilt mr-logtilt --snr-db 40",
        "--models comb triangle --losses mr-std --integer-slope",
    ],
    "effects": [
        f"{EFFECTS} --losses {FORMS} smooth-std smooth-lin --integer-slope",
        f"{EFFECTS} --losses {FORMS}",
    ],
    "tuning": [
        *(f"--models comb triangle --losses {FORMS} ddsp-std smooth-std one-std --tuning --rate {rate}"
          for rate in STRING_RATES),
        *(f"--models comb --losses mr-tilt --tuning --rate 1 --period {period}" for period in PERIODS),
        *(f"{EFFECTS} --losses {FORMS} smooth-std smooth-lin --integer-slope --tuning --rate {rate}"
          for rate in EFFECT_RATES),
        *(f"{EFFECTS} --losses {FORMS} --tuning --rate {rate}" for rate in EFFECT_RATES[:4]),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--output", type=Path, default=RUNS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="Print the commands without running them")
    args = parser.parse_args()
    for group in args.groups:
        for line in GROUPS[group]:
            command = [sys.executable, "-m", "scripts.run_standard_losses", *line.split(), "--ranges", "extended",
                       "--output", str(args.output), "--workers", str(args.workers)]
            print(" ".join(["python", *command[1:]]), flush=True)
            if not args.list:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
