"""The fits of scripts/letter/fits.py as the letter scores them.

A fit finds a delay if its rounded value is the truth. Targets on a limit of the delay range are left out, since a fit
that drifts to that limit would count as a success.
"""

from pathlib import Path

import numpy as np
import yaml

from scripts.runs import CONFIG, FOUR_EFFECTS, STRINGS, load_runs, run_name, system_name

EFFECTS = (*FOUR_EFFECTS, "pitch_predictor")
SIGNALS = ("impulse", "noise")
FORMS = {"std": "Published", "logtilt": "Tilted log", "lin": "Linear", "tilt": "Tilted linear"}


def delay_limits(model: str) -> tuple[float, float]:
    config = yaml.safe_load(CONFIG.read_text())
    if model in STRINGS:
        return tuple(config["strings"]["ranges"]["extended"]["L"])
    return tuple(config["effects"]["ranges"]["extended"][model]["D"])


def load(root: Path, model: str, loss: str, signal: str | None = None, key: str = "exact", **options) -> np.ndarray:
    """(targets, starts) of one value of the fits; `options` are those of run_name()."""
    folder = root / run_name("extended", **options) / system_name(model, signal)
    runs = load_runs(folder, loss)
    if not runs:
        raise SystemExit(f"No {loss} runs in {folder}: run scripts.letter.fits first")
    low, high = delay_limits(model)
    parts = []
    for run in runs:
        starts = run["starts"]
        true = np.array(run["true_delay"], float).reshape(-1, starts)[:, 0]
        if key == "start_distance":
            values = np.abs(np.array(run["start"][0], float).reshape(-1, starts) / true[:, None] - 1)
        else:
            values = np.array(run[key], float).reshape(-1, starts)
        parts.append(values[(true > low) & (true < high)])
    return np.concatenate(parts)
