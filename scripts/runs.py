"""Files of run_standard_losses.py: where each run is saved, and how the scoring and the figures read and average it."""

import json
from pathlib import Path

import numpy as np

from data import ROOT

CONFIG = ROOT / "configs/standard_losses.yaml"
RUNS = ROOT / "output/standard_losses"
STRINGS = ("comb", "triangle")
FOUR_EFFECTS = ("reflection", "echo", "schroeder", "damped")
INPUTS = ("impulse", "noise", "sweep")      # of the effects


def run_name(range_name: str, snr_db: float | None = None, offset: float | None = None, centred: bool = False,
             sizes: list[int] | None = None, integer_slope: bool = False) -> str:
    """Folder of the runs of one delay range and one set of options."""
    name = f"{range_name}_clean" if snr_db is None else f"{range_name}_snr{snr_db:g}"
    if offset is not None:
        name += f"_offset{offset:g}"
    if centred:
        name += "_centred"
    if sizes:
        name += "_sizes" + "-".join(str(size) for size in sorted(set(sizes)))
    if integer_slope:
        name += "_integer_slope"
    return name


def system_name(model: str, input_name: str | None) -> str:
    """Folder of one model inside a run; the strings have no input."""
    return model if model in STRINGS else f"{model}_{input_name}"


def load_runs(folder: Path, loss: str) -> list[dict]:
    """Every batch of one model, input and loss."""
    return [json.loads(path.read_text()) for path in sorted(folder.glob(f"{loss}_*.json"))]


def exact_by_target(folder: Path, loss: str) -> np.ndarray:
    """(targets, starts) of exact fits over every batch; no rows without runs."""
    exact = [np.array(run["exact"], float).reshape(-1, run["starts"]) for run in load_runs(folder, loss)]
    return np.concatenate(exact) if exact else np.empty((0, 1))


def interval(groups: list[np.ndarray], draws: int = 5000) -> tuple[float, float, float]:
    """Mean over models of the rate, and its 95% interval from resampling targets within each model."""
    generator = np.random.default_rng(0)
    samples = [g.mean(1)[generator.integers(0, len(g), (draws, len(g)))].mean(1) for g in groups]
    return (float(np.mean([g.mean() for g in groups])), *np.quantile(np.mean(samples, 0), [0.025, 0.975]))
