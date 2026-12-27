"""Writing of the figures and of the tables beside them; importing it selects the file-only matplotlib backend."""

import csv
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

from data import ROOT

matplotlib.use("Agg")

FIGURES = ROOT / "output/figures"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(path: Path, figure: Figure) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
