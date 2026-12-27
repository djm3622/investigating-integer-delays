"""Test strings and inputs of the experiments."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_strings(range_name: str, kind: str) -> list[list[float]]:
    """[L, p, K, a] of the 32 test strings of one excitation, for the reduced or the extended delay range."""
    return json.loads((ROOT / "data/standard_loss_strings.json").read_text())[range_name][kind]
