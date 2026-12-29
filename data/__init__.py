"""Test strings and inputs of the experiments."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_strings(range_name: str, kind: str) -> list[list[float]]:
    """[L, p, K, a] of the 32 test strings of one excitation, for the reduced or the extended delay range."""
    return json.loads((ROOT / "data/standard_loss_strings.json").read_text())[range_name][kind]


def tuning_strings(range_name: str, kind: str) -> list[list[float]]:
    """32 other strings, for the multiples of the base learning rates and the cutoff of the tilt.

    The delays are new; the relative pluck position, K and a of the test strings are shuffled independently.
    """
    if range_name != "extended":
        raise ValueError("The tuning strings cover the extended range only")
    generator = torch.Generator().manual_seed({"comb": 2026, "triangle": 2027}[kind])
    strings = torch.tensor(load_strings(range_name, kind), dtype=torch.float64)
    L = torch.randint(67, 270, (len(strings),), generator=generator).to(torch.float64)

    def shuffled(values: torch.Tensor) -> torch.Tensor:
        return values[torch.randperm(len(strings), generator=generator)]

    p = (shuffled(strings[:, 1] / strings[:, 0]) * L).round().clamp(min=7).clamp(max=135)
    return torch.stack((L, p, shuffled(strings[:, 2]), shuffled(strings[:, 3])), 1).tolist()
