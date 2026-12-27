"""Double-precision signals, losses and closed form shared by the notch, slope and effect figures."""

from collections.abc import Callable
from math import comb, gcd

import numpy as np
import torch
from scipy.signal import lfilter

from data import load_strings
from fitting.losses import EPS, TILT_CUTOFF
from model import DTYPE
from model.strings import triangle_pluck

N = 8192
STEP = 1e-3  # of the finite-difference slopes, in samples


def reduced_strings() -> list[dict]:
    """The 32 test strings per excitation, on the reduced range of delays."""
    return [{"kind": kind, "instance": instance, "K": K, "a": a, "L": L, "p": p}
            for kind in ("comb", "triangle") for instance, (L, p, K, a) in enumerate(load_strings("reduced", kind))]


def lagrange(u: float) -> np.ndarray:
    """model.strings.lagrange_weights for one delay; the torch version is several times slower on scalars."""
    nodes = np.arange(6)
    return np.array([np.prod((u - nodes[nodes != k]) / (k - nodes[nodes != k])) for k in nodes])


def excitation(kind: str, L: float, p: float, n: int) -> np.ndarray:
    if kind == "triangle":
        return triangle_pluck(torch.tensor(L, dtype=DTYPE), torch.tensor(p, dtype=DTYPE), n).numpy()
    e = np.zeros(n)
    e[0] = 1.0
    start = int(np.floor(p)) - 2
    e[start:start + 6] -= lagrange(p - start)
    return e


def synth(kind: str, L: float, p: float, K: float, a: float, n: int = N) -> np.ndarray:
    """Causal response, truncated to n samples; fractional delays through fifth-order Lagrange."""
    numerator = np.array([a / 2, (a + 1) / 2, 0.5])
    start = int(np.floor(L)) - 2
    fir = np.convolve(numerator, lagrange(L - start))
    denominator = np.zeros(start + len(fir))
    denominator[0] = 1
    denominator[1] += a
    denominator[start:] -= K * fir
    return lfilter(numerator, denominator, -K * excitation(kind, L, p, n))


def frequencies(n: int) -> np.ndarray:
    """The n-point rFFT bins in rad/sample."""
    return 2 * np.pi * np.arange(n // 2 + 1) / n


def infinite_magnitude(kind: str, L: float, p: float, K: float, a: float, n: int = N) -> np.ndarray:
    """|X| of the infinite response on the n-point rFFT bins: no truncation, no leakage."""
    w = frequencies(n)
    z = np.exp(-1j * w)
    numerator = a / 2 + (a + 1) / 2 * z + 0.5 * z ** 2
    denominator = 1 + a * z - K * numerator * np.exp(-1j * w * L)
    E = 1 - np.exp(-1j * w * p) if kind == "comb" else np.fft.rfft(excitation(kind, L, p, n))
    return np.abs(-K * E * numerator / denominator)


def loop_response(D: float, g: float, damping: float, n: int = N) -> np.ndarray:
    """1 / (1 - g (1 - d) z^-D / (1 - d z^-1)) on the n-point rFFT bins; an echo or a Schroeder comb without damping."""
    w = frequencies(n)
    lowpass = (1 - damping) / (1 - damping * np.exp(-1j * w)) if damping else 1.0
    return 1 / (1 - g * lowpass * np.exp(-1j * w * D))


def magnitude(x: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.rfft(x))


def make_loss(name: str, Y: np.ndarray) -> Callable[[np.ndarray], float]:
    """Loss of a magnitude spectrum against the target magnitude Y."""
    if name == "log_squared":
        return lambda M: np.mean((np.log(M + EPS) - np.log(Y + EPS)) ** 2)
    if name == "log":
        return lambda M: np.mean(np.abs(10 * np.log10(M + EPS) - 10 * np.log10(Y + EPS)))
    tilt = 1 / (frequencies(2 * len(Y) - 2) ** 2 + TILT_CUTOFF ** 2)
    weight = {"lin": 1.0, "tilt": tilt, "whitened": 1 / tilt}[name]
    weighted = Y * weight
    return lambda M: np.mean(np.abs(M * weight - weighted)) / weighted.mean()


def slopes_toward_truth(names: tuple[str, ...], spectrum: Callable[[float], np.ndarray], true: float, low: float,
                        high: float, draws: int, rng: np.random.Generator) -> dict[tuple[str, str], float]:
    """Share of drawn delays whose loss slope points to the true delay, per (regime, loss).

    Coarse delays are drawn from [low, high], fine ones from its part within 10% of the truth; both stay at least
    half a sample from the truth. `spectrum` is the magnitude spectrum as a function of the delay.
    """
    target = spectrum(true)
    losses = [make_loss(name, target) for name in names]

    def toward(value):
        up, down = spectrum(value + STEP), spectrum(value - STEP)
        return [(loss(up) - loss(down)) * (value - true) > 0 for loss in losses]

    shares = {}
    for regime, start, stop in (("coarse", low, high), ("fine", max(low, 0.9 * true), min(high, 1.1 * true))):
        values = rng.uniform(start, stop, 4 * draws)
        values = values[np.abs(values - true) >= 0.5][:draws]
        for name, share in zip(names, np.mean([toward(value) for value in values], axis=0)):
            shares[regime, name] = float(share)
    return shares


def plateau(K: float, terms: int = 400) -> float:
    """P(K), the squared log loss two or more samples from the true delay."""
    return sum((K * K / 4) ** m * comb(2 * m, m) / m ** 2 for m in range(1, terms))


def dilogarithm(x: float, terms: int = 400) -> float:
    return sum(x ** m / m ** 2 for m in range(1, terms))


def pluck_plateau(p: int, p0: int) -> float:
    """Squared log loss of the comb pluck 1 - z^-p against 1 - z^-p0: pi^2/6 (1 - gcd(p, p0)^2 / (p p0))."""
    return np.pi ** 2 / 6 * (1 - gcd(p, p0) ** 2 / (p * p0))
