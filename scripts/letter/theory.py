"""Every number of the letter that needs no fits: closed forms, remainders, slopes and the cepstral peak."""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from math import gcd, log, pi

import numpy as np
import torch
import yaml

from data import load_strings
from fitting.losses import EPS, StandardLoss, tilt_weight
from model import DTYPE
from model.strings import BatchedString
from scripts.figures.signals import N, dilogarithm, magnitude, pluck_plateau, synth
from scripts.runs import CONFIG, STRINGS

LOW, HIGH = 67, 269                     # loop delays of the extended range
FIGURE_STRING = {"p": 50, "K": 0.77, "a": 0.2}      # of Fig. 1, with L_0 = 140


def midpoints(count: int) -> np.ndarray:
    return (np.arange(count) + 0.5) * pi / count


def loop_filter(w: np.ndarray, a: float) -> np.ndarray:
    z = np.exp(-1j * w)
    return (1 + z) / 2 * (a + z) / (1 + a * z)


def plateau(K: float) -> float:
    """P(K), the plateau of S, from its closed form."""
    u = (1 - (1 - K * K) ** 0.5) / 2
    return 2 * dilogarithm(u) - log(1 - u) ** 2


def ripple() -> list[str]:
    """Largest ripple of S between integers, relative to P(K) and to the bound of Proposition 1."""
    w = midpoints(4096)
    delta = np.arange(2, 12.001, 0.05)
    largest, bounded = 0.0, 0.0
    for K in (0.7, 0.8, 0.9, 0.97, 0.999):
        S = sum(K ** (2 * m) / m ** 2 * ((np.cos(w / 2) ** (2 * m)) @ (1 - np.cos(np.outer(w, m * delta)))) / len(w)
                for m in range(1, 200))
        P = sum(K ** (2 * m) / m ** 2 * np.mean(np.cos(w / 2) ** (2 * m)) for m in range(1, 200))
        rho = abs(S - P)
        largest = max(largest, rho.max() / P)
        bounded = max(bounded, (rho / (K ** 2 / (6 * delta * (delta ** 2 - 1)))).max())
    return [f"ripple: at most {largest:.1%} of P(K) and {bounded:.2f} of its bound"]


def remainder(a: float, K: float) -> str:
    """Remainder R over all pairs of integer delays, relative to P(K)."""
    w = midpoints(2 ** 15)
    loop = K * loop_filter(w, a)
    levels = np.array([np.log(abs(1 - loop * np.exp(-1j * w * L))).astype(np.float32) for L in range(LOW, HIGH + 1)])
    products = levels @ levels.T / len(w)
    energy = np.diag(products)
    relative = (energy[:, None] + energy[None] - 2 * products) / plateau(K) - 1
    delays = np.arange(LOW, HIGH + 1)
    distance = abs(delays[:, None] - delays[None])
    near, far = abs(relative[(distance >= 2) & (distance <= 7)]), relative[distance >= 2]
    return (f"remainder, a={a} K={K}: at most {near.max():.2%} for 2 to 7 samples, below 5% for "
            f"{np.mean(abs(far) < 0.05):.1%} of the pairs, deepest dip {-far.min():.0%}")


def pluck_position() -> list[str]:
    """Log distance of two pluck positions of the flat pluck against its closed form."""
    w = midpoints(2 ** 21)
    lines = []
    for p in (20, 25, 33, 49, 51, 75, 100):
        distance = np.mean((np.log(abs(np.sin(w * p / 2))) - np.log(abs(np.sin(w * 25)))) ** 2)
        lines.append(f"pluck position {p} against 50: {distance:.4f}, closed form {pluck_plateau(p, 50):.4f}")
    return lines


def comb_plateau(g: float = 0.8) -> list[str]:
    """Log distance of two feedback combs against its closed form."""
    w = midpoints(2 ** 18)
    lines = []
    for D, true in ((1000, 1001), (500, 1000), (900, 600)):
        levels = [np.log(abs(1 - g * np.exp(-1j * w * delay))) for delay in (D, true)]
        distance = np.mean((levels[0] - levels[1]) ** 2)
        q, r = D // gcd(D, true), true // gcd(D, true)
        closed = dilogarithm(g * g) - dilogarithm(g ** (q + r)) / (q * r)
        lines.append(f"comb {D} against {true}: {distance:.4f}, closed form {closed:.4f}")
    return lines


def linear_sum() -> list[str]:
    """Sum of Eq. (7) against the squared tilted linear distance, for the flat pluck of Fig. 1."""
    w, terms = midpoints(2 ** 16), 120
    p, K, a = (FIGURE_STRING[name] for name in ("p", "K", "a"))
    loop = K * loop_filter(w, a)
    beta, weight = abs(loop), tilt_weight(w)
    pluck = beta * abs(1 - np.exp(-1j * w * p)) * weight
    binomial = np.cumprod(np.r_[1, (2 * np.arange(1, terms) - 1) / (2 * np.arange(1, terms))])
    h = [sum(binomial[n] * binomial[n + k] * beta ** (2 * n + k) for n in range(terms - k)) for k in range(30)]
    ratios = []
    for delta in [d for d in range(-12, 13) if d]:
        distance = np.mean((pluck / abs(1 - loop * np.exp(-1j * w * (140 + delta)))
                            - pluck / abs(1 - loop * np.exp(-1j * w * 140))) ** 2)
        total = 4 * sum(np.mean(pluck ** 2 * h[k] ** 2 * (1 - np.cos(k * delta * w))) for k in range(1, 30))
        ratios.append(total / distance)
    return [f"sum of Eq. (7) over the squared distance, up to 12 samples: {min(ratios):.2f} to {max(ratios):.2f}"]


def flatness() -> list[str]:
    """Share of integer delays whose absolute log distance is within 10% of its median, per flat pluck."""
    synthesize = BatchedString("comb", N, HIGH)
    shares = []
    for case in load_strings("extended", "comb"):
        truth = torch.tensor(case, dtype=DTYPE)[:, None]
        L = torch.arange(LOW, HIGH + 1, dtype=DTYPE)
        signals = synthesize(L, *(v.expand(len(L)) for v in truth[1:]))
        level = lambda x: (torch.fft.rfft(x).abs() + EPS).log()
        distance = (level(signals) - level(synthesize(*truth))).abs().mean(1)[(L - truth[0]).abs() >= 2].numpy()
        shares.append(np.mean(abs(distance / np.median(distance) - 1) < 0.1))
    return [f"finite log distance within 10% of its median: at least {min(shares):.0%} of the delays of each pluck"]


def cepstral_peak() -> list[str]:
    """Loop delay from the highest cepstral peak in the range, less the low-frequency delay of the loop filter."""
    lines = []
    for kind in STRINGS:
        found = []
        for L, p, K, a in load_strings("extended", kind):
            x = synth(kind, L, p, K, a) * np.hanning(2 * N)[N:]
            cepstrum = np.fft.irfft(np.log(magnitude(np.r_[x, np.zeros(N)]) + EPS))
            peak = LOW + np.argmax(cepstrum[LOW:HIGH + 3])
            found.append(abs(peak - 0.5 - (1 - a) / (1 + a) - L) <= 0.5 + 1e-9)
        lines.append(f"cepstral peak, {kind}: {np.mean(found):.0%} of the loop delays")
    return lines


def term_slopes(repeats: int = 8) -> list[str]:
    """Slopes in L of the two terms of the multi-resolution loss, triangle plucks at random starts."""
    config = yaml.safe_load(CONFIG.read_text())["strings"]
    strings = torch.tensor(load_strings("extended", "triangle"), dtype=DTYPE).T
    strings = strings[:, (strings[0] > LOW) & (strings[0] < HIGH)]
    count, generator = strings.shape[1], torch.Generator().manual_seed(1)
    synthesize = BatchedString("triangle", N, HIGH)
    target = synthesize(*strings)
    losses = [StandardLoss(name, target) for name in ("mr-log", "mr-conv")]
    p_max = config["ranges"]["extended"]["p_max"]
    slopes, toward = [[], []], [[], []]
    for _ in range(repeats):
        L = LOW + (HIGH - LOW) * torch.rand(count, generator=generator, dtype=DTYPE)
        p = 3 + ((L - 3).clamp(max=p_max) - 3) * torch.rand(count, generator=generator, dtype=DTYPE)
        L.requires_grad_()
        gains = [torch.full((count,), config[name], dtype=DTYPE) for name in ("initial_K", "initial_a")]
        signal = synthesize(L, p, *gains)
        for index, loss in enumerate(losses):
            slope, = torch.autograd.grad(loss(signal).sum(), L, retain_graph=True)
            slopes[index].append(slope.abs())
            toward[index].append(slope * (L.detach() - strings[0]) > 0)
    ratio = (torch.cat(slopes[0]) / torch.cat(slopes[1])).median().item()
    log_share, convergence_share = (torch.cat(t).double().mean().item() for t in toward)
    return [f"slope of the log term over that of spectral convergence: median {ratio:.1f}; "
            f"toward the true delay {log_share:.0%} and {convergence_share:.0%}"]


def run(task: tuple[Callable, tuple]) -> list[str]:
    torch.set_num_threads(1)
    function, arguments = task
    lines = function(*arguments)
    return [lines] if isinstance(lines, str) else lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [(f, ()) for f in (ripple, pluck_position, comb_plateau, linear_sum, flatness, cepstral_peak, term_slopes)]
    tasks += [(remainder, (a, K)) for a in (0.2, 0.8) for K in (0.7, 0.9, 0.97, 0.999)]
    with ProcessPoolExecutor(args.workers) as pool:
        for lines in pool.map(run, tasks):
            print("\n".join(lines), flush=True)
    print("Slope directions, Fig. 1(d) and Section II-C: python -m scripts.figures.slope_shares")


if __name__ == "__main__":
    main()
