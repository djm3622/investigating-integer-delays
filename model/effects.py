"""Batches of single delay effects, synthesized in the frequency domain.

The transfer function is evaluated on a circle slightly off the unit circle, which damps the periodic wrap-around of
the inverse FFT, and the damping is then undone. Undoing it also amplifies the tail of a fractional delay, so the
damping is weak and the transform long. A feedback loop is summed only over the repeats that start in the first half of
the transform, so that the later ones cannot wrap at any gain. Delays are continuous and ideal.
"""

from math import log, pi

import torch

from model import DTYPE


class _DelayOutput(torch.autograd.Function):
    """Input through 1 + q + ... + q^(M-1), q = g G z^-D, or through 1 + g z^-D; the adjoint is written out for speed."""

    @staticmethod
    def forward(ctx, effect, D, gain, damping):
        g, d = gain[:, None], damping[:, None]
        delay = torch.polar(torch.exp(-effect.decay * D)[:, None], -(effect.omega * D[:, None]))
        if effect.damped:
            delay = delay * ((1 - d) / (1 - d * effect.z))
        if effect.feedback:
            repeats = torch.ceil(effect.n_fft / 2 / D)[:, None]
            response, last = 1 / (1 - g * delay), (g * delay) ** (repeats - 1)
            total = response * (1 - last * g * delay)
            output = effect.input * total
            slope = effect.input * delay * response * (total - repeats * last)
        else:
            slope = effect.input * delay
            output = effect.input + g * slope
        ctx.saved = effect, slope, gain, damping
        return torch.fft.irfft(output, effect.n_fft)[:, :effect.n_samples] * effect.undamp

    @staticmethod
    def backward(ctx, gradient):
        effect, slope, gain, damping = ctx.saved
        adjoint = torch.fft.rfft(gradient * effect.undamp, effect.n_fft)
        adjoint[:, 1:-1] *= 2
        product = adjoint.conj() * slope / effect.n_fft
        to_gain = product.real.sum(1)
        to_delay = -gain * (product.real * effect.decay - product.imag * effect.omega).sum(1)
        to_damping = None
        if effect.damped:
            d = damping[:, None]
            to_damping = gain * (product * (effect.z / (1 - d * effect.z) - 1 / (1 - d))).real.sum(1)
        return None, to_delay, to_gain, to_damping


class DelayEffect:
    """A known input through one delay effect; every fit of the batch has its own D, gain and damping.

    reflection           1 + g z^-D
    echo, schroeder,     1 / (1 - g z^-D)   (they differ in the range of D and g)
    pitch_predictor
    damped               1 / (1 - g (1 - d) z^-D / (1 - d z^-1))
    """

    NAMES = ("reflection", "echo", "schroeder", "damped", "pitch_predictor")

    def __init__(self, name: str, signal: torch.Tensor, n_samples: int, n_fft: int = 131072) -> None:
        if name not in self.NAMES:
            raise ValueError(f"Unknown effect: {name}")
        self.damped, self.feedback = name == "damped", name != "reflection"
        self.n_samples, self.n_fft = n_samples, n_fft
        rho = 10 ** (1 / n_fft)     # damps the wrap-around by 10; a stronger damping makes fractional delays ring
        self.decay = log(rho)
        n = torch.arange(n_fft, dtype=DTYPE)
        self.omega = 2 * pi * n[:n_fft // 2 + 1] / n_fft
        self.z = torch.exp(-1j * self.omega) / rho
        self.undamp = rho ** n[:n_samples]
        padded = torch.nn.functional.pad(signal.to(DTYPE), (0, n_fft - signal.numel()))
        self.input = torch.fft.rfft(padded * rho ** -n)

    def __call__(self, D: torch.Tensor, gain: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
        return _DelayOutput.apply(self, D, gain, damping)
