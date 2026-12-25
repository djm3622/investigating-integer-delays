"""Batches of single strings and of single delay effects, synthesized in the frequency domain.

Both evaluate the transfer function on a circle slightly off the unit circle, so that the periodic wrap-around of the
inverse FFT is negligible, and then undo the damping. Delays are continuous: fifth-order Lagrange for the strings, as
in `model.kps.fractional_delay`, and an ideal delay for the effects.
"""

from math import log, pi

import torch

DTYPE = torch.float64


class BatchedString:
    """Comb- or triangle-excited Karplus--Strong strings with their own L, p, K and a."""

    def __init__(self, excitation: str, n_samples: int, L_max: int) -> None:
        if excitation not in ("comb", "triangle"):
            raise ValueError(f"Unknown excitation: {excitation}")
        self.excitation, self.n_samples = excitation, n_samples
        self.n_fft, self.taps = 2 * n_samples, L_max + 12
        rho = 1e-10 ** (1 / self.n_fft)
        omega = 2 * pi * torch.arange(self.n_fft // 2 + 1, dtype=DTYPE) / self.n_fft
        k = torch.arange(self.taps, dtype=DTYPE)[:, None]
        self.z = rho * torch.exp(-1j * omega)
        basis = rho ** k * torch.exp(-1j * omega * k)
        self.real, self.imag = basis.real.contiguous(), basis.imag.contiguous()
        self.undamp = rho ** -torch.arange(n_samples, dtype=DTYPE)

    def _transform(self, taps: torch.Tensor) -> torch.Tensor:
        return torch.complex(taps @ self.real, taps @ self.imag)

    def _delay(self, delay: torch.Tensor) -> torch.Tensor:
        """Fifth-order Lagrange taps of each delay."""
        start = (delay.detach().floor() - 2).clamp(min=0).long()
        u = delay - start
        weights = torch.stack([torch.stack([(u - j) / (k - j) for j in range(6) if j != k]).prod(0)
                               for k in range(6)], -1)
        return weights.new_zeros(delay.numel(), self.taps).scatter(1, start[:, None] + torch.arange(6), weights)

    def _pluck(self, L: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.excitation == "comb":
            impulse = L.new_zeros(L.numel(), self.taps)
            impulse[:, 0] = 1
            return impulse - self._delay(p)
        n = torch.arange(self.taps, dtype=DTYPE)
        L, p = L[:, None], p[:, None]
        return torch.where(n <= p, n / p, torch.clamp((L - n) / (L - p), min=0))

    def __call__(self, L: torch.Tensor, p: torch.Tensor, K: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        K, a = K[:, None], a[:, None]
        loop = K * (a / 2 + (a + 1) / 2 * self.z + self.z ** 2 / 2)
        spectrum = (-loop * self._transform(self._pluck(L, p))
                    / (1 + a * self.z - loop * self._transform(self._delay(L))))
        return torch.fft.irfft(spectrum, self.n_fft)[:, :self.n_samples] * self.undamp


class _DelayOutput(torch.autograd.Function):
    """Input through 1 / (1 - g G z^-D), or through 1 + g z^-D; the adjoint is written out for speed."""

    @staticmethod
    def forward(ctx, effect, D, gain, damping):
        g, d = gain[:, None], damping[:, None]
        delay = torch.polar(torch.exp(-effect.decay * D)[:, None], -(effect.omega * D[:, None]))
        if effect.damped:
            delay = delay * ((1 - d) / (1 - d * effect.z))
        if effect.feedback:
            response = 1 / (1 - g * delay)
            output = effect.input * response
            slope = output * response * delay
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

    def __init__(self, name: str, signal: torch.Tensor, n_samples: int, n_fft: int = 65536) -> None:
        if name not in self.NAMES:
            raise ValueError(f"Unknown effect: {name}")
        self.damped, self.feedback = name == "damped", name != "reflection"
        self.n_samples, self.n_fft = n_samples, n_fft
        rho = 10 ** (12.8 / n_fft)
        self.decay = log(rho)
        n = torch.arange(n_fft, dtype=DTYPE)
        self.omega = 2 * pi * n[:n_fft // 2 + 1] / n_fft
        self.z = torch.exp(-1j * self.omega) / rho
        self.undamp = rho ** n[:n_samples]
        padded = torch.nn.functional.pad(signal.to(DTYPE), (0, n_fft - signal.numel()))
        self.input = torch.fft.rfft(padded * rho ** -n)

    def __call__(self, D: torch.Tensor, gain: torch.Tensor, damping: torch.Tensor) -> torch.Tensor:
        return _DelayOutput.apply(self, D, gain, damping)
