"""Batches of plucked strings, synthesized in the frequency domain.

The transfer function is evaluated on a circle slightly off the unit circle, so that the periodic wrap-around of the
inverse FFT is negligible, and the damping is then undone. Delays are continuous through fifth-order Lagrange taps.
"""

from math import pi

import torch

from model import DTYPE


def lagrange_weights(u: torch.Tensor) -> torch.Tensor:
    """(..., 6) fifth-order Lagrange taps at 0, ..., 5 of the delays u."""
    return torch.stack([torch.stack([(u - j) / (k - j) for j in range(6) if j != k]).prod(0) for k in range(6)], -1)


def triangle_pluck(L: torch.Tensor, p: torch.Tensor, n_samples: int) -> torch.Tensor:
    """(..., n_samples) triangles that rise from 0 to 1 at p and return to 0 at L."""
    n = torch.arange(n_samples, dtype=DTYPE)
    L, p = L[..., None], p[..., None]
    return torch.where(n <= p, n / p, torch.clamp((L - n) / (L - p), min=0))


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
        weights = lagrange_weights(delay - start)
        return weights.new_zeros(delay.numel(), self.taps).scatter(1, start[:, None] + torch.arange(6), weights)

    def _pluck(self, L: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.excitation == "comb":
            impulse = L.new_zeros(L.numel(), self.taps)
            impulse[:, 0] = 1
            return impulse - self._delay(p)
        return triangle_pluck(L, p, self.taps)

    def __call__(self, L: torch.Tensor, p: torch.Tensor, K: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        K, a = K[:, None], a[:, None]
        loop = K * (a / 2 + (a + 1) / 2 * self.z + self.z ** 2 / 2)
        spectrum = (-loop * self._transform(self._pluck(L, p))
                    / (1 + a * self.z - loop * self._transform(self._delay(L))))
        return torch.fft.irfft(spectrum, self.n_fft)[:, :self.n_samples] * self.undamp
