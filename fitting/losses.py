"""Standard spectral losses as published, and their linear and tilted variants, for batches of signals.

A loss is named family-form. Families:

one     one spectrum of the whole signal
mr      multi-resolution STFT loss, auraloss defaults (spectral convergence + log magnitude, L1)
ddsp    multi-scale loss of DDSP (linear + log magnitude, L1, six sizes)
smooth  multi-scale loss of Schwar and Mueller (2023): squared error of log(1 + magnitude), flat-top windows

Forms:

std     as published (for one: L1 between 10 log10 magnitudes)
lin     every log term replaced by the magnitude itself, without the spectral convergence
tilt    lin with both magnitudes weighted by 1 / (omega^2 + omega_c^2)
logtilt the distance of the log magnitudes alone, with the weight of tilt: the weight without removing the log

mr-conv and mr-log are the two terms of mr-std on their own, the spectral convergence and the log magnitude.
"""

from math import pi

import torch
from torch.nn import functional as F

EPS = 1e-7                  # offset inside the log
TILT_PERIOD = 400           # samples; the cutoff omega_c is 2 pi / 400 rad/sample
# (FFT size, hop, window length)
RESOLUTIONS = {
    "mr": [(1024, 120, 600), (2048, 240, 1200), (512, 50, 240)],
    "ddsp": [(n, n // 4, n) for n in (2048, 1024, 512, 256, 128, 64)],
    "smooth": [(n, n // 2, n) for n in (67, 127, 257, 509, 1021, 2053)],
}
FAMILIES = ("one", *RESOLUTIONS)
FORMS = ("std", "lin", "tilt", "logtilt")
STANDARD_LOSSES = tuple(f"{family}-{form}" for family in FAMILIES for form in FORMS)
TERM_LOSSES = ("mr-conv", "mr-log")
FLOOR = {"one": 1e-20, "mr": 1e-8, "ddsp": 1e-20, "smooth": 1e-20}  # of the squared magnitude


def tilt_weight(omega, period: float = TILT_PERIOD):
    """Weight of the tilt at each frequency of an array or a tensor, in rad/sample."""
    return 1 / (omega ** 2 + (2 * pi / period) ** 2)


def flat_top(size: int) -> torch.Tensor:
    coefficients = (.21557895, -.41663158, .277263158, -.083578947, .006947368)
    phase = 2 * pi * torch.arange(size, dtype=torch.float64) / size
    return sum(c * torch.cos(k * phase) for k, c in enumerate(coefficients))


class _FrameMagnitudes(torch.autograd.Function):
    """STFT magnitudes (batch, frames, bins) of a padded signal; the adjoint is written out for speed."""

    @staticmethod
    def forward(ctx, x, window, n_fft, hop, floor):
        spectrum = torch.fft.rfft(x.unfold(1, window.numel(), hop) * window, n=n_fft)
        power = spectrum.real.square() + spectrum.imag.square()
        magnitude = power.clamp_min(floor).sqrt()
        ctx.save_for_backward(magnitude, spectrum, window)
        ctx.settings = n_fft, hop, floor, x.shape
        return magnitude

    @staticmethod
    def backward(ctx, gradient):
        n_fft, hop, floor, shape = ctx.settings
        magnitude, spectrum, window = ctx.saved_tensors
        power = spectrum.real.square() + spectrum.imag.square()
        scale = torch.where(power >= floor, gradient / magnitude, gradient.new_zeros(()))
        scale[..., 1:(n_fft + 1) // 2] *= 0.5
        frames = torch.fft.irfft(spectrum * scale, n=n_fft)[..., :window.numel()] * (window * n_fft)
        covered = (frames.shape[1] - 1) * hop + window.numel()
        output = gradient.new_zeros(shape)
        output[:, :covered] = F.fold(frames.transpose(1, 2), (1, covered), (1, window.numel()),
                                     stride=(1, hop))[:, 0, 0]
        return output, None, None, None, None


class StandardLoss:
    """loss(x) gives one value per row of x; every row of `targets` is repeated `repeats` times.

    The loss is computed in the precision of the targets.
    """

    def __init__(self, name: str, targets: torch.Tensor, repeats: int = 1, centred: bool = False,
                 sizes: list[int] | None = None, offset: float = EPS, period: float = TILT_PERIOD) -> None:
        """`centred` frames and a subset of FFT `sizes` serve the check of the DDSP windows only.

        `offset` is added to the magnitudes inside the log of one-std; the other losses keep their published offsets.
        `period` sets the cutoff of the tilt, 2 pi / period.
        """
        if name not in STANDARD_LOSSES + TERM_LOSSES:
            raise ValueError(f"Unknown loss: {name}")
        if offset != EPS and name != "one-std":
            raise ValueError(f"The offset applies to one-std only, not to {name}")
        self.family, self.form = name.split("-")
        self.offset = offset
        self.centred = centred
        self.resolutions = [r for r in RESOLUTIONS.get(self.family, [(targets.shape[1], 0, 0)])
                            if sizes is None or r[0] in sizes]
        if not self.resolutions:
            raise ValueError(f"{name} has none of the FFT sizes {sizes}")
        self.windows = [self._window(size).to(targets.dtype) for _, _, size in self.resolutions]
        self.weights = [self._weight(n_fft, period).to(targets.dtype) if self.form.endswith("tilt") else 1.0
                        for n_fft, _, _ in self.resolutions]
        with torch.no_grad():
            self.targets = [m.repeat_interleave(repeats, 0) for m in self._magnitudes(targets)]

    def _window(self, size: int) -> torch.Tensor:
        return flat_top(size) if self.family == "smooth" else torch.hann_window(size, dtype=torch.float64)

    @staticmethod
    def _weight(n_fft: int, period: float) -> torch.Tensor:
        return tilt_weight(2 * pi * torch.arange(n_fft // 2 + 1, dtype=torch.float64) / n_fft, period)

    def _magnitudes(self, x: torch.Tensor) -> list[torch.Tensor]:
        floor = FLOOR[self.family]
        if self.family == "one":
            spectrum = torch.fft.rfft(x)
            return [(spectrum.real.square() + spectrum.imag.square()).clamp_min(floor).sqrt()]
        return [_FrameMagnitudes.apply(self._pad(x, *resolution), window, resolution[0], resolution[1], floor)
                for resolution, window in zip(self.resolutions, self.windows)]

    def _pad(self, x: torch.Tensor, n_fft: int, hop: int, window: int) -> torch.Tensor:
        if self.family == "mr" or self.centred:  # centred frames with reflect padding
            offset = (n_fft - window) // 2
            padded = F.pad(x[None], (n_fft // 2, n_fft // 2), mode="reflect")[0]
            return padded[:, offset:padded.shape[1] - (n_fft - window - offset)]
        frames = -(-x.shape[1] // hop)           # frames start at multiples of the hop, zeros after the end
        return F.pad(x, (0, (frames - 1) * hop + n_fft - x.shape[1]))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        magnitudes = self._magnitudes(x.to(self.targets[0].dtype))
        term = self._published if self.form in ("std", "conv", "log") else self._linear
        total = sum(term(*arrays) for arrays in zip(magnitudes, self.targets, self.weights))
        return total / len(self.resolutions) if self.family == "mr" else total

    def _linear(self, magnitude: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | float) -> torch.Tensor:
        axes = tuple(range(1, magnitude.dim()))
        if self.form == "logtilt":
            if self.family == "smooth":
                magnitude, target = magnitude.log1p(), target.log1p()
            else:
                magnitude, target = (magnitude + EPS).log(), (target + EPS).log()
        difference = (magnitude - target) * weight
        if self.family == "one" and self.form != "logtilt":     # the sum of log magnitudes may be zero or negative
            return difference.abs().sum(axes) / (target * weight).sum(axes)
        return (difference.square() if self.family == "smooth" else difference.abs()).mean(axes)

    def _published(self, magnitude: torch.Tensor, target: torch.Tensor, _) -> torch.Tensor:
        axes = tuple(range(1, magnitude.dim()))
        if self.family == "one":
            return 10 * (torch.log10(magnitude + self.offset) - torch.log10(target + self.offset)).abs().mean(axes)
        if self.family == "mr":
            convergence = ((magnitude - target).square().sum(axes).clamp_min(1e-24).sqrt()
                           / target.square().sum(axes).sqrt())
            if self.form == "conv":
                return convergence
            log_distance = (magnitude.log() - target.log()).abs().mean(axes)
            return log_distance if self.form == "log" else convergence + log_distance
        if self.family == "ddsp":
            return ((magnitude - target).abs().mean(axes)
                    + ((magnitude + EPS).log() - (target + EPS).log()).abs().mean(axes))
        return (torch.log1p(magnitude) - torch.log1p(target)).square().mean(axes)
