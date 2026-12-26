"""Inputs of the delay effects at 16 kHz: impulse, noise burst, sine sweep, and controls that take the sweep apart."""

import numpy as np

SAMPLE_RATE = 16000
SWEEP_SAMPLES = 8192
SWEEP_BAND = 20.0, 7600.0  # Hz


def _fade(x: np.ndarray, size: int = 64) -> np.ndarray:
    window = np.hanning(2 * size)
    x = x.copy()
    x[:size] *= window[:size]
    x[-size:] *= window[size:]
    return x


def _time() -> tuple[np.ndarray, float]:
    return np.arange(SWEEP_SAMPLES) / SAMPLE_RATE, SWEEP_SAMPLES / SAMPLE_RATE


def sweep() -> np.ndarray:
    """Exponential sweep: its spectrum falls with frequency, and its frequencies arrive in order."""
    (t, duration), (low, high) = _time(), SWEEP_BAND
    rate = np.log(high / low)
    return _fade(np.sin(2 * np.pi * low * duration / rate * (np.exp(t * rate / duration) - 1)))


def flat_sweep() -> np.ndarray:
    """Linear sweep: flat spectrum, frequencies in order."""
    (t, duration), (low, high) = _time(), SWEEP_BAND
    return _fade(np.sin(2 * np.pi * (low * t + (high - low) * t * t / 2 / duration)))


def scramble(x: np.ndarray) -> np.ndarray:
    """Same magnitude spectrum with random phases: no order in time."""
    spectrum = np.fft.rfft(x)
    phase = np.random.default_rng(1).uniform(0, 2 * np.pi, len(spectrum))
    phase[0] = phase[-1] = 0
    return np.fft.irfft(abs(spectrum) * np.exp(1j * phase), len(x))


def make_excitation(name: str) -> np.ndarray:
    """The named input, scaled to unit peak."""
    x = {"impulse": lambda: np.array([1.0]),
         "noise": lambda: np.random.default_rng(0).standard_normal(1600),
         "sweep": sweep,
         "scrambled_sweep": lambda: scramble(sweep()),
         "flat_sweep": flat_sweep}[name]()
    return x / abs(x).max()
