"""Multiresolution spectral envelopes and stochastic excitation."""

from pathlib import Path
import re
import numpy as np
from scipy import signal, ndimage, interpolate
from .engine import SR

# Linear spacing for bass resonances, expanding bins above 1.5 kHz.
HZ = np.r_[np.arange(0, 1500, 23.4375), np.geomspace(1500, 21100, 112)]
TIME = np.linspace(0, 1, 96) ** 1.45
FFT = 2048
HOP = 192


def analyse(path):
    return analyse_array(load(path))


def load(path):
    """Decode, downmix, resample to 48 kHz and trim leading and trailing silence."""
    import soundfile as sf

    x, sr = sf.read(path, always_2d=True)
    x = signal.resample_poly(x.mean(1), SR, sr)
    ix = np.flatnonzero(abs(x) > 0.012 * abs(x).max())
    return x[max(0, ix[0] - 96) : ix[-1] + 96]


def analyse_array(x, normalise=True):
    if normalise:
        x = x / max(abs(x).max(), 1e-9)

    def measure(size):
        pad = np.pad(x, size // 2)
        frames = np.lib.stride_tricks.sliding_window_view(pad, size)[::HOP]
        spec = abs(np.fft.rfft(frames * np.hanning(size), n=FFT)) / np.sqrt(size)
        spec = ndimage.gaussian_filter1d(spec, 0.65, axis=1)
        scaled = interpolate.interp1d(np.fft.rfftfreq(FFT, 1 / SR), spec, axis=1)(HZ)
        if len(scaled) == 1:
            scaled = np.repeat(scaled, 2, axis=0)
        return interpolate.interp1d(np.linspace(0, 1, len(scaled)), scaled, axis=0)(
            TIME
        )

    bands = measure(FFT)
    bands[:, 64:] = measure(384)[:, 64:]
    return bands / max(bands.max(), 1e-9) if normalise else bands



def excite(profile, n, ratio, tilt, rng, material, warp=None, jitter=None):
    count = 1 + (n + HOP - 1) // HOP
    # Warp progressively so event order and the attack are preserved.
    axis = np.linspace(0, 1, count)
    axis = axis ** (rng.uniform(0.94, 1.06) if warp is None else warp)
    freq = np.fft.rfftfreq(FFT, 1 / SR)
    shifted = freq / (ratio * (rng.uniform(0.968, 1.032) if jitter is None else jitter))
    energy = 10.0 ** (-profile.astype(float) / 50)
    env = interpolate.interp1d(TIME, energy, axis=0)(axis)
    mag = interpolate.interp1d(HZ, env, axis=1, bounds_error=False, fill_value=0)(
        shifted
    )
    mag *= np.exp(tilt * (np.log2(1 + freq / 400) / 6 - 0.5))
    mag[:, 0] = 0
    # A single centred emitter, including correlated fine detail between ears.
    size = (count - 1) * HOP + FFT
    drive = rng.standard_normal(size)
    if material.startswith(("footstep", "cloth", "creak", "book", "impact", "door")):
        grain = rng.exponential(1, size)
        drive *= 0.22 + grain**1.8
        micro = ndimage.gaussian_filter1d(rng.standard_normal(count), 0.9)
        mag *= np.exp(0.55 * micro[:, None])
    w = np.hanning(FFT)
    frames = np.lib.stride_tricks.sliding_window_view(drive, FFT)[::HOP]
    spectrum = np.fft.rfft(frames * w)
    # Sharpen narrow modes in metal and glass while retaining the noisy attack.
    if any(tag in material for tag in ("metal", "bell", "glass", "creak", "coin")):
        base = ndimage.gaussian_filter1d(mag, 5, axis=1)
        mag *= np.clip(mag / (base + 1.0e-6), 0.65, 3.0) ** 0.8
    frames = np.fft.irfft(spectrum * mag) * w
    y = np.zeros(size)
    for i, frame in enumerate(frames):
        y[i * HOP : i * HOP + FFT] += frame
    y = y[FFT // 2 : FFT // 2 + n]
    y *= np.minimum(1, np.arange(n)[::-1] / min(600, n * 0.2))
    return np.column_stack((y, y))

