"""Early specular reflections, diffuse tail and environmental sound."""

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from .engine import SR


def reflect(out, room, rng):
    mono = out.mean(axis=1)
    t = np.arange(round(SR * (0.22 + room * 1.75))) / SR
    for ch in range(2):
        ir = np.zeros(len(t))
        for ms, spread, gain in [
            (5.1, 0.6, 0.48),
            (9.9, -0.44, 0.34),
            (15, 0.32, -0.32),
            (22, -0.58, 0.21),
            (29, 0.47, 0.16),
            (38, -0.27, 0.12),
        ]:
            i = round((ms * (0.75 + room) + spread * (1 - 2 * ch)) * SR / 1000)
            ir[i] = gain * rng.uniform(0.77, 1.21)
        tail = (
            rng.standard_normal(len(t))
            * np.exp(-6.9 * t / t[-1])
            * np.clip((t - 0.012) / 0.032, 0, 1)
        )
        tail = sosfilt(butter(2, 4200, fs=SR, output="sos"), tail)
        ir += tail * 0.63 / np.linalg.norm(tail)
        out[:, ch] += room * fftconvolve(mono, ir)[: len(out)]


def weather(key, seed):
    rng = np.random.default_rng(seed)
    n = SR * 10
    out = np.zeros((n, 2))
    t = np.arange(n) / SR

    def band(x, lo, hi):
        return sosfilt(butter(2, [lo, hi], fs=SR, btype="bandpass", output="sos"), x)

    if key == "weather/rain":
        # Distant wash plus independent foreground impacts on a resonant pane.
        for ch in range(2):
            x = rng.normal(size=n)
            out[:, ch] = (
                0.18 * band(x, 360, 5400)
                + 0.46 * band(x, 140, 930)
                + 0.045 * band(x, 3900, 14600)
            )
        out *= np.interp(t, np.arange(12), rng.uniform(0.65, 1.1, 12))[:, None]
        for _ in range(1850):
            i = rng.integers(n)
            u = t[: min(n - i, 4608)]
            size = rng.uniform(0.4, 1.35)
            freq = rng.uniform(700, 3800) / size
            tap = (
                rng.normal(size=len(u)) * np.exp(-u * 650)
                + 0.36 * np.sin(2 * np.pi * freq * u) * np.exp(-u * 223)
                + 0.18 * np.sin(2 * np.pi * 410 * u) * np.exp(-u * 95)
            )
            pos = rng.uniform(-1, 1)
            out[i : i + len(u)] += (
                tap[:, None]
                * (rng.random() ** 5 + 0.035)
                * size
                * np.sqrt([1 - pos, 1 + pos])
            )
    elif key == "weather/thunder":
        for at, level, d in [
            (0, 1, 0.39),
            (0.075, 0.72, 0.63),
            (0.31, 0.62, 1.05),
            (0.84, 0.4, 0.83),
            (1.9, 0.28, 1.3),
            (3.9, 0.16, 1.2),
            (5.3, 0.12, 1.4),
        ]:
            i = round(at * SR)
            u = t[: n - i]
            source = rng.standard_normal(len(u))
            boom = band(source, 28, 117) * np.exp(-u / d) + 0.25 * band(
                source, 122, 420
            ) * np.exp(-u / (d * 0.45))
            for ch in range(2):
                rumble = band(rng.standard_normal(len(u)), 37, 182)
                out[i:, ch] += (
                    level
                    * (boom + 0.58 * rumble * np.exp(-u / (d * 1.4)))
                    * (1 - np.exp(-u / 0.024))
                )
    out *= np.clip(np.minimum(t * 8, (10 - t) * 2), 0, 1)[:, None]
    return out
