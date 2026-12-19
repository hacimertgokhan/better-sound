"""Original synthesized layers, equal-power panning and stereo diffusion."""

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from .train import CAT

SR = 48000
sin = np.sin
TAU = 2 * np.pi


def render(name, seed=42, semitones=0.0, speed=1.0, wet=0.16):
    if not (-12 <= semitones <= 12 and 0.5 <= speed <= 2 and 0 <= wet <= 1):
        raise ValueError("Use ±12 semitones, speed 0.5–2, wet 0–1")
    rng = np.random.default_rng(seed)
    duration = float(CAT[name][2])
    n = round(SR * duration / speed)
    t = np.arange(n) * speed / SR
    mix = np.zeros((n, 2))
    pitch = 2 ** (semitones / 12) / speed

    def osc(hz, u=t):
        return sin(TAU * hz * u * pitch)

    def sweep(base, delta, decay, u=t):
        return osc(1, base * u + delta * decay * (1 - np.exp(-u / decay)))

    def noise(lo, hi, size=n):
        filt = butter(3, [lo, hi], "bandpass", fs=SR, output="sos")
        x = sosfilt(filt, rng.normal(size=size))
        return x / (x.std() + 1e-9)

    def add(x, at=0, pan=0):
        start = round(at * SR / speed)
        length = min(len(x), n - start)
        angle = (pan + 1) * np.pi / 4
        mix[start : start + length] += np.asarray(x[:length])[:, None] * np.stack(
            np.broadcast_arrays(np.cos(angle), sin(angle)), axis=-1
        )

    def env(attack, decay, u=t):
        return -np.expm1(-u / attack) * np.exp(-u / decay)

    def bell(f, at, gain, decay, pan=0):
        x = (
            osc(f)
            + 0.32 * osc(f * 2.005) * np.exp(-t * 6)
            + 0.14 * osc(f * 3.98) * np.exp(-t * 12)
        )
        add(x * env(0.004, decay) * gain, at, pan)

    def drum(at, gain, snare=False):
        u = t[: round(0.55 * SR / speed)]
        if snare:
            x = 0.6 * sweep(181, 95, 0.016, u) * env(0.001, 0.065, u)
            for d in [0, 0.009, 0.021]:
                add(
                    0.27 * gain * noise(950, 11500, len(u)) * env(0.0006, 0.076, u),
                    at + d,
                )
        else:
            x = np.tanh(1.65 * sweep(49, 155, 0.025, u) * env(0.0006, 0.135, u))
            x += 0.24 * noise(1700, 7500, len(u)) * env(0.0002, 0.004, u)
        add(x * gain, at)

    if name == "switch":
        add(
            sweep(530, 550, 0.012) * env(0.001, 0.023)
            + 0.27 * noise(1500, 6500) * env(0.0004, 0.008)
        )
        bell(1300, 0.024, 0.17, 0.021)
    elif name in ("loot", "level", "beacon"):
        notes, step, decay = {
            "loot": ([987.77, 1479.98, 1975.53], 0.075, 0.21),
            "level": ([392, 493.88, 587.33, 784, 987.77, 1174.66, 1568], 0.109, 0.39),
            "beacon": ([220, 329.63, 493.88, 554.37, 659.26], 0.184, 0.58),
        }[name]
        for i, f in enumerate(notes):
            bell(f, i * step, 1, decay, (-1) ** i * 0.26)
            bell(f / 2, i * step + 0.016, 0.47, decay * 1.2)
        if name == "level":
            for f in [196, 293.66, 392, 493.88]:
                bell(f, 0.655, 0.54, 0.42)
    elif name == "shield":
        for p in [-0.6, 0.6]:
            add(
                (sweep(185 + p, -134, 0.13) + 0.4 * sweep(370, 420, 0.22))
                * env(0.052, 0.43)
                * (0.74 + 0.26 * osc(9)),
                pan=p,
            )
        add(noise(500, 4500) * env(0.12, 0.27) * 0.24)
    elif name in ("dash", "pass", "rise"):
        a = t / duration
        for side in [-1, 1]:
            if name == "rise":
                shape = a**2.2
                tone = osc(1, 80 * t + 12 * t**3 + side * t)
                pan = side * 0.65
            else:
                shape = np.exp(
                    -(((a - 0.42) / (0.17 if name == "pass" else 0.123)) ** 2)
                )
                tone = sweep(48, 365, 0.31 * duration)
                pan = 0.86 * np.tanh((a - 0.42) * 6) + side * 0.12
            add(
                shape * (noise(105, 1100) + a * noise(1800, 10500) + 0.69 * tone),
                pan=pan,
            )
    elif name == "impact":
        add(sweep(37, 107, 0.066) * env(0.003, 0.72) * 1.8)
        for p in [-0.8, 0.8]:
            add(
                noise(45, 265) * env(0.008, 0.62)
                + noise(600, 6500) * env(0.001, 0.083),
                pan=p,
            )
            for f in [105, 159, 217]:
                bell(f + rng.uniform(-2, 2), 0.02, 0.22, 0.61, p)
    elif name == "rewind":
        phase = 690 * t - 138 * t * t
        add(
            (osc(1, phase) + 0.35 * osc(2.02, phase) + 0.24 * noise(600, 5500))
            * (0.56 + 0.44 * np.tanh(5 * sin(TAU * (14 * t - 2.6 * t * t))))
            * env(0.018, 1.8)
        )
    elif name in ("kick", "snare"):
        drum(0, 1, name == "snare")
    elif name == "keys":
        for j, chord in enumerate(
            [[130.81, 196, 246.94, 293.66, 329.63], [110, 164.81, 196, 246.94, 261.63]]
        ):
            for i, f in enumerate(chord):
                bell(f, j * 1.95 + i * 0.026, 0.8, 0.69, (i - 2) * 0.26)
    elif name == "cloud":
        for p in [-0.85, 0.85]:
            for f in [110, 164.81, 220, 261.63, 329.63, 493.88]:
                add(
                    osc(f + p * rng.uniform(0.15, 0.75), t + 0.00046 * osc(0.23))
                    * sin(np.pi * t / duration) ** 1.6
                    * (110 / f) ** 0.55,
                    pan=p,
                )
            add(0.095 * noise(800, 4200) * sin(np.pi * t / duration) ** 2, pan=p)
    elif name == "orbit":
        for bar, root in enumerate([55, 43.654, 65.406, 49]):
            for i in range(8):
                at = bar * 2 + i * 0.25
                if i % 2 == 0:
                    drum(at, 0.87)
                if i in (2, 6):
                    drum(at, 0.65, True)
                add(
                    noise(6300, 15000)
                    * env(0.0007, 0.035)
                    * (0.09 if i % 2 else 0.036),
                    at,
                    0.32 * (-1) ** i,
                )
                if i % 2:
                    add((osc(root) + 0.34 * osc(root * 2)) * env(0.007, 0.11) * 0.8, at)
                note = [440, 659.26, 783.99, 987.77, 523.25, 659.26, 880, 659.26][i]
                bell(note, at, 0.18 if i % 3 else 0.32, 0.085, 0.46 * (-1) ** i)
        wet = 0

    if wet:
        for ch in range(2):
            u = np.arange(SR) / SR
            ir = noise(300, 8000, SR) * env(0.012, 0.145, u)
            ir /= np.linalg.norm(ir)
            mix[:, ch] += wet * fftconvolve(mix[:, ch], ir)[:n]
    fade = min(round(0.045 * SR), n // 5) if name != "orbit" else 96
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    mix[:24] *= np.linspace(0, 1, 24)[:, None]
    mix = np.tanh(mix * 1.4 / np.max(abs(mix)))
    return np.round(mix * (26028 / np.max(abs(mix)))).astype("<i2")
