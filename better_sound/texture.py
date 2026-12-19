"""Seeded subtractive and modal resynthesis from aggregate parameters."""

from pathlib import Path
import json
import numpy as np
from scipy.signal import butter, sosfilt
from .fit import EDGES
from .engine import SR

PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text())
STYLES = {
    "natural": (1, 1, 0),
    "deep": (1.35, 0.67, -0.7),
    "bright": (0.88, 1.2, 0.7),
    "short": (0.55, 1, 0),
    "distant": (1.2, 0.93, -1.6),
    "slow": (1.8, 0.85, 0),
    "tiny": (0.62, 1.65, 0.6),
    "hollow": (1.22, 0.78, -0.24),
    "soft": (1.08, 1, -0.9),
    "crisp": (0.81, 1.14, 1.2),
    "dark": (1, 0.84, -1.2),
    "airy": (1.4, 1.3, 1.45),
}
BANK = {
    name + "/" + style: round(v[0] * scale, 4)
    for style, (scale, _, _) in STYLES.items()
    for name, v in PROFILES.items()
}
FILTERS = [
    butter(2, [low, high], fs=SR, btype="bandpass", output="sos")
    for low, high in zip(EDGES, EDGES[1:])
]


def synth(key, seed):
    name, style = key.split("/")
    _, ratio, tilt = STYLES[style]
    rng = np.random.default_rng(seed)
    n = round(SR * BANK[key])
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    env = np.array(PROFILES[name][2]).reshape(16, 10) / 255
    tonal = any(
        w in name
        for w in (
            "jingle",
            "coin",
            "metal",
            "glass",
            "bell",
            "laser",
            "engine",
            "sfx",
            "field",
            "power",
            "click",
        )
    )
    for j, filt in enumerate(FILTERS):
        noise = sosfilt(filt, rng.normal(size=(n, 2)), axis=0)
        noise /= np.std(noise) + 1e-10
        freq = np.sqrt(EDGES[j] * EDGES[j + 1]) * rng.uniform(0.89, 1.1) * ratio
        drift = 0.012 if tonal else 0.028
        phase = 2 * np.pi * min(17500, freq) * (t + drift * (1 - np.exp(-t / 0.04)))
        mode = np.sin(phase)[:, None]
        level = np.interp(t, np.linspace(0, t[-1], 16), env[:, j]) * np.exp(
            tilt * (j / 9 - 0.5)
        )
        out += level[:, None] * (
            noise * (0.45 if tonal else 0.89) + mode * (1.25 if tonal else 0.31)
        )
    return out
