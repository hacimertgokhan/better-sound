"""Seeded subtractive and modal resynthesis from aggregate parameters."""

from pathlib import Path
import json
import numpy as np
from .acoustics import MODEL, excite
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


def synth(key, seed):
    name, style = key.split("/")
    _, ratio, tilt = STYLES[style]
    with np.load(MODEL) as data:
        profile = data[name]
    return excite(
        profile, round(SR * BANK[key]), ratio, tilt, np.random.default_rng(seed), name
    )
