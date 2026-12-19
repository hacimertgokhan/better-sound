"""Layered Foley and synthesis with a reproducible event timeline."""

import re
from .motion import Motion, SOUNDS, transport, travel
from .space import reflect, weather
from pathlib import Path
import numpy as np
from .texture import BANK, synth
from scipy.signal import butter, sosfilt, resample
from pydantic import BaseModel, Field, ConfigDict
from .engine import SR, render
from .train import CAT

ROOT = Path(__file__).parent

SOURCES = {
    **BANK,
    **{k: 10 for k in SOUNDS},
    "rail/joint": 0.4,
    "traffic/spray": 0.65,
    "weather/rain": 10,
    "weather/thunder": 10,
    **{k: float(v[2]) for k, v in CAT.items()},
}


def browse(query: str = "", limit: int = 15, offset: int = 0) -> list[dict]:
    """Search English words in source IDs, paths and synth descriptions. Paginate with offset."""
    terms = re.findall("[a-z0-9]+", query.lower())

    def label(k):
        return (k + " " + (CAT[k][3] if k in CAT else SOUNDS.get(k, ""))).lower()

    keys = [k for k in SOURCES if all(w in label(k) for w in terms)]
    keys.sort(
        key=lambda k: (
            k != query,
            k.split("/")[0] != "-".join(terms),
            not k.endswith("/natural"),
        )
    )
    return [
        dict(source=k, seconds=SOURCES[k])
        for k in keys[max(0, offset) : max(0, offset) + min(100, max(1, limit))]
    ]


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source: str
    at: float = Field(0, ge=0, lt=30)
    db: float = Field(0, ge=-60, le=12)
    pitch: float = Field(0, ge=-24, le=24)
    pan: float = Field(0, ge=-1, le=1)
    motion: Motion | None = None
    reverse: bool = False
    cutoff: float = Field(20000, ge=80, le=20000)
    length: float | None = Field(None, gt=0.005, le=30)
    attack: float = Field(0.001, ge=0, le=10)
    release: float = Field(0.025, ge=0.001, le=10)


def mix(layers, seconds, room, seed):
    if not (1 <= len(layers) <= 96 and 0.05 <= seconds <= 30 and 0 <= room <= 1):
        raise ValueError("Use 1–96 layers, 0.05–30 seconds and room 0–1")
    rng = np.random.default_rng(seed)
    out = np.zeros((round(seconds * SR), 2))
    for i, l in enumerate(layers):
        start = round(l.at * SR)
        if start >= len(out):
            raise ValueError(f"Layer {i} starts beyond the end")
        if l.source in SOUNDS:
            x, rate = transport(l.source, round(SR * SOURCES[l.source]), seed + i), SR
        elif l.source in ("weather/rain", "weather/thunder"):
            x, rate = weather(l.source, seed + i), SR
        elif l.source in BANK:
            x, rate = synth(l.source, seed + i), SR

        elif l.source in CAT:
            x = render(l.source, seed + i, wet=0).astype(float)
            rate = SR
        else:
            raise ValueError("Unknown source: " + l.source)
        if l.reverse:
            x = x[::-1]
        n = round(len(x) * SR / rate * 2 ** (-l.pitch / 12))
        if n != len(x):
            x = resample(x, n, axis=0)
        x = x[: min(round((l.length or seconds) * SR), len(out) - start)]
        x = sosfilt(butter(2, l.cutoff, fs=SR, output="sos"), x, axis=0)
        t = np.arange(len(x)) / SR
        fade = np.minimum(1, np.minimum(t / max(l.attack, 1 / SR), t[::-1] / l.release))
        balance = np.sqrt([1 - l.pan, 1 + l.pan])
        if l.motion is not None:
            # Normalise before positioning, preserving distance between sources.
            y = travel(
                x
                * np.minimum(1, t / max(l.attack, 1 / SR))[:, None]
                / max(abs(x).max(), 1e-8),
                l.motion,
            )
            out[start : start + len(x)] += (
                y
                * np.minimum(1, t[::-1] / l.release)[:, None]
                * balance
                * 10 ** (l.db / 20)
            )
            continue
        out[start : start + len(x)] += (
            x * fade[:, None] * balance * 10 ** (l.db / 20) / max(abs(x).max(), 1e-8)
        )
    if room:
        reflect(out, room, rng)
    out = sosfilt(butter(2, 25, "highpass", fs=SR, output="sos"), out, axis=0)
    out[-960:] *= np.linspace(1, 0, 960)[:, None]
    if abs(out).max() < 1e-7:
        raise ValueError("Empty mix")
    return np.round(26028 * np.tanh(1.2 * out / abs(out).max()) / np.tanh(1.2)).astype(
        "<i2"
    )
