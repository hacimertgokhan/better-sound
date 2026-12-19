"""Layered Foley and synthesis with a reproducible event timeline."""

import json, re
from pathlib import Path
import numpy as np
from .texture import BANK, synth
from scipy.signal import butter, sosfilt, resample, fftconvolve
from pydantic import BaseModel, Field, ConfigDict
from .engine import SR, render
from .train import CAT

ROOT = Path(__file__).parent

SOURCES = {
    **BANK,
    **{k: float(v[2]) for k, v in CAT.items()},
}


def browse(query: str = "", limit: int = 15, offset: int = 0) -> list[dict]:
    """Search English words in source IDs, paths and synth descriptions. Paginate with offset."""
    terms = re.findall("[a-z0-9]+", query.lower())

    def label(k):
        return (k + " " + ("" if k in BANK else CAT[k][3])).lower()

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
        if l.source in BANK:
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
        out[start : start + len(x)] += (
            x * fade[:, None] * balance * 10 ** (l.db / 20) / max(abs(x).max(), 1e-8)
        )
    if room:
        t = np.arange(round(SR * (0.3 + room * 2))) / SR
        for ch in range(2):
            ir = rng.normal(size=len(t)) * np.exp(-6 * t / t[-1]) * (t > 0.018)
            ir = sosfilt(butter(2, 5800, fs=SR, output="sos"), ir)
            out[:, ch] += (
                room * fftconvolve(out[:, ch], ir / np.linalg.norm(ir))[: len(out)]
            )
    out = sosfilt(butter(2, 25, "highpass", fs=SR, output="sos"), out, axis=0)
    out[-960:] *= np.linspace(1, 0, 960)[:, None]
    if abs(out).max() < 1e-7:
        raise ValueError("Empty mix")
    return np.round(26028 * np.tanh(1.2 * out / abs(out).max()) / np.tanh(1.2)).astype(
        "<i2"
    )
