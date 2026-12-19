"""Fit a regularized conditional mean of coarse acoustic descriptors."""

import sys, re, json
from pathlib import Path
from collections import defaultdict
import numpy as np

EDGES = [35, 90, 180, 330, 600, 1000, 1800, 3300, 6000, 10500, 16000]


def describe(audio, sr):
    x = audio.mean(axis=1)
    active = np.flatnonzero(abs(x) > np.max(abs(x)) * 0.025)
    if not len(active):
        raise ValueError("Silent source")
    x = x[active[0] : active[-1] + 1]
    bins = np.fft.rfftfreq(2048, 1 / sr)
    frames = []
    for frame in np.array_split(x, 16):
        padded = np.pad(frame, (0, -len(frame) % 2048)).reshape(-1, 2048)
        power = np.mean(abs(np.fft.rfft(padded)) ** 2, axis=0)
        bands = np.histogram(bins, EDGES, weights=power)[0]
        frames.append(np.sqrt(bands.clip(0)))
    a = np.array(frames)
    return np.r_[np.log(len(x) / sr), (a / max(a.max(), 1e-9)).flatten()]


def fit(root):
    import soundfile as sf

    groups = defaultdict(list)
    for f in sorted(root.glob("*/*")):
        if f.suffix.lower() not in {".wav", ".flac", ".ogg"}:
            continue
        name = re.sub("[-0-9]+$", "", f.stem)
        groups[name].append(describe(*sf.read(f, always_2d=True)))
    all_rows = np.vstack(list(groups.values()))
    prior = all_rows.mean(axis=0)
    model = {}
    for name, rows in groups.items():
        if len(rows) < 3 or not name:
            continue
        theta = (np.sum(rows, axis=0) + 0.6 * prior) / (len(rows) + 0.6)
        model[name] = [
            round(float(np.exp(theta[0])), 3),
            len(rows),
            np.rint(theta[1:] * 255).astype(int).tolist(),
        ]
    print(len(all_rows), "training clips,", len(model), "families")
    Path(__file__).with_name("profiles.json").write_text(
        json.dumps(model, sort_keys=True)
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
