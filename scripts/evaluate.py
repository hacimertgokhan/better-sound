"""Held-out evaluation of the acoustic texture model.

Usage: python scripts/evaluate.py /path/to/prepared [--seeds 3] [--only fam1,fam2]

Every fourth take of each family with at least four takes is held out. The
model is refit on the remaining takes, then each held-out take is compared with
fresh renders of the same length. An "oracle" row compares the held-out take
with the held-in takes, which is the spread between real recordings and a
rough floor for what any generator can reach.

Metrics (lower is better):
  band   mean |dB| over 24 log bands, 60 Hz-15 kHz (Welch power, -60 dB floor)
  env    mean |dB| of the RMS envelope at 48 normalised time positions
  mel    mean |dB| of a 64 x 48 log-mel spectrogram on normalised time
  flat   mean |dB| difference in spectral flatness (noise vs. tone balance)
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from better_sound import acoustics  # noqa: E402
from better_sound.engine import SR  # noqa: E402

AUDIO = {".wav", ".flac", ".ogg", ".mp3"}
EDGES = np.geomspace(60, 15000, 25)


def load(path):
    x = acoustics.load(path)
    return x / max(abs(x).max(), 1e-9)


def mel_bank(n_fft=1024, n=64):
    hz = np.fft.rfftfreq(n_fft, 1 / SR)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(mel(40), mel(16000), n + 2) / 2595) - 1)
    bank = np.zeros((n, len(hz)))
    for i in range(n):
        lo, mid, hi = pts[i : i + 3]
        bank[i] = np.clip(np.minimum((hz - lo) / (mid - lo), (hi - hz) / (hi - mid)), 0, None)
    return bank


MEL = mel_bank()


def features(x):
    x = x / max(abs(x).max(), 1e-9)
    f, p = signal.welch(x, SR, nperseg=min(4096, len(x)))
    bands = np.array(
        [p[(f >= a) & (f < b)].mean() if ((f >= a) & (f < b)).any() else 1e-12 for a, b in zip(EDGES, EDGES[1:])]
    )
    bands = 10 * np.log10(bands / bands.max() + 1e-12).clip(-60)
    pad = np.pad(x, (512, 512 + max(0, 1024 - len(x))))
    hop = max(64, len(x) // 96)
    frames = np.lib.stride_tricks.sliding_window_view(pad, 1024)[::hop]
    spec = abs(np.fft.rfft(frames * np.hanning(1024))) ** 2
    pos = np.linspace(0, len(spec) - 1, 48)
    idx = np.arange(len(spec))
    rms = np.interp(pos, idx, spec.sum(1))
    env = 10 * np.log10(rms / rms.max() + 1e-12).clip(-60)
    melspec = spec @ MEL.T
    melspec = np.stack([np.interp(pos, idx, m) for m in melspec.T], 1)
    mel = 10 * np.log10(melspec / melspec.max() + 1e-12).clip(-60)
    band = spec[:, 4:400] + 1e-12
    flat = 10 * np.log10(np.exp(np.log(band).mean(1)) / band.mean(1))
    w = spec.sum(1)
    flat = float((flat * w).sum() / w.sum())
    return dict(band=bands, env=env, mel=mel, flat=flat)


def distance(a, b):
    return dict(
        band=float(abs(a["band"] - b["band"]).mean()),
        env=float(abs(a["env"] - b["env"]).mean()),
        mel=float(abs(a["mel"] - b["mel"]).mean()),
        flat=float(abs(a["flat"] - b["flat"])),
    )


class Baseline:
    """The 0.5 model: one pooled envelope per family, noise excitation only."""

    name = "0.5"

    def fit(self, family, takes):
        data = np.stack([acoustics.analyse_array(x) for x in takes])
        average = 0.45 * data.mean(0) + 0.55 * np.sqrt((data**2).mean(0))
        return np.rint(np.clip(-50 * np.log10(average + 1.0e-6), 0, 255)).astype("uint8")

    def render(self, family, params, n, seed):
        rng = np.random.default_rng(seed)
        return acoustics.excite(params, n, 1, 0, rng, family)[:, 0]


def groups(root):
    out = defaultdict(list)
    for f in sorted(root.glob("*/*")):
        if f.suffix.lower() in AUDIO:
            out[re.sub("[-0-9]+$", "", f.stem)].append(f)
    return {k: v for k, v in out.items() if k and len(v) >= 4}


def evaluate(models, root, seeds=3, only=None):
    rows = defaultdict(lambda: defaultdict(list))
    fams = groups(root)
    for fam, files in sorted(fams.items()):
        if only and fam not in only:
            continue
        takes = [load(f) for f in files]
        test = takes[::4]
        train = [t for i, t in enumerate(takes) if i % 4]
        feats = [features(t) for t in test]
        for real, fr in zip(test, feats):
            for other in train:
                for k, v in distance(fr, features(other)).items():
                    rows["oracle"][k].append((fam, v))
        for model in models:
            params = model.fit(fam, train)
            for real, fr in zip(test, feats):
                for s in range(seeds):
                    y = model.render(fam, params, len(real), 1000 + s)
                    for k, v in distance(fr, features(y)).items():
                        rows[model.name][k].append((fam, v))
    return rows


def report(rows):
    keys = ["band", "env", "mel", "flat"]
    print(f"{'model':10}" + "".join(f"{k:>8}" for k in keys))
    for name, r in rows.items():
        print(f"{name:10}" + "".join(f"{np.mean([v for _, v in r[k]]):8.2f}" for k in keys))


def per_family(rows, metric="mel"):
    table = defaultdict(dict)
    for name, r in rows.items():
        acc = defaultdict(list)
        for fam, v in r[metric]:
            acc[fam].append(v)
        for fam, vs in acc.items():
            table[fam][name] = float(np.mean(vs))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    from better_sound import partials  # noqa: E402

    models = [Baseline(), partials.Model()]
    rows = evaluate(models, a.root, a.seeds, set(filter(None, a.only.split(","))))
    report(rows)
