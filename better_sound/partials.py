"""Sinusoidal partials plus a residual noise envelope, pooled per take cluster.

Each family is fitted as up to four variants. A variant pools at least two
takes (or all takes of a small family). It keeps
  noise  [96, 176]  residual magnitude envelope (same grid as acoustics.py)
  freq   [TT, K]    partial frequencies in 5-cent steps above 20 Hz
  amp    [TT, K]    partial amplitudes, -50*log10 encoding, 255 = silent
  meta   [5]        weight, noise gain, pitch spread (semitones), tonal share, 0
Takes are transposed to the variant's median pitch before pooling, so takes
played in different keys do not collapse into a chord. Neither phases nor
individual recordings are stored.
"""

import numpy as np
from scipy import signal, ndimage
from scipy.cluster.hierarchy import linkage, fcluster
from pathlib import Path
import re
from .acoustics import TIME, HZ, HOP, FFT, analyse_array, load

MODEL = Path(__file__).with_name("acoustic.npz")
from .engine import SR

TT = 160
TTIME = np.linspace(0, 1, TT) ** 1.45
K = 24
WIN, ZP, AHOP = 2048, 8192, 96
LOGF = np.arange(0, 1200 * np.log2(18000 / 20) / 25) * 25  # cents above 20 Hz
MAXV = 4
TONAL = 0.5  # takes below this tonal share are modelled as shaped noise only


def cents(f):
    return 1200 * np.log2(np.maximum(f, 1e-3) / 20)


def peaks(x):
    """Prominent spectral peaks per frame: arrays [frames, K] of Hz and amplitude."""
    pad = np.pad(x, (WIN // 2, WIN // 2 + max(0, WIN - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(pad, WIN)[::AHOP]
    w = np.hanning(WIN)
    spec = abs(np.fft.rfft(frames * w, n=ZP)) * 2 / w.sum()
    db = 20 * np.log10(spec + 1e-9)
    top = db.max()
    F = np.zeros((len(db), K))
    A = np.zeros((len(db), K))
    power = spec**2
    tonal = 0.0
    for i, row in enumerate(db):
        idx, prop = signal.find_peaks(
            row, prominence=14, height=top - 62, distance=ZP // WIN * 3
        )
        idx = idx[(idx > 4) & (idx < len(row) - 2)]
        if not len(idx):
            continue
        idx = idx[np.argsort(row[idx])[::-1][:K]]
        a, b, c = row[idx - 1], row[idx], row[idx + 1]
        p = 0.5 * (a - c) / np.where(abs(a - 2 * b + c) < 1e-9, 1e-9, a - 2 * b + c)
        lobe = (np.arange(-10, 11)[None, :] + idx[:, None]).clip(0, len(row) - 1)
        tonal += power[i, np.unique(lobe)].sum()
        F[i, : len(idx)] = (idx + p) * SR / ZP
        A[i, : len(idx)] = 10 ** ((b - 0.25 * (a - c) * p) / 20)
    return F, A, float(tonal / max(power.sum(), 1e-12))


def peak_map(F, A, n):
    """Energy of peaks on the (TTIME x LOGF) grid, nearest analysis frame."""
    pos = np.clip(np.rint(TTIME * (n - 1) / AHOP).astype(int), 0, len(F) - 1)
    m = np.zeros((TT, len(LOGF)))
    for t, i in enumerate(pos):
        ok = A[i] > 0
        b = np.clip(np.rint(cents(F[i][ok]) / 25).astype(int), 0, len(LOGF) - 1)
        np.add.at(m[t], b, A[i][ok] ** 2)
    return ndimage.gaussian_filter1d(m, 0.7, axis=1)


def tracks(m, shift=0.0):
    """Top-K local maxima per frame linked into continuous slots."""
    freq = np.zeros((TT, K))
    amp = np.zeros((TT, K))
    prev = np.zeros(K)
    floor = m.max() * 10 ** (-6.2)
    for t in range(TT):
        row = m[t]
        idx, _ = signal.find_peaks(np.r_[0, row, 0], height=floor)
        idx -= 1
        idx = idx[np.argsort(row[idx])[::-1][:K]]
        if not len(idx):
            prev[:] = 0
            continue
        a = row[np.clip(idx - 1, 0, None)]
        b = row[idx]
        c = row[np.clip(idx + 1, None, len(row) - 1)]
        la, lb, lc = np.log(a + 1e-12), np.log(b), np.log(c + 1e-12)
        den = la - 2 * lb + lc
        p = np.clip(0.5 * (la - lc) / np.where(abs(den) < 1e-9, -1e-9, den), -0.5, 0.5)
        f = (idx + p) * 25 + shift
        e = a + b + c  # undo the 0.7-bin blur when reading energy back
        # Link to the previous frame's slots by nearest pitch within 2 semitones.
        slots = [-1] * len(f)
        free = set(range(K))
        order = np.argsort(e)[::-1]
        for j in order:
            best, dist = -1, 200.0
            for k in free:
                if prev[k] > 0 and abs(prev[k] - f[j]) < dist:
                    best, dist = k, abs(prev[k] - f[j])
            if best >= 0:
                slots[j] = best
                free.discard(best)
        for j in order:
            if slots[j] < 0:
                k = next(k for k in sorted(free) if prev[k] == 0) if any(
                    prev[k] == 0 for k in free
                ) else min(free)
                slots[j] = k
                free.discard(k)
        newprev = np.zeros(K)
        for j, k in enumerate(slots):
            freq[t, k] = f[j]
            amp[t, k] = np.sqrt(e[j])
            newprev[k] = f[j]
        prev = newprev
    return freq, amp


def oscillators(freq, amp, n, axis, ratio):
    """Render slot tracks. freq in cents above 20 Hz, amp linear, on TTIME."""
    if n == 0 or not amp.any():
        return np.zeros(n)
    u = np.linspace(0, 1, n)
    # Map output time to model time through the same warp as the noise part.
    model_t = np.interp(u, np.linspace(0, 1, len(axis)), axis)
    out = np.zeros(n)
    for k in range(freq.shape[1]):
        a = amp[:, k]
        if not a.any():
            continue
        f = freq[:, k].copy()
        on = a > 0
        # Hold frequency through silent frames so onsets do not glide.
        idx = np.where(on, np.arange(TT), 0)
        np.maximum.accumulate(idx, out=idx)
        f = f[idx]
        first = np.argmax(on)
        f[:first] = f[first]
        hz = 20 * 2 ** (np.interp(model_t, TTIME, f) / 1200) * ratio
        av = np.interp(model_t, TTIME, a) * (hz < SR * 0.45)
        phase = np.cumsum(2 * np.pi * hz / SR) + np.random.default_rng(k).uniform(0, 6.3)
        out += av * np.sin(phase)
    return out


def pitch_of(m):
    """Energy-weighted median pitch in cents of a peak map."""
    e = m.sum(0)
    if e.sum() <= 0:
        return 0.0
    c = np.cumsum(e) / e.sum()
    return float(LOGF[np.searchsorted(c, 0.5)])


def shifted(m, cents_shift):
    b = int(round(cents_shift / 25))
    return np.roll(m, b, axis=1) if b == 0 else (
        np.pad(m, ((0, 0), (b, 0)))[:, : m.shape[1]] if b > 0 else np.pad(m, ((0, 0), (0, -b)))[:, -b:]
    )


def take_model(x):
    x = x / max(abs(x).max(), 1e-9)
    F, A, ratio = peaks(x)
    m = peak_map(F, A, len(x))
    total = analyse_array(x, normalise=False)
    share = 0.0
    if m.any():
        share = float(np.clip(ratio, 0, 0.999))
    # Residual shape: the envelope with narrow peaks removed.
    noise = ndimage.percentile_filter(total, 25, size=(1, 9)) if share >= TONAL else total
    return dict(m=m, noise=noise, total=total, share=share, n=len(x))


def cluster(models):
    n = len(models)
    if n < 4:
        return np.zeros(n, int)
    feats = []
    for t in models:
        a = np.log10(t["total"][::8, ::4] + 1e-4).ravel()
        b = np.log10(t["m"][::8].reshape(TT // 8, -1, 8).sum(2) + 1e-8).ravel() * 0.5
        feats.append(np.r_[a, b])
    feats = np.array(feats)
    z = linkage(feats, "average")
    for v in range(min(MAXV, n // 2), 0, -1):
        lab = fcluster(z, v, "maxclust") - 1
        counts = np.bincount(lab)
        if (counts >= 2).all():
            return lab
    return np.zeros(n, int)


def pool(group):
    pitches = np.array([pitch_of(t["m"]) for t in group])
    tonal = pitches > 0
    centre = float(np.median(pitches[tonal])) if tonal.any() else 0.0
    m = np.mean([shifted(t["m"], centre - p) if p > 0 else t["m"] for t, p in zip(group, pitches)], 0)
    noise = np.sqrt(np.mean([t["noise"] ** 2 for t in group], 0))
    share = float(np.mean([t["share"] for t in group]))
    spread = float(np.std((pitches[tonal] - centre) / 100)) if tonal.sum() > 1 else 0.0
    if m.any():
        freq, amp = tracks(m)
    else:
        freq, amp = np.zeros((TT, K)), np.zeros((TT, K))
    # Scale partial amplitudes to the pooled tonal share relative to noise.
    nmax = max(noise.max(), 1e-12)
    return dict(noise=noise / nmax, nscale=nmax, freq=freq, amp=amp, share=share, spread=spread, weight=len(group))


def encode(v):
    noise = np.rint(np.clip(-50 * np.log10(v["noise"] + 1e-6), 0, 255)).astype("uint8")
    amp = v["amp"] / v["nscale"] if v["nscale"] > 0 else v["amp"]
    a = np.where(amp > 0, np.rint(np.clip(-50 * np.log10(amp + 1e-12), 0, 254)), 255).astype("uint8")
    f = np.rint(np.clip(v["freq"] / 5, 0, 65535)).astype("uint16")
    meta = np.array([v["weight"], 1.0, v["spread"], v["share"], 0], "float32")
    return noise, f, a, meta


def fit_family(takes):
    models = [take_model(x) for x in takes]
    lab = cluster(models)
    out = [encode(pool([m for m, l in zip(models, lab) if l == c])) for c in range(lab.max() + 1)]
    return dict(
        noise=np.stack([o[0] for o in out]),
        freq=np.stack([o[1] for o in out]),
        amp=np.stack([o[2] for o in out]),
        meta=np.stack([o[3] for o in out]),
    )


def render(fam, n, rng, ratio=1.0, tilt=0.0, material=""):
    """Render one variant of a fitted family (dict of stacked arrays)."""
    from .acoustics import excite

    w = fam["meta"][:, 0].astype(float)
    v = rng.choice(len(w), p=w / w.sum())
    count = 1 + (n + HOP - 1) // HOP
    warp = rng.uniform(0.94, 1.06)
    jitter = rng.uniform(0.968, 1.032)
    transpose = 2 ** (np.clip(rng.normal(0, fam["meta"][v, 2]), -7, 7) / 12)
    noise = excite(fam["noise"][v], n, ratio, tilt, np.random.default_rng(rng.integers(1 << 30)), material, warp=warp, jitter=jitter)[:, 0]
    noise /= max(np.sqrt((noise**2).mean()), 1e-12)
    share = float(fam["meta"][v, 3])
    if share < TONAL:
        return noise
    amp = np.where(fam["amp"][v] < 255, 10.0 ** (-fam["amp"][v].astype(float) / 50), 0)
    if amp.any():
        freq = fam["freq"][v].astype(float) * 5
        axis = np.linspace(0, 1, count) ** warp
        tone = oscillators(freq, amp, n, axis, ratio * jitter * transpose)
        rms = np.sqrt((tone**2).mean())
        if rms > 0:
            return tone / rms * np.sqrt(share) + noise * np.sqrt(1 - share)
    return noise
    return noise


def fit(root):
    from collections import defaultdict

    groups = defaultdict(list)
    for f in sorted(root.glob("*/*")):
        if f.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}:
            groups[re.sub("[-0-9]+$", "", f.stem)].append(f)
    arrays = {"_version": np.array([2])}
    for key, files in sorted(groups.items()):
        if len(files) < 3 or not key:
            continue
        fam = fit_family([load(f) for f in files])
        for part, value in fam.items():
            arrays[key + "/" + part] = value
    np.savez_compressed(MODEL, **arrays)
    print(len(arrays) // 4, "families", MODEL.stat().st_size, "bytes")


_CACHE = {}


def family(name):
    if name not in _CACHE:
        with np.load(MODEL) as data:
            _CACHE[name] = {p: data[name + "/" + p] for p in ("noise", "freq", "amp", "meta")}
    return _CACHE[name]


class Model:
    name = "0.6"

    def fit(self, family, takes):
        return fit_family(takes)

    def render(self, family, params, n, seed):
        return render(params, n, np.random.default_rng(seed), material=family)


if __name__ == "__main__":
    import sys

    fit(Path(sys.argv[1]))
