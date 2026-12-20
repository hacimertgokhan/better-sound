"""Acoustic, electric and orchestral arrangements: lofi, boombap, jazz, ambient, cinematic.

Instruments are physical and FM models (Karplus-Strong strings, modal piano
and vibraphone, FM electric piano, membrane drums, inharmonic cymbals,
band-limited saw ensembles). Arrangements use voice-led chords, motif-based
melodies, swing and humanised timing. Each mix is bus-processed and mastered
to a loudness target. Nothing is sampled from recordings.
"""

import zlib

import numpy as np
from scipy.signal import butter, sosfilt, oaconvolve, lfilter
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from .engine import SR

GENRES = ("lofi", "boombap", "jazz", "ambient", "cinematic")


# ------------------------------------------------------------------ DSP helpers


def _t(sec):
    return np.arange(max(1, int(round(sec * SR)))) / SR


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


def lp(x, f, order=2):
    return sosfilt(butter(order, min(f, SR * 0.45), fs=SR, output="sos"), x, axis=0)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, "highpass", fs=SR, output="sos"), x, axis=0)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, min(hi, SR * 0.45)], "bandpass", fs=SR, output="sos"), x, axis=0)


def biquad(kind, f, gain_db=0.0, q=0.707):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / SR
    cw, sw = np.cos(w), np.sin(w)
    if kind == "peak":
        al = sw / (2 * q)
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
    else:
        al = sw / 2 * np.sqrt(2)
        s = 2 * np.sqrt(A) * al
        if kind == "low":
            b = [A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - s)]
            a = [(A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s)]
            a = [(A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s]
    return np.array(b) / a[0], np.array(a) / a[0]


def eq(x, *bands):
    for kind, f, g, *q in bands:
        b, a = biquad(kind, f, g, q[0] if q else 0.707)
        x = lfilter(b, a, x, axis=0)
    return x


def onepole(x, tau):
    a = 1 - np.exp(-1 / (max(tau, 1e-4) * SR))
    return lfilter([a], [1, a - 1], x, axis=0)


def saw(f, n, phase=0.0):
    """Band-limited sawtooth (PolyBLEP). f may be a scalar or an array of length n."""
    dt = np.broadcast_to(np.asarray(f, float) / SR, (n,))
    ph = (phase + np.cumsum(dt)) % 1.0
    y = 2 * ph - 1
    m = ph < dt
    u = ph[m] / dt[m]
    y[m] -= u + u - u * u - 1
    m = ph > 1 - dt
    u = (ph[m] - 1) / dt[m]
    y[m] -= u * u + u + u + 1
    return y


def stereo(x):
    return x if x.ndim == 2 else np.column_stack([x, x])


def chorus(x, rate=0.45, depth=0.0025, base=0.011, mix=0.45):
    x = stereo(x)
    n = len(x)
    t = np.arange(n) / SR
    idx = np.arange(n)
    out = x * (1 - mix * 0.4)
    for ch, ph in ((0, 0.0), (1, np.pi / 2)):
        d = (base + depth * np.sin(2 * np.pi * rate * t + ph)) * SR
        out[:, ch] += mix * np.interp(idx - d, idx, x[:, ch], left=0)
    return out


def pingpong(x, delay, fb=0.42, mix=0.3, tone=3200):
    x = stereo(x)
    out = x.copy()
    d = int(delay * SR)
    cur = x.mean(1)
    g = mix
    k = 0
    while g > 0.015 and (k + 1) * d < len(x):
        cur = onepole(np.r_[np.zeros(d), cur[:-d]], 1 / (2 * np.pi * tone))
        out[:, k % 2] += g * cur
        g *= fb
        k += 1
    return out


_IR = {}


def reverb_ir(rt, seed=0, predelay=0.018, bright=1.0, size=1.0):
    key = (round(rt, 2), seed, predelay, bright, size)
    if key in _IR:
        return _IR[key]
    rng = np.random.default_rng(seed + 7)
    L = int(SR * min(rt * 1.25, 9))
    t = np.arange(L) / SR
    bands = [(30, 250, 1.25), (250, 900, 1.1), (900, 2800, 1.0), (2800, 6500, 0.75 * bright), (6500, 16000, 0.5 * bright)]
    ir = np.zeros((L, 2))
    for ch in range(2):
        for lo, hi, m in bands:
            ir[:, ch] += bp(rng.standard_normal(L), lo, hi) * np.exp(-6.91 * t / (rt * m))
        for k in range(12):
            i = int(rng.uniform(0.003, 0.05) * size * SR)
            ir[i, ch] += rng.uniform(0.15, 0.5) * (-1) ** k * 6
    ir *= (1 - np.exp(-t / (0.018 * size)))[:, None]
    ir = np.vstack([np.zeros((int(predelay * SR), 2)), ir])
    ir /= np.linalg.norm(ir, axis=0)
    _IR[key] = ir
    return ir


def reverb(x, rt, seed=0, **kw):
    x = stereo(x)
    ir = reverb_ir(rt, seed, **kw)
    return np.column_stack([oaconvolve(x[:, ch], ir[:, ch])[: len(x)] for ch in range(2)])


def wow(x, depth=1.0, seed=0):
    rng = np.random.default_rng(seed + 3)
    x = stereo(x)
    n = len(x)
    t = np.arange(n) / SR
    pts = rng.standard_normal(int(n / SR * 2) + 2)
    slow = uniform_filter1d(np.interp(t * 2, np.arange(len(pts)), pts), int(0.4 * SR))
    dev = depth * (0.0011 * np.sin(2 * np.pi * 0.52 * t) + 0.0006 * slow + 0.00012 * np.sin(2 * np.pi * 6.8 * t))
    idx = np.arange(n) - (dev + 0.003 * depth) * SR
    return np.column_stack([np.interp(idx, np.arange(n), x[:, ch], left=0) for ch in range(2)])


def compress(x, thresh=-18.0, ratio=3.0, attack=0.008, release=0.18, knee=6.0, makeup=0.0, key=None):
    s = stereo(x if key is None else key)
    lvl = np.sqrt(onepole((s**2).mean(1), 0.004) + 1e-12)
    over = 20 * np.log10(lvl + 1e-9) - thresh
    k = 1 - 1 / ratio
    gr = np.where(over <= -knee / 2, 0, np.where(over >= knee / 2, over * k, (over + knee / 2) ** 2 / (2 * knee) * k))
    gr = maximum_filter1d(gr, max(1, int(attack * SR)))
    gr = onepole(gr, release)
    g = 10 ** ((makeup - gr) / 20)
    return x * (g[:, None] if x.ndim == 2 else g)


def limit(x, ceiling=0.89):
    peak = maximum_filter1d(abs(x).max(1), int(0.012 * SR))
    g = np.minimum(1, ceiling / np.maximum(peak, 1e-9))
    g = -maximum_filter1d(-g, int(0.012 * SR))
    g = uniform_filter1d(g, int(0.008 * SR))
    return np.clip(x * g[:, None], -ceiling, ceiling)


def lufs(x):
    x = stereo(x)
    b1, a1 = biquad("high", 1681.97, 4.0)
    y = lfilter(b1, a1, x, axis=0)
    y = hp(y, 38)
    z = (y**2).sum(1)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    c = np.r_[0, np.cumsum(z)]
    starts = np.arange(0, max(1, len(z) - blk), hop)
    ms = (c[np.minimum(starts + blk, len(z))] - c[starts]) / blk
    L = -0.691 + 10 * np.log10(ms + 1e-12)
    ms = ms[L > -70]
    if not len(ms):
        return -70.0
    rel = -0.691 + 10 * np.log10(ms.mean()) - 10
    ms = ms[-0.691 + 10 * np.log10(ms) > rel]
    return float(-0.691 + 10 * np.log10(ms.mean()))


def master(x, target, ceiling=0.89, glue=(-20, 2.0), air=1.5, low=1.0):
    x = eq(x, ("low", 90, low), ("high", 9000, air))
    x = compress(x, glue[0], glue[1], attack=0.02, release=0.25, makeup=0)
    for _ in range(2):
        x = x * 10 ** ((target - lufs(x)) / 20)
        x = limit(x, ceiling)
    return x


class Bus:
    def __init__(self, n):
        self.x = np.zeros((n, 2))

    def add(self, sig, at, gain=1.0, pan=0.0):
        i = int(round(at * SR))
        sig = np.asarray(sig)
        if i < 0:
            sig, i = sig[-i:], 0
        if i >= len(self.x) or gain == 0 or not len(sig):
            return
        sig = sig[: len(self.x) - i]
        if sig.ndim == 1:
            ang = (np.clip(pan, -1, 1) + 1) * np.pi / 4
            self.x[i : i + len(sig)] += sig[:, None] * (gain * np.sqrt(2) * np.array([np.cos(ang), np.sin(ang)]))
        else:
            bal = np.sqrt([1 - pan, 1 + pan]) if pan else 1
            self.x[i : i + len(sig)] += sig * gain * bal


# ------------------------------------------------------------------ instruments


class Kit:
    """Instrument models with a per-render cache keyed by quantised parameters."""

    def __init__(self, seed):
        self.seed = seed
        self.cache = {}

    def rng(self, *key):
        ints = [zlib.crc32(k.encode()) if isinstance(k, str) else int(k) for k in key]
        return np.random.default_rng([self.seed % (1 << 31)] + [k % (1 << 31) for k in ints])

    def memo(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    # ---- drums

    def kick(self, style, var=0):
        def make():
            p = {
                "boombap": (52, 1.0, 0.33, 0.55, 2.2, 9000),
                "lofi": (49, 0.7, 0.30, 0.22, 1.6, 2600),
                "jazz": (60, 0.35, 0.22, 0.12, 1.2, 2500),
                "cinematic": (45, 0.9, 0.55, 0.3, 1.8, 6000),
            }[style]
            tone, punch, decay, click, drive, cut = p
            r = self.rng(1, var, len(style))
            tone *= r.uniform(0.98, 1.02)
            t = _t(0.8)
            f = tone * (1 + punch * 1.7 * np.exp(-t / 0.02))
            body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / decay) * (1 - np.exp(-t / 0.0012))
            clk = bp(r.standard_normal(len(t)), 1500, 7500) * np.exp(-t / 0.0035) * click
            x = np.tanh(drive * (body + clk)) / np.tanh(drive)
            return lp(x, cut) * 0.95
        return self.memo(("kick", style, var % 3), make)

    def snare(self, style, var=0):
        def make():
            tone, decay, snappy, crack, cut = {
                "boombap": (188, 0.2, 0.95, 1.0, 14000),
                "lofi": (205, 0.13, 0.55, 0.35, 6500),
                "jazz": (225, 0.12, 0.6, 0.45, 11000),
                "cinematic": (170, 0.3, 0.9, 1.0, 12000),
            }[style]
            r = self.rng(2, var, len(style))
            t = _t(0.6)
            f = tone * r.uniform(0.98, 1.02) * (1 + 0.12 * np.exp(-t / 0.01))
            shell = sum(a * np.sin(2 * np.pi * np.cumsum(f * m) / SR) * np.exp(-t / d) for m, a, d in ((1, 1, 0.08), (1.6, 0.45, 0.05), (2.2, 0.25, 0.035)))
            wires = bp(r.standard_normal(len(t)), 1900, 10000) * np.exp(-t / decay) * snappy
            body = bp(r.standard_normal(len(t)), 250, 1800) * np.exp(-t / 0.04) * 0.45
            ck = hp(r.standard_normal(len(t)), 3000) * np.exp(-t / 0.004) * crack * 0.7
            x = np.tanh(1.3 * (0.6 * shell + wires + body + ck))
            return lp(x, cut) * 0.9
        return self.memo(("snare", style, var % 4), make)

    def rim(self, var=0):
        def make():
            r = self.rng(3, var)
            t = _t(0.12)
            x = bp(r.standard_normal(len(t)), 1400, 5000) * np.exp(-t / 0.008)
            x += 0.6 * (np.sin(2 * np.pi * 510 * t) + 0.5 * np.sin(2 * np.pi * 1690 * t)) * np.exp(-t / 0.015)
            return x * 0.6
        return self.memo(("rim", var % 2), make)

    def hat(self, kind="closed", var=0, bright=1.0):
        def make():
            r = self.rng(4, var, len(kind))
            L = {"closed": 0.12, "open": 0.7, "pedal": 0.15}[kind]
            t = _t(L)
            metal = sum(np.sign(np.sin(2 * np.pi * f * bright * t + r.uniform(0, 6))) for f in (205.3, 304.4, 369.6, 522.7, 540, 800))
            x = bp(0.45 * metal / 6 + 0.7 * r.standard_normal(len(t)), 6500, 15500, 3)
            d = {"closed": 0.026, "open": 0.32, "pedal": 0.045}[kind]
            x *= np.exp(-t / d) * (1 - np.exp(-t / 0.0004))
            if kind == "pedal":
                x = 0.7 * x + 0.25 * bp(r.standard_normal(len(t)), 400, 1600) * np.exp(-t / 0.01)
            return x
        return self.memo(("hat", kind, var % 4, bright), make)

    def _cymbal(self, key, L, count, lo, hi, dmin, dmax, wash, bell=0.0):
        def make():
            r = self.rng(5, *key)
            t = _t(L)
            f = np.exp(r.uniform(np.log(lo), np.log(hi), count))
            amp = (f / 1000) ** -0.2 * r.uniform(0.3, 1, count)
            dec = r.uniform(dmin, dmax, count) * (1000 / f) ** 0.3
            ph = r.uniform(0, 2 * np.pi, count)
            x = np.zeros(len(t))
            for fi, ai, di, pi in zip(f, amp, dec, ph):
                n = min(len(t), int(di * 7 * SR))
                x[:n] += ai * np.sin(2 * np.pi * fi * t[:n] + pi) * np.exp(-t[:n] / di)
            if bell:
                for m in (1, 2.03, 2.97, 4.1):
                    x += bell * 3 * np.sin(2 * np.pi * 720 * m * t) * np.exp(-t / (1.4 / m))
            x = hp(x, 300) / count**0.5
            x += wash * hp(r.standard_normal(len(t)), 3500) * np.exp(-t / (dmax * 0.6))
            x += 0.9 * bp(r.standard_normal(len(t)), 3000, 11000) * np.exp(-t / 0.005)
            return x * (1 - np.exp(-t / 0.0006)) / max(abs(x).max(), 1e-9)
        return self.memo(key, make)

    def ride(self, var=0, bell=False):
        return self.memo(("ridelp", var % 3, bell), lambda: lp(self._cymbal(("ride", var % 3, bell), 2.6, 70, 350, 9000, 0.6, 1.8, 0.08, 0.35 if bell else 0), 8500))

    def crash(self, var=0):
        return self._cymbal(("crash", var % 2), 4.5, 120, 400, 14000, 1.2, 3.4, 0.8)

    def brush(self, var=0):
        def make():
            r = self.rng(6, var)
            t = _t(0.25)
            return bp(r.standard_normal(len(t)), 1800, 8000) * np.exp(-t / 0.03) + 0.3 * bp(r.standard_normal(len(t)), 300, 1200) * np.exp(-t / 0.01)
        return self.memo(("brush", var % 3), make)

    def drum(self, f0, decay=0.5, var=0, noise=0.4):
        """Membrane (tom, taiko) with Bessel-mode partials and a pitch drop."""
        def make():
            r = self.rng(7, int(f0), var)
            t = _t(decay * 4)
            drop = 1 + 0.3 * np.exp(-t / 0.04)
            x = sum(a * np.sin(2 * np.pi * np.cumsum(f0 * m * drop) / SR) * np.exp(-t / (decay * dd))
                    for m, a, dd in ((1, 1, 1), (1.59, 0.5, 0.6), (2.14, 0.32, 0.45), (2.3, 0.22, 0.4), (2.65, 0.16, 0.3)))
            x += noise * lp(r.standard_normal(len(t)), 900) * np.exp(-t / 0.02)
            x += 0.3 * bp(r.standard_normal(len(t)), 1500, 6000) * np.exp(-t / 0.004)
            return np.tanh(1.4 * x) * (1 - np.exp(-t / 0.0008))
        return self.memo(("drum", int(f0), round(decay, 2), var % 3), make)

    # ---- keys and mallets

    def epiano(self, midi, dur, vel, var=0):
        def make():
            f = float(hz(midi))
            t = _t(dur + 0.7)
            k = np.clip((261 / f) ** 0.45, 0.4, 2)
            I = (0.35 + 1.9 * vel) * np.exp(-t / (0.3 * k)) + 0.25
            body = np.sin(2 * np.pi * f * t + I * np.sin(2 * np.pi * f * t))
            body2 = np.sin(2 * np.pi * f * 1.0011 * t + 0.8 * I * np.sin(2 * np.pi * f * 1.0011 * t))
            tine = np.sin(2 * np.pi * f * t + (0.25 + 1.2 * vel) * np.exp(-t / 0.035) * np.sin(2 * np.pi * 14 * f * t))
            amp = (0.6 * np.exp(-t / (0.45 * k)) + 0.4 * np.exp(-t / (3.0 * k))) * (1 - np.exp(-t / 0.0015))
            rel = np.where(t > dur, np.exp(-(t - dur) / 0.09), 1)
            x = (0.62 * body + 0.3 * body2 + 0.22 * tine * np.exp(-t / 0.18)) * amp * rel
            x = np.tanh((1 + vel) * x) / np.tanh(1 + vel)
            return x * (0.35 + 0.65 * vel)
        return self.memo(("ep", midi, round(dur * 20), round(vel * 8), var % 2), make)

    _board = None

    def piano(self, midi, dur, vel, var=0):
        def make():
            r = self.rng(8, midi, var)
            f = float(hz(midi))
            L = dur + (0.45 if midi < 89 else 1.5)
            t = _t(L)
            B = np.clip(1.4e-4 * (f / 130) ** 0.9, 1e-5, 2e-3)
            tau0 = np.clip(6.0 * (130 / f) ** 0.6, 0.5, 14)
            K = int(np.clip(9000 / f, 3, 18))
            strings = (-0.9, 0.0, 1.1) if midi >= 40 else (-0.6, 0.6) if midi >= 28 else (0.0,)
            x = np.zeros(len(t))
            for k in range(1, K + 1):
                fk = k * f * np.sqrt(1 + B * k * k)
                if fk > SR * 0.45:
                    break
                ak = abs(np.sin(np.pi * k * 0.122)) / k ** (1.5 - 0.8 * vel)
                tk = tau0 / (1 + 0.22 * (k - 1) * (f / 261) ** 0.3)
                env = 0.6 * np.exp(-t / (0.2 * tk)) + 0.4 * np.exp(-t / tk)
                for c in strings:
                    x += ak * env * np.sin(2 * np.pi * fk * 2 ** (c * r.uniform(0.6, 1.0) / 1200) * t + r.uniform(0, 6.3))
            x /= len(strings)
            x += lp(r.standard_normal(len(t)), 1200 + 3500 * vel) * np.exp(-t / 0.006) * 0.08 * vel
            if midi < 89:
                x *= np.where(t > dur, np.exp(-(t - dur) / 0.11), 1)
            if Kit._board is None:
                rb = np.random.default_rng(11)
                tb = _t(0.12)
                ir = bp(rb.standard_normal(len(tb)), 90, 5000) * np.exp(-tb / 0.03)
                Kit._board = ir / np.linalg.norm(ir)
            x = 0.8 * x + 0.35 * oaconvolve(x, Kit._board)[: len(x)]
            return x * (1 - np.exp(-t / 0.001)) * (0.25 + 0.75 * vel) * 0.5
        return self.memo(("piano", midi, round(dur * 20), round(vel * 8), var % 2), make)

    def vibes(self, midi, dur, vel, var=0):
        def make():
            r = self.rng(9, midi, var)
            f = float(hz(midi))
            t = _t(dur + 1.4)
            s = np.clip((523 / f) ** 0.5, 0.5, 2)
            x = sum(a * np.sin(2 * np.pi * f * m * t + r.uniform(0, 6)) * np.exp(-t / (d * s))
                    for m, a, d in ((1, 1, 2.4), (3.98, 0.12 + 0.3 * vel, 0.5), (9.92, 0.08 * vel, 0.12)))
            x += bp(r.standard_normal(len(t)), 900, 6000) * np.exp(-t / 0.003) * 0.08 * vel
            x *= np.where(t > dur + 0.25, np.exp(-(t - dur - 0.25) / 0.3), 1) * (1 - np.exp(-t / 0.0008))
            return x * (0.3 + 0.7 * vel) * 0.55
        return self.memo(("vibes", midi, round(dur * 20), round(vel * 8), var % 2), make)

    # ---- plucked strings

    def _ks(self, f, L, decay, bright, pick, r, stretch=0.5):
        N = max(2, int(SR / f))
        n = int(L * SR / (f * (N + stretch) / SR)) + 2
        exc = r.uniform(-1, 1, N)
        exc = lfilter([bright], [1, bright - 1], exc)
        exc = exc - np.roll(exc, max(1, int(N * pick)))
        exc -= exc.mean()
        g = np.exp(-1 / (f * decay))
        y = np.zeros(n + N + 1)
        y[1 : N + 1] = exc
        pos = N + 1
        while pos < len(y):
            m = min(N, len(y) - pos)
            y[pos : pos + m] = g * ((1 - stretch) * y[pos - N : pos - N + m] + stretch * y[pos - N - 1 : pos - N - 1 + m])
            pos += m
        y = y[1:]
        ratio = f * (N + stretch) / SR
        out_n = int(L * SR)
        return np.interp(np.arange(out_n) * ratio, np.arange(len(y)), y, right=0)

    def upright(self, midi, dur, vel, var=0):
        def make():
            r = self.rng(10, midi, var)
            f = float(hz(midi))
            L = dur + 0.25
            x = self._ks(f, L, np.clip(1.5 * (55 / f) ** 0.3, 0.6, 2.5), 0.18 + 0.25 * vel, 0.2, r)
            t = _t(L)[: len(x)]
            x += lp(r.standard_normal(len(x)), 280) * np.exp(-t / 0.014) * 0.35 * vel
            x = eq(x, ("peak", 98, 5, 1.1), ("peak", 230, 2, 1.2), ("peak", 900, -3, 0.8))
            x = lp(x, 2400) * np.where(t > dur, np.exp(-(t - dur) / 0.05), 1)
            return x / max(abs(x).max(), 1e-9) * (0.45 + 0.55 * vel)
        return self.memo(("upright", midi, round(dur * 20), round(vel * 6), var % 3), make)

    def roundbass(self, midi, dur, vel, var=0):
        def make():
            r = self.rng(12, midi, var)
            f = float(hz(midi))
            t = _t(dur + 0.12)
            x = np.sin(2 * np.pi * f * t) + 0.28 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
            pl = self._ks(f, dur + 0.12, 0.35, 0.3, 0.25, r)[: len(t)]
            x = 0.85 * x + 0.35 * pl / max(abs(pl).max(), 1e-9)
            env = (0.75 * np.exp(-t / 1.4) + 0.25) * (1 - np.exp(-t / 0.004)) * np.where(t > dur, np.exp(-(t - dur) / 0.04), 1)
            return lp(np.tanh(1.3 * x * env), 1400) * (0.5 + 0.5 * vel)
        return self.memo(("round", midi, round(dur * 20), round(vel * 6), var % 2), make)

    def guitar(self, midi, dur, vel, var=0, muted=False):
        def make():
            r = self.rng(13, midi, var)
            f = float(hz(midi))
            L = dur + (0.08 if muted else 0.6)
            x = self._ks(f, L, 0.16 if muted else np.clip(2.4 * (196 / f) ** 0.4, 0.6, 4), 0.32 + 0.35 * vel, 0.14, r)
            t = _t(L)[: len(x)]
            x = eq(x, ("peak", 110, 3, 1.0), ("peak", 230, 2, 1.0), ("peak", 2500, -2, 0.7))
            x = lp(x, 5500) * np.where(t > dur, np.exp(-(t - dur) / (0.03 if muted else 0.12)), 1)
            return x / max(abs(x).max(), 1e-9) * (0.4 + 0.6 * vel)
        return self.memo(("gtr", midi, round(dur * 20), round(vel * 6), var % 3, muted), make)

    # ---- ensembles

    def ensemble(self, kind, notes, dur, dyn=0.7, var=0):
        """Stereo saw ensemble: warm pad, strings, brass or airy shimmer."""
        def make():
            r = self.rng(14, var, *notes, len(kind))
            cfg = {
                "warm": dict(voices=5, det=0.14, att=1.4, rel=2.2, dark=700, bright=2200, vib=0.0),
                "air": dict(voices=4, det=0.2, att=2.5, rel=3.0, dark=1500, bright=5000, vib=0.0),
                "strings": dict(voices=6, det=0.09, att=0.45, rel=1.0, dark=1300, bright=5200, vib=0.0045),
                "brass": dict(voices=3, det=0.05, att=0.09, rel=0.35, dark=450, bright=3000, vib=0.002),
                "low": dict(voices=4, det=0.07, att=0.6, rel=1.2, dark=300, bright=1100, vib=0.003),
            }[kind]
            L = dur + cfg["rel"]
            t = _t(L)
            n = len(t)
            out = np.zeros((n, 2))
            vib = cfg["vib"] * np.sin(2 * np.pi * 5.2 * t + r.uniform(0, 6)) * np.clip((t - 0.25) / 0.6, 0, 1)
            scoop = -0.015 * np.exp(-t / 0.05) if kind == "brass" else 0
            for note in notes:
                f = float(hz(note))
                for v in range(cfg["voices"]):
                    off = (v - (cfg["voices"] - 1) / 2) / max(1, cfg["voices"] - 1)
                    fv = f * 2 ** (off * cfg["det"] / 12) * (1 + vib + scoop + 0.0015 * np.sin(2 * np.pi * r.uniform(0.1, 0.3) * t))
                    s = saw(fv, n, r.uniform())
                    pan = off * 0.8
                    out[:, 0] += s * np.sqrt(0.5 * (1 - pan))
                    out[:, 1] += s * np.sqrt(0.5 * (1 + pan))
            out /= np.sqrt(cfg["voices"] * len(notes))
            env = np.minimum(1, t / cfg["att"]) ** 1.5 * np.where(t > dur, np.exp(-(t - dur) / (cfg["rel"] / 3)), 1)
            if kind == "brass":
                b = dyn * (1 - np.exp(-t / 0.12)) * (0.8 + 0.2 * np.exp(-t / 0.3))
            else:
                b = np.clip(dyn * env, 0, 1)
            out = lp(out, cfg["dark"]) * (1 - b)[:, None] + lp(out, cfg["bright"]) * b[:, None]
            out = hp(out, 70 if kind != "low" else 30)
            if kind == "brass":
                out = np.tanh(1.6 * out) / 1.2
            return out * env[:, None]
        return self.memo(("ens", kind, tuple(notes), round(dur * 10), round(dyn * 6), var % 2), make)

    def spiccato(self, midi, vel, var=0):
        def make():
            r = self.rng(15, midi, var)
            f = float(hz(midi))
            t = _t(0.32)
            x = sum(saw(f * 2 ** (d / 1200), len(t), r.uniform()) for d in (-7, 0, 6))
            x = lp(x, 2200 + 2500 * vel) * np.exp(-t / 0.085) * (1 - np.exp(-t / 0.005))
            x += bp(r.standard_normal(len(t)), 2000, 7000) * np.exp(-t / 0.01) * 0.1
            return hp(x, 120) * (0.4 + 0.6 * vel) / 3
        return self.memo(("spic", midi, round(vel * 6), var % 2), make)

    def boom(self):
        def make():
            r = self.rng(16)
            t = _t(4)
            sub = np.sin(2 * np.pi * np.cumsum(30 + 50 * np.exp(-t / 0.15)) / SR) * np.exp(-t / 1.4)
            crack = bp(r.standard_normal(len(t)), 150, 5000) * np.exp(-t / 0.08)
            tail = lp(r.standard_normal(len(t)), 400) * np.exp(-t / 1.0) * 0.4
            return np.tanh(1.6 * (sub + 0.5 * crack + tail))
        return self.memo(("boom",), make)

    def riser(self, length):
        def make():
            r = self.rng(17, int(length * 100))
            t = _t(length)
            u = t / length
            n = r.standard_normal(len(t))
            x = lp(n, 600) * (1 - u) + bp(n, 2000, 9000) * u
            tone = saw(110 * 2 ** (3 * u**2), len(t)) * 0.15
            return (x * 0.6 + lp(tone, 4000)) * u**2.2
        return self.memo(("riser", round(length, 2)), make)

    def crackle(self, seconds):
        r = self.rng(18)
        n = int(seconds * SR)
        x = np.zeros(n)
        pops = r.integers(0, n, int(seconds * 7))
        x[pops] = r.normal(0, 1, len(pops)) * r.random(len(pops)) ** 3
        x = bp(x, 900, 8000) * 3 + 0.015 * bp(r.standard_normal(n), 400, 5000)
        return np.column_stack([x, np.roll(x, 397)])

    def wind(self, seconds):
        r = self.rng(19)
        n = int(seconds * SR)
        t = np.arange(n) / SR
        out = np.zeros((n, 2))
        for ch in range(2):
            x = r.standard_normal(n)
            a, b = bp(x, 300, 900), bp(x, 900, 2600)
            m = 0.5 + 0.5 * np.sin(2 * np.pi * 0.031 * t + ch + r.uniform(0, 6))
            out[:, ch] = (a * (1 - m) + b * m) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t + ch * 2))
        return out


# ------------------------------------------------------------------ harmony

QUAL = {
    "maj": [0, 4, 7], "min": [0, 3, 7], "maj7": [0, 4, 7, 11], "maj9": [0, 4, 7, 11, 14],
    "69": [0, 4, 7, 9, 14], "m7": [0, 3, 7, 10], "m9": [0, 3, 7, 10, 14], "m11": [0, 3, 7, 10, 14, 17],
    "7": [0, 4, 7, 10], "9": [0, 4, 7, 10, 14], "13": [0, 4, 7, 10, 14, 21], "7b9": [0, 4, 7, 10, 13],
    "m7b5": [0, 3, 6, 10], "add9": [0, 4, 7, 14], "madd9": [0, 3, 7, 14], "sus2": [0, 2, 7],
    "sus4": [0, 5, 7], "m6": [0, 3, 7, 9], "6": [0, 4, 7, 9],
}

PROGS = {
    "lofi": [
        [(2, "m9", 4), (7, "13", 4), (0, "maj9", 4), (9, "m9", 4)],
        [(5, "maj9", 4), (4, "m7", 4), (9, "m9", 4), (2, "m9", 2), (7, "13", 2)],
        [(0, "maj9", 4), (4, "m7", 4), (5, "maj9", 4), (5, "m6", 4)],
        [(9, "m9", 4), (2, "m9", 4), (7, "13", 4), (0, "maj9", 4)],
    ],
    "boombap": [
        [(0, "m9", 4), (5, "9", 4)],
        [(0, "m9", 4), (8, "maj7", 4), (5, "m9", 4), (7, "m7", 4)],
        [(0, "m9", 4), (3, "maj9", 4), (8, "maj7", 4), (7, "7b9", 4)],
    ],
    "jazz": [
        [(0, "maj7", 2), (9, "7", 2), (2, "m7", 2), (7, "7", 2), (4, "m7", 2), (9, "7", 2), (2, "m7", 2), (7, "7", 2),
         (0, "maj7", 2), (0, "7", 2), (5, "maj7", 2), (5, "m6", 2), (4, "m7", 2), (9, "7b9", 2), (2, "m7", 2), (7, "13", 2)],
        [(2, "m7", 4), (7, "13", 4), (0, "maj9", 4), (0, "69", 4), (11, "m7b5", 4), (4, "7b9", 4), (9, "m9", 4), (2, "m7", 2), (7, "7b9", 2)],
        [(0, "69", 4), (9, "m7", 4), (2, "m9", 4), (7, "13", 4), (4, "m7", 4), (9, "7b9", 4), (2, "m9", 4), (7, "13", 4)],
    ],
    "ambient": [
        [(0, "add9", 8), (9, "m9", 8), (5, "maj9", 8), (7, "sus2", 8)],
        [(0, "maj9", 8), (4, "m7", 8), (5, "add9", 8), (0, "sus2", 8)],
        [(5, "maj9", 8), (0, "add9", 8), (9, "m7", 8), (7, "sus4", 8)],
    ],
    "cinematic": [
        [(0, "min", 4), (8, "maj", 4), (3, "maj", 4), (10, "maj", 4)],
        [(0, "min", 4), (5, "min", 4), (8, "maj", 4), (7, "maj", 4)],
        [(0, "min", 4), (8, "maj", 4), (5, "min", 4), (7, "sus4", 2), (7, "maj", 2)],
    ],
}
LABEL = {0: "I", 2: "ii", 3: "bIII", 4: "iii", 5: "IV", 7: "V", 8: "bVI", 9: "vi", 10: "bVII", 11: "vii"}
SCALES = {"lofi": [0, 2, 4, 7, 9], "boombap": [0, 3, 5, 7, 10], "jazz": [0, 2, 4, 5, 7, 9, 11],
          "ambient": [0, 2, 4, 7, 9], "cinematic": [0, 2, 3, 5, 7, 8, 10]}


def voice(tones, prev, lo, hi):
    """Choose an inversion of pitch classes inside [lo, hi] closest to the previous voicing."""
    pcs = list(dict.fromkeys(p % 12 for p in tones))
    best, cost = None, 1e9
    for r in range(len(pcs)):
        seq = pcs[r:] + pcs[:r]
        for start in range(lo, lo + 12):
            if start % 12 != seq[0]:
                continue
            v = [start]
            for p in seq[1:]:
                nxt = v[-1] + 1
                while nxt % 12 != p:
                    nxt += 1
                v.append(nxt)
            if v[-1] > hi:
                continue
            c = sum(abs(a - b) for a, b in zip(sorted(v), sorted(prev))) if prev and len(prev) == len(v) else abs(np.mean(v) - (lo + hi) / 2) * 2
            if c < cost:
                best, cost = v, c
    return best or sorted(lo + p for p in pcs)


def upper(q, rootless=True):
    iv = QUAL[q]
    if rootless and len(iv) >= 5:
        iv = [i for i in iv if i != 0]
        if len(iv) > 4:
            iv = [i for i in iv if i != 7]
    return iv


def timeline(prog, bars, beats_per_bar=4):
    """Expand a progression cyclically into (start_beat, beats, offset, quality)."""
    out, beat, i = [], 0, 0
    total = bars * beats_per_bar
    while beat < total:
        off, q, b = prog[i % len(prog)]
        out.append((beat, min(b, total - beat), off, q))
        beat += b
        i += 1
    return out


def chord_at(tl, beat):
    for c in tl:
        if c[0] <= beat < c[0] + c[1]:
            return c
    return tl[-1]


# ------------------------------------------------------------------ melody


RHYTHMS = [
    [(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)],
    [(0.5, 0.5), (1, 1), (2.5, 0.5), (3, 1)],
    [(0, 0.75), (0.75, 0.75), (1.5, 1.5), (3.5, 0.5)],
    [(0, 2), (2.5, 0.5), (3, 1)],
    [(1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 1.5)],
    [(0, 1), (1.5, 1), (3, 1)],
]


def motif(rng, bars=2):
    """A short rhythmic and melodic cell: list of (beat, dur, step) with steps in scale degrees."""
    notes, deg = [], 0
    for b in range(bars):
        for pos, dur in RHYTHMS[rng.integers(len(RHYTHMS))]:
            deg += int(rng.choice([-2, -1, -1, 0, 1, 1, 2, 3]))
            deg = int(np.clip(deg, -4, 6))
            notes.append((b * 4 + pos, dur, deg))
    return notes


def realise(cell, tl, start_beat, tonic, scale, centre, shift=0, snap=True):
    """Map a motif onto the harmony, snapping strong-beat notes to chord tones."""
    out = []
    for pos, dur, deg in cell:
        beat = start_beat + pos
        d = deg + shift
        octv, idx = divmod(d, len(scale))
        m = centre + scale[idx] + 12 * octv
        _, _, off, q = chord_at(tl, beat)
        if snap and abs(pos - round(pos)) < 1e-6:
            tones = [(tonic + off + i) % 12 for i in QUAL[q]]
            m = min((m + k for k in range(-2, 3)), key=lambda x: (x % 12 not in tones, abs(x - m)))
        out.append((beat, dur, int(m)))
    return out


# ------------------------------------------------------------------ arrangement


def plan_sections(bars, loop, genre):
    """Section label per bar: intro, A, B, break, outro."""
    if loop:
        return ["A" if (b // 8) % 2 == 0 else "B" for b in range(bars)]
    intro = 4 if bars >= 24 else 2 if bars >= 8 else 0
    outro = 4 if bars >= 32 else 2 if bars >= 12 else 0
    body = bars - intro - outro
    cycle = ["A"] * 8 + ["B"] * 8 + ["A"] * 8 + ["break"] * 4 + ["B"] * 8
    if genre == "ambient":
        cycle = ["A"] * 8 + ["B"] * 8 + ["break"] * 4 + ["B"] * 8
    out = []
    while len(out) < body:
        out += cycle
    return ["intro"] * intro + out[:body] + ["outro"] * outro


def render(genre, bpm, tonic_pc, bars, n, seed, loop, seconds):
    rng = np.random.default_rng([seed, 4242])
    kit = Kit(seed)
    beat = 60 / bpm
    secs = plan_sections(bars, loop, genre)
    prog = PROGS[genre][int(rng.integers(len(PROGS[genre])))]
    if genre == "jazz":
        while sum(b for *_, b in prog) % 32:
            prog = prog + prog
    tl = timeline(prog, bars)
    tonic = 48 + tonic_pc if tonic_pc < 6 else 36 + tonic_pc
    buses = {k: Bus(n) for k in ("drums", "bass", "keys", "lead", "pad", "fx", "perc")}
    args = dict(kit=kit, rng=rng, beat=beat, bars=bars, secs=secs, tl=tl, tonic=tonic, buses=buses, n=n)
    {"lofi": _lofi, "boombap": _boombap, "jazz": _jazz, "ambient": _ambient, "cinematic": _cinematic}[genre](**args)
    mixed = _mix(genre, buses, kit, beat, n, seed)
    labels = [f"{LABEL.get(off, off)}{q}" for off, q, _ in prog][:16]
    return mixed, labels


def _hum(rng, s):
    return float(rng.normal(0, s))


def _beats(secs, label):
    return [b for b, s in enumerate(secs) if s == label]


def _lofi(kit, rng, beat, bars, secs, tl, tonic, buses, n, boombap=False):
    bar = 4 * beat
    s16 = beat / 4
    swing = 0.16 if boombap else 0.3
    style = "boombap" if boombap else "lofi"

    def at(b, step):
        return b * bar + step * s16 + (swing * s16 if step % 2 else 0) + _hum(rng, 0.003 if boombap else 0.006)

    kicks = [[0, 10], [0, 7, 10], [0, 6, 10, 15], [0, 3, 10]] if not boombap else [[0, 6, 10], [0, 7, 10, 11], [0, 10, 13], [0, 3, 6, 10]]
    kp = [kicks[rng.integers(len(kicks))] for _ in range(2)]
    D = buses["drums"]
    for b, sec in enumerate(secs):
        last = b + 1 < bars and secs[b + 1] != sec
        if sec in ("A", "B", "outro") or (sec == "intro" and b >= len(_beats(secs, "intro")) - 1 and boombap):
            pat = kp[(b // 2) % 2] if b % 4 != 3 else kp[(b // 2) % 2][:2]
            for s in pat:
                D.add(kit.kick(style, b + s), at(b, s), 0.95 if s == 0 else 0.8)
            for s in (4, 12):
                if last and s == 12 and rng.random() < 0.5:
                    for k, ss in enumerate((12, 13, 14, 15)):
                        D.add(kit.snare(style, ss), at(b, ss), 0.3 + 0.15 * k)
                else:
                    D.add(kit.snare(style, b + s), at(b, s), 0.85 if boombap else 0.7)
            if rng.random() < 0.6:
                D.add(kit.snare(style, 9), at(b, int(rng.choice([7, 9, 15]))), 0.16)
            for s in range(0, 16, 2):
                acc = 0.55 if s % 4 == 0 else 0.4
                if sec == "B" and not boombap and s % 4 == 2:
                    acc += 0.05
                D.add(kit.hat("closed", b * 16 + s), at(b, s), acc * rng.uniform(0.8, 1.05), 0.25)
                if rng.random() < (0.3 if sec == "B" else 0.15):
                    D.add(kit.hat("closed", s + 1), at(b, s + 1), 0.17, 0.25)
            if b % 4 == 3 and rng.random() < 0.5:
                D.add(kit.hat("open", b), at(b, 14), 0.25, 0.3)
            if boombap and sec == "B" and secs[b - 1] != "B":
                D.add(kit.crash(b), at(b, 0), 0.28, -0.4)
        elif sec == "intro" and not boombap and b % 2 == 1:
            D.add(kit.rim(b), at(b, 12), 0.35)
    # Harmony: electric piano, voice-led, with a re-strike and an anticipation.
    K, B, L = buses["keys"], buses["bass"], buses["lead"]
    prev = None
    for start, length, off, q in tl:
        b = int(start // 4)
        if b >= bars:
            break
        sec = secs[b]
        notes = voice([tonic + off + i for i in upper(q)], prev, 53, 76)
        prev = notes
        t0 = start * beat
        vel = 0.55 if sec in ("intro", "break") else 0.65
        hits = [(0, min(length, 2.5) - 0.15, vel)]
        if length >= 4:
            hits.append((2.5 + (swing / 4), 1.2, vel * 0.75)) if rng.random() < 0.6 else hits.append((3.5 + swing / 4, 0.45, vel * 0.7))
        for pos, dur, v in hits:
            for j, m in enumerate(notes):
                K.add(kit.epiano(m, dur * beat, v * rng.uniform(0.9, 1.05), j), t0 + pos * beat + j * 0.006 + _hum(rng, 0.004), 0.42, (j - 1.5) * 0.18)
        # Bass: root, a fifth or octave push, chromatic approach into the next chord.
        if sec != "intro" or boombap:
            r = tonic + off - 12
            while r > 48:
                r -= 12
            while r < 33:
                r += 12
            inst = kit.upright if boombap else kit.roundbass
            B.add(inst(r, beat * min(length, 2) * 0.9, 0.8), t0 + _hum(rng, 0.003), 0.8)
            if length >= 4:
                B.add(inst(r + int(rng.choice([7, 12, 10])), beat * 0.9, 0.6), t0 + (2.5 + swing / 4) * beat, 0.6)
                nxt = chord_at(tl, start + length)
                tgt = tonic + nxt[2] - 12
                while tgt > 48:
                    tgt -= 12
                while tgt < 33:
                    tgt += 12
                if rng.random() < 0.6:
                    B.add(inst(tgt + int(rng.choice([-1, 1, -2])), beat * 0.4, 0.5), t0 + (3.5 + swing / 4) * beat, 0.5)
    # Melody: a two-bar motif in the B sections, repeated and varied.
    scale = SCALES[style]
    cells = [motif(rng), motif(rng)]
    centre = tonic + 24 if not boombap else tonic + 24
    b = 0
    while b < bars:
        if secs[b] == "B" or (secs[b] == "A" and not boombap and (b // 8) % 2 == 1):
            cell = cells[(b // 2) % 2]
            shift = 0 if (b // 4) % 2 == 0 else 2
            for st, du, m in realise(cell, tl, b * 4, tonic % 12, scale, centre, shift):
                if boombap:
                    L.add(kit.vibes(m, du * beat * 0.9, 0.55, int(st)), st * beat + _hum(rng, 0.005), 0.32, 0.15)
                else:
                    L.add(kit.guitar(m, du * beat * 0.95, 0.6, int(st)), st * beat + (swing * beat / 4 if (st * 4) % 2 else 0), 0.42, 0.2)
        b += 2


def _boombap(**kw):
    _lofi(boombap=True, **kw)


def _jazz(kit, rng, beat, bars, secs, tl, tonic, buses, n):
    ratio = float(np.interp(60 / beat, [100, 180], [0.66, 0.58]))
    D, B, K, L = buses["drums"], buses["bass"], buses["keys"], buses["lead"]

    def at(beat_pos, off8=False):
        return (beat_pos + (ratio if off8 else 0)) * beat + _hum(rng, 0.005)

    for b, sec in enumerate(secs):
        bb = b * 4
        end_of_form = b % 8 == 7
        for i in range(4):
            v = 0.26 if i % 2 == 0 else 0.32
            if sec != "intro" or b >= 1:
                D.add(kit.ride(b * 4 + i, bell=False), at(bb + i), v * rng.uniform(0.85, 1.05), 0.35)
            if i in (1, 3):
                if sec not in ("intro",) or b >= 1:
                    D.add(kit.ride(i), at(bb + i - 1, True), 0.18 * rng.uniform(0.8, 1.1), 0.35)
                D.add(kit.hat("pedal", b + i), at(bb + i), 0.35, -0.25)
            D.add(kit.kick("jazz", i), at(bb + i), 0.12)
            for off8 in (False, True):
                if sec in ("A", "B") and rng.random() < (0.12 if sec == "A" else 0.2):
                    D.add(kit.snare("jazz", b + i), at(bb + i, off8), rng.uniform(0.12, 0.28), 0.1)
        if end_of_form and sec in ("A", "B") and rng.random() < 0.7:
            for k in range(6):
                D.add(kit.snare("jazz", k), (bb + 2 + k / 3) * beat, 0.25 + 0.08 * k, 0.1)
            if b + 1 < bars:
                D.add(kit.crash(b), (bb + 4) * beat, 0.3, -0.3)
    # Walking bass.
    last = tonic - 12 + tl[0][2]
    for start, length, off, q in tl:
        b = int(start // 4)
        if b >= bars:
            break
        root = tonic - 24 + off
        while root < 31:
            root += 12
        while root > 45:
            root -= 12
        if abs(root - 12 - last) < abs(root - last) and root - 12 >= 28:
            root -= 12
        nxt = chord_at(tl, start + length)
        target = tonic - 24 + nxt[2]
        while abs(target - root) > 7:
            target += 12 if target < root else -12
        tones = [root + i for i in QUAL[q][:4]] + [root + i - 12 for i in QUAL[q][1:4]]
        two_feel = secs[b] == "intro"
        steps = int(length)
        line = [root]
        for k in range(1, steps):
            if k == steps - 1:
                line.append(target + int(rng.choice([-1, 1, 7 - 12, 2])))
            else:
                goal = root + (target - root) * k / steps
                cands = sorted(tones, key=lambda m: abs(m - goal) + rng.uniform(0, 2.5))
                pick = next(m for m in cands if m != line[-1])
                line.append(pick)
        for k, m in enumerate(line):
            if two_feel and k % 2:
                continue
            B.add(kit.upright(int(m), beat * (1.9 if two_feel else 0.92), 0.75 if k == 0 else 0.62, k), at(start + k), 0.85)
        if not two_feel and steps >= 4 and rng.random() < 0.25:
            B.add(kit.upright(int(line[2]), beat * 0.25, 0.3, 9), at(start + 2, True), 0.5)
        last = line[-1]
    # Piano comping: rootless voicings with Charleston and anticipation rhythms.
    prev = None
    for start, length, off, q in tl:
        b = int(start // 4)
        if b >= bars or secs[b] == "intro" and b == 0:
            continue
        notes = voice([tonic + off + i for i in upper(q, True) if i != 0], prev, 52, 72)
        prev = notes
        rhythms = [[(0, 0.7)], [(0, 0.35), (1, 0.4, True)], [(1, 0.6)], [(-1, 0.4, True)], [(0.0, 0.3), (2, 0.3)]] if length >= 4 else [[(0, 0.6)], [(-1, 0.35, True)], [(1, 0.3)]]
        pattern = rhythms[rng.integers(len(rhythms))]
        for hit in pattern:
            pos, dur = hit[0], hit[1]
            off8 = len(hit) > 2
            v = rng.uniform(0.45, 0.68)
            for j, m in enumerate(notes):
                K.add(kit.piano(m, dur * beat, v, j), at(start + pos, off8) + j * 0.004, 0.55, -0.15 + j * 0.1)
    # Vibraphone head on A sections, freer variations on B.
    cells = [motif(rng), motif(rng), motif(rng)]
    scale = SCALES["jazz"]
    b = 0
    while b < bars:
        sec = secs[b]
        if sec in ("A", "B"):
            if sec == "A":
                cell = cells[0] if b % 4 == 0 else cells[1]
                shift = 0
            else:
                cell = cells[2] if b % 4 == 0 else motif(rng)
                shift = int(rng.choice([0, 2, -1]))
            for st, du, m in realise(cell, tl, b * 4, tonic % 12, scale, tonic + 24, shift):
                frac = st - int(st)
                swung = abs(frac - 0.5) < 1e-6
                tpos = (int(st) + (ratio if swung else frac)) * beat
                L.add(kit.vibes(m, du * beat * 0.9, rng.uniform(0.5, 0.75), int(st)), tpos + _hum(rng, 0.006), 0.42, 0.25)
        elif sec == "outro" and b == bars - 1:
            m = tonic + 24 + 7
            L.add(kit.vibes(m, beat * 4, 0.5), b * 4 * beat, 0.4, 0.25)
        b += 2


def _ambient(kit, rng, beat, bars, secs, tl, tonic, buses, n):
    P, B, L, F = buses["pad"], buses["bass"], buses["lead"], buses["fx"]
    prev = None
    for start, length, off, q in tl:
        b = int(start // 4)
        if b >= bars:
            break
        sec = secs[b]
        lo, hi = (50, 70) if sec != "B" else (55, 79)
        notes = voice([tonic + off + i for i in QUAL[q]], prev, lo, hi)
        prev = notes
        dur = length * beat + 1.5
        P.add(kit.ensemble("warm", notes, dur, 0.5 if sec == "B" else 0.35), start * beat - 0.6, 0.55)
        if sec == "B":
            P.add(kit.ensemble("air", [m + 12 for m in notes[1:]], dur, 0.5), start * beat - 0.3, 0.22)
        if sec != "intro" or start > 0:
            root = tonic - 12 + off
            while root > 45:
                root -= 12
            B.add(kit.ensemble("low", [root], dur, 0.4), start * beat - 0.5, 0.4)
    scale = SCALES["ambient"]
    cells = [motif(rng), motif(rng)]
    b = 0
    while b < bars:
        if secs[b] in ("A", "B"):
            cell = cells[(b // 4) % 2]
            for st, du, m in realise(cell, tl, b * 4, tonic % 12, scale, tonic + 24 + (12 if secs[b] == "B" else 0)):
                if rng.random() < 0.75:
                    L.add(kit.piano(m, du * beat, rng.uniform(0.25, 0.45), int(st)), st * beat + _hum(rng, 0.01), 0.55, rng.uniform(-0.4, 0.4))
        b += 2
    F.add(kit.wind(n / SR), 0, 0.05)


def _cinematic(kit, rng, beat, bars, secs, tl, tonic, buses, n):
    D, B, K, P, L, F = (buses[k] for k in ("drums", "bass", "keys", "pad", "lead", "fx"))
    bar = 4 * beat
    s16 = beat / 4
    prev = None
    energy = []
    for b, sec in enumerate(secs):
        run = 0
        while b - run - 1 >= 0 and secs[b - run - 1] == sec:
            run += 1
        energy.append({"intro": 0.3, "A": 0.45 + 0.05 * run, "B": 1.0, "break": 0.25, "outro": 0.35}[sec])
    for start, length, off, q in tl:
        b = int(start // 4)
        if b >= bars:
            break
        sec, e = secs[b], energy[b]
        notes = voice([tonic + off + i for i in QUAL[q]], prev, 52, 72)
        prev = notes
        dur = length * beat
        P.add(kit.ensemble("strings", notes, dur + 0.2, min(1, 0.3 + 0.6 * e)), start * beat, 0.5 + 0.3 * e)
        root = tonic + off - 24
        while root < 33:
            root += 12
        B.add(kit.ensemble("low", [root, root + 12], dur + 0.2, min(1, 0.3 + 0.5 * e)), start * beat, 0.5 + 0.3 * e)
        if sec == "B":
            P.add(kit.ensemble("strings", [m + 12 for m in notes], dur + 0.2, 0.9), start * beat, 0.4)
            K.add(kit.ensemble("brass", [m - 12 for m in notes], dur, 0.85), start * beat, 0.45)
        if sec in ("A", "B"):
            pat = [root + 24, root + 31, root + 36, root + 31]
            step = 2 if sec == "A" and e < 0.7 else 1
            for k in range(0, int(length * 4), step):
                K.add(kit.spiccato(pat[(k // step) % 4], 0.5 + 0.4 * e, k), start * beat + k * s16 + _hum(rng, 0.002), 0.33 * (0.6 + 0.5 * e), 0.35 * (-1) ** k)
        if sec == "break" or (sec == "intro" and length >= 4):
            m = notes[-1] + 12
            K.add(kit.piano(m, beat * 1.5, 0.4), start * beat, 0.55, 0.2)
    for b, sec in enumerate(secs):
        t0 = b * bar
        e = energy[b]
        if sec == "B":
            for s in (0, 3, 6, 8, 11, 14):
                D.add(kit.drum(62 if s % 8 == 0 else 78, 0.55, s), t0 + s * s16, 0.85 if s in (0, 8) else 0.55, -0.15 if s % 3 else 0.15)
            if b % 2 == 1:
                for k, s in enumerate((12, 13, 14, 15)):
                    D.add(kit.drum(140 + 20 * k, 0.25, k), t0 + s * s16, 0.35 + 0.1 * k, 0.4 - 0.25 * k)
            D.add(kit.snare("cinematic", b), t0 + 4 * s16 * 2, 0.35, 0.1)
            D.add(kit.snare("cinematic", b + 1), t0 + 12 * s16, 0.35, 0.1)
        elif sec == "A" and e > 0.5:
            for s in (0, 8) if e < 0.7 else (0, 6, 8, 14):
                D.add(kit.drum(62, 0.5, s), t0 + s * s16, 0.6 * e)
        if b + 1 < bars and secs[b + 1] == "B" and sec != "B":
            F.add(kit.riser(bar), t0, 0.35)
            D.add(kit.drum(150, 0.2, 1), t0 + 3 * beat + beat / 3, 0.3)
            D.add(kit.drum(130, 0.2, 2), t0 + 3 * beat + 2 * beat / 3, 0.4)
        if sec == "B" and (b == 0 or secs[b - 1] != "B"):
            F.add(kit.boom(), t0, 0.7)
            D.add(kit.crash(b), t0, 0.4, 0.2)
            K.add(kit.ensemble("brass", [tonic - 12, tonic - 5], bar * 0.9, 1.0), t0, 0.5)
    cells = [motif(rng), motif(rng)]
    b = 0
    while b < bars:
        if secs[b] == "B":
            cell = cells[(b // 2) % 2]
            for st, du, m in realise(cell, tl, b * 4, tonic % 12, SCALES["cinematic"], tonic + 24):
                L.add(kit.ensemble("strings", [m], du * beat * 1.05, 0.95, int(st)), st * beat, 0.45)
                L.add(kit.ensemble("brass", [m - 12], du * beat, 0.7, int(st)), st * beat, 0.25)
        b += 2


# ------------------------------------------------------------------ mixing


def _mix(genre, buses, kit, beat, n, seed):
    x = {k: v.x for k, v in buses.items()}
    if genre in ("lofi", "boombap"):
        lofi = genre == "lofi"
        dr = eq(x["drums"], ("high", 7000, -4 if lofi else 0), ("peak", 120, 2), ("low", 60, 1))
        dr = compress(dr, -16, 3.5, 0.004, 0.12, makeup=2)
        dr = np.tanh(1.3 * dr) / 1.1
        keys = chorus(eq(x["keys"], ("low", 200, -3), ("high", 6000, -4 if lofi else -1)), 0.55, 0.0028, 0.012, 0.5)
        lead = eq(x["lead"], ("low", 250, -4))
        kickenv = np.abs(x["drums"]).max(1)
        duck = 1 - 0.3 * np.minimum(1, onepole((maximum_filter1d(kickenv, int(0.03 * SR)) > 0.4).astype(float), 0.09) * 1.0)
        music = (keys + lead) * duck[:, None]
        bass = eq(x["bass"], ("low", 70, 2), ("peak", 700, 2, 1.0)) * (1 - 0.5 * (1 - duck))[:, None]
        bass = compress(bass, -14, 3, 0.01, 0.15, makeup=1)
        if lofi:
            music = wow(music, 1.0, seed)
        wet = reverb(music * 0.5 + dr * 0.1, 1.6 if lofi else 1.1, seed, bright=0.7)
        mix = dr * 0.95 + bass * 0.9 + music + 0.22 * wet
        if lofi:
            mix = eq(mix, ("high", 8500, -3.5), ("low", 120, 1.0))
            mix += 0.7 * kit.crackle(n / SR)[:n] * 0.08
            mix = np.tanh(1.2 * mix) / 1.1
        return master(mix, -14 if lofi else -12, glue=(-22, 2.0), air=0.5 if lofi else 1.5)
    if genre == "jazz":
        dr = eq(x["drums"], ("high", 9000, 1.5), ("low", 100, -1))
        dr = compress(dr, -20, 2, 0.01, 0.2, makeup=1)
        bass = eq(x["bass"], ("low", 85, 3), ("peak", 800, 2.5, 1.0))
        keys = eq(x["keys"], ("low", 180, -3), ("high", 7000, 1))
        lead = chorus(eq(x["lead"], ("low", 300, -3)), 5.5 / 2, 0.0006, 0.004, 0.35)
        t = np.arange(n) / SR
        lead *= (1 - 0.22 * (0.5 + 0.5 * np.sin(2 * np.pi * 5.2 * t)))[:, None]
        dry = dr * 0.9 + bass + keys * 0.9 + lead
        wet = reverb(dr * 0.25 + keys * 0.5 + lead * 0.6 + bass * 0.08, 1.5, seed, bright=0.9, size=1.2)
        return master(dry + 0.2 * wet, -16, glue=(-24, 1.6), air=1.5)
    if genre == "ambient":
        pad = chorus(x["pad"], 0.18, 0.004, 0.015, 0.6)
        lead = pingpong(x["lead"], beat * 0.75, 0.5, 0.45, 2800)
        bass = x["bass"] * 0.75
        pad = eq(pad, ("high", 5000, 3))
        wet = reverb(pad * 0.7 + lead * 0.9 + x["fx"] * 0.5, 6.5, seed, predelay=0.04, bright=0.9, size=1.6)
        mix = 0.6 * pad + 0.7 * lead + 0.6 * bass + x["fx"] + 0.55 * wet
        return master(mix, -18, glue=(-26, 1.5), air=1.0, low=0)
    # cinematic
    dr = compress(eq(x["drums"], ("low", 80, 2)), -14, 3, 0.005, 0.2, makeup=2)
    strings = chorus(eq(x["pad"] + x["lead"], ("peak", 2500, -2, 0.8)), 0.35, 0.002, 0.01, 0.35)
    brass = eq(x["keys"], ("peak", 1200, 1.5, 0.8))
    low = eq(x["bass"], ("low", 60, 2))
    wet = reverb(strings * 0.7 + brass * 0.5 + dr * 0.35 + x["fx"] * 0.4, 3.2, seed, predelay=0.03, size=1.5)
    mix = dr + strings * 0.8 + brass * 0.8 + low * 0.8 + x["fx"] * 0.8 + 0.4 * wet
    return master(mix, -14, glue=(-20, 2.2), air=1.5)
