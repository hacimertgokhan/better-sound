"""Procedural backing tracks: arrangement, harmony, drum programming and mixing.

Everything is synthesized from oscillators and seeded noise. No recordings,
samples or melodies from existing songs are used. Each genre is a set of
rules: tempo range, scale, chord progressions, drum grids and instruments.
"""

import numpy as np
from scipy.signal import butter, sosfilt, oaconvolve
from .engine import SR
from . import band

GENRES = {
    "trap": "Dark trap beat: half-time snare, rolling hi-hats, sliding 808, bell melody",
    "phonk": "Drift phonk: distorted 808, cowbell riff, fast hats, heavy saturation",
    "boombap": "Boom bap rap beat: dusty swung drums, upright bass, sampled-style keys",
    "lofi": "Lo-fi hip hop: swung soft drums, jazzy electric piano, vinyl crackle",
    "jazz": "Small jazz combo: ride cymbal swing, walking bass, piano comping",
    "ambient": "Ambient background: evolving pads, sparse piano, long reverb, no drums",
    "cinematic": "Cinematic underscore: pulsing ostinato, low brass swells, string pads, hits",
}
ALIASES = {
    "rap": "boombap", "hiphop": "boombap", "hip-hop": "boombap", "boom-bap": "boombap",
    "lo-fi": "lofi", "chill": "lofi", "chillhop": "lofi", "drill": "trap",
    "background": "ambient", "backsound": "ambient", "fon": "ambient",
    "film": "cinematic", "trailer": "cinematic", "epic": "cinematic",
}
TEMPO = {
    "trap": (130, 150), "phonk": (128, 150), "boombap": (84, 96), "lofi": (70, 88),
    "jazz": (110, 160), "ambient": (60, 76), "cinematic": (90, 120),
}
SWING = {"boombap": 0.2, "lofi": 0.28, "jazz": 0.33}
NOTE = {n: i for i, n in enumerate("C C# D D# E F F# G G# A A# B".split())}
NOTE |= {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10}
MINOR = [0, 2, 3, 5, 7, 8, 10]
DORIAN = [0, 2, 3, 5, 7, 9, 10]
MAJOR = [0, 2, 4, 5, 7, 9, 11]
HARMONIC = [0, 2, 3, 5, 7, 8, 11]


def hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi, float) - 69) / 12)


# ---------------------------------------------------------------- instruments


def _t(seconds):
    return np.arange(max(1, int(seconds * SR))) / SR


def _env(t, attack, decay):
    return -np.expm1(-t / max(attack, 1e-4)) * np.exp(-t / decay)


def _bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, min(hi, SR * 0.45)], "bandpass", fs=SR, output="sos"), x)


def _lp(x, cut, order=2):
    return sosfilt(butter(order, min(cut, SR * 0.45), fs=SR, output="sos"), x)


def _hp(x, cut, order=2):
    return sosfilt(butter(order, cut, "highpass", fs=SR, output="sos"), x)


def _additive(f, t, partials, phase=0.0):
    out = np.zeros_like(t)
    for k, amp, decay in partials:
        if f * k < SR * 0.45:
            out += amp * np.sin(2 * np.pi * f * k * t + phase * k) * np.exp(-t / decay)
    return out


def kick(rng, punch=1.0, length=0.45, tone=48):
    t = _t(length)
    f = tone + 110 * punch * np.exp(-t / 0.028)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t, 0.0008, 0.16 * length / 0.45 + 0.05)
    click = _hp(rng.standard_normal(len(t)), 2500) * np.exp(-t / 0.003) * 0.25
    return np.tanh(1.6 * (x + click))


def bass808(rng, f, length, glide_from=None, drive=2.0, decay=0.9):
    t = _t(length)
    if glide_from is not None:
        f = f + (glide_from - f) * np.exp(-t / 0.045)
    else:
        f = f * (1 + 0.6 * np.exp(-t / 0.012))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t, 0.002, decay)
    x = np.tanh(drive * x) / np.tanh(drive)
    tail = np.minimum(1, (length - t) / 0.02)
    return _lp(x, 1800) * tail


def snare(rng, tone=190, body=0.12, length=0.3):
    t = _t(length)
    shell = np.sin(2 * np.pi * (tone + 40 * np.exp(-t / 0.01)) * t) * np.exp(-t / 0.05)
    wires = _bp(rng.standard_normal(len(t)), 1200, 11000) * np.exp(-t / body)
    return 0.55 * shell + 0.6 * wires


def clap(rng, length=0.35):
    t = _t(length)
    n = _bp(rng.standard_normal(len(t)), 900, 7000)
    e = sum(np.exp(-np.maximum(t - d, 0) / 0.006) * (t >= d) for d in (0, 0.011, 0.022))
    e = e + 0.8 * (t >= 0.03) * np.exp(-np.maximum(t - 0.03, 0) / 0.11)
    return n * e


def hat(rng, open_=False, tone=8000):
    t = _t(0.45 if open_ else 0.08)
    metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (205.3, 304.4, 369.6, 522.7, 540, 800))
    x = _hp(0.5 * metal / 6 + rng.standard_normal(len(t)) * 0.7, tone, 4)
    return x * np.exp(-t / (0.16 if open_ else 0.018))


def ride(rng, bell=0.3):
    t = _t(1.6)
    partials = [(1, 1, 0.9), (1.47, 0.6, 0.7), (2.09, 0.5, 0.6), (2.56, 0.4, 0.5), (3.2, 0.3, 0.4)]
    ping = _additive(620 * rng.uniform(0.99, 1.01), t, partials)
    wash = _hp(rng.standard_normal(len(t)), 5000) * np.exp(-t / 0.5)
    return (bell * _hp(ping, 2500) * np.exp(-t / 0.35) + 0.5 * wash) * _env(t, 0.0005, 1.2)


def brush(rng, length=0.25):
    t = _t(length)
    return _bp(rng.standard_normal(len(t)), 2000, 9000) * np.sin(np.pi * t / length) ** 2


def cowbell(rng, f=800, length=0.35):
    t = _t(length)
    sq = lambda g: sum(np.sin(2 * np.pi * g * k * t) / k for k in (1, 3, 5, 7) if g * k < SR * 0.45)
    x = _bp(sq(f) + 0.8 * sq(f * 1.481), 500, 6000)
    return x * (0.6 * np.exp(-t / 0.03) + 0.4 * np.exp(-t / 0.18))


def epiano(rng, freqs, length, bright=1.0):
    t = _t(length + 0.6)
    out = np.zeros_like(t)
    for f in np.atleast_1d(freqs):
        tine = [(1, 1, 1.6), (2, 0.35 * bright, 0.5), (3, 0.12 * bright, 0.3), (7.1, 0.08 * bright, 0.04)]
        x = _additive(f * rng.uniform(0.998, 1.002), t, tine, rng.uniform(0, 6))
        out += x * (1 + 0.12 * np.sin(2 * np.pi * 4.6 * t))
    rel = np.clip((length + 0.6 - t) / 0.6, 0, 1) * np.where(t > length, np.exp(-(t - length) / 0.12), 1)
    return out * rel * _env(t, 0.002, 3) / max(1, len(np.atleast_1d(freqs))) ** 0.5


def piano(rng, freqs, length, velocity=1.0):
    t = _t(length + 1.0)
    out = np.zeros_like(t)
    for f in np.atleast_1d(freqs):
        b = 0.0004
        parts = [(k * np.sqrt(1 + b * k * k), 0.9 / k**1.1 * velocity ** (k / 4), 2.2 / k**0.7) for k in range(1, 9)]
        out += _additive(f, t, parts, rng.uniform(0, 6))
    rel = np.where(t > length, np.exp(-(t - length) / 0.25), 1)
    return out * rel * _env(t, 0.003, 4) / max(1, len(np.atleast_1d(freqs))) ** 0.5


def saw_stack(rng, freqs, length, attack=0.4, release=0.8, cutoff=2500, detune=0.12, voices=3):
    t = _t(length + release)
    out = np.zeros_like(t)
    for f in np.atleast_1d(freqs):
        for v in range(voices):
            g = f * 2 ** ((v - (voices - 1) / 2) * detune / 12)
            ph = rng.uniform(0, 6)
            n = int(min(24, SR * 0.4 / g))
            out += sum(np.sin(2 * np.pi * g * k * t + ph * k) / k for k in range(1, n + 1))
    env = np.minimum(1, t / attack) * np.where(t > length, np.exp(-(t - length) / (release / 3)), 1)
    return _lp(out * env, cutoff) / (voices * max(1, len(np.atleast_1d(freqs)))) ** 0.5


def upright(rng, f, length):
    t = _t(length + 0.15)
    parts = [(1, 1, 0.8), (2, 0.5, 0.45), (3, 0.25, 0.25), (4, 0.12, 0.15)]
    x = _additive(f, t, parts) + 0.15 * _bp(rng.standard_normal(len(t)), 80, 900) * np.exp(-t / 0.02)
    return _lp(x, 1500) * np.where(t > length, np.exp(-(t - length) / 0.04), 1) * _env(t, 0.004, 1.2)


def pluck(rng, f, length, bright=4000):
    t = _t(length + 0.3)
    parts = [(k, 1 / k, 0.6 / k**0.5) for k in range(1, 10)]
    return _lp(_additive(f, t, parts), bright) * _env(t, 0.001, 0.5) * np.where(t > length, np.exp(-(t - length) / 0.08), 1)


def bell_lead(rng, f, length):
    t = _t(length + 0.8)
    parts = [(1, 1, 1.2), (2.0, 0.4, 0.6), (2.76, 0.3, 0.35), (5.4, 0.15, 0.12)]
    return _additive(f, t, parts) * _env(t, 0.001, 0.9)


def crackle(rng, seconds):
    n = int(seconds * SR)
    x = np.zeros(n)
    pops = rng.integers(0, n, int(seconds * 9))
    x[pops] = rng.normal(0, 1, len(pops)) * rng.random(len(pops)) ** 3
    x = _bp(x, 900, 9000) * 3 + 0.02 * _bp(rng.standard_normal(n), 300, 6000)
    return x


def riser(rng, length):
    t = _t(length)
    x = _bp(rng.standard_normal(len(t)), 400, 9000) * (t / length) ** 2.5
    return x


def impact(rng):
    t = _t(3.0)
    boom = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-t / 0.08)) / SR) * _env(t, 0.002, 0.9)
    crack = _bp(rng.standard_normal(len(t)), 200, 6000) * np.exp(-t / 0.12)
    return np.tanh(1.5 * boom + 0.6 * crack)


# ---------------------------------------------------------------- arrangement


class Bus:
    def __init__(self, n):
        self.x = np.zeros((n, 2))

    def add(self, sig, at, gain=1.0, pan=0.0):
        i = int(round(at * SR))
        if i >= len(self.x) or i < 0:
            return
        sig = np.asarray(sig)[: len(self.x) - i]
        g = gain * np.sqrt([1 - pan, 1 + pan]) / np.sqrt(2) * np.sqrt(2)
        self.x[i : i + len(sig)] += sig[:, None] * g / np.sqrt(2)


def _reverb(x, rng, seconds=1.8, tone=6000, predelay=0.02):
    t = _t(seconds)
    out = np.zeros_like(x)
    for ch in range(2):
        ir = _lp(rng.standard_normal(len(t)), tone) * np.exp(-6.9 * t / seconds)
        ir = np.r_[np.zeros(int(predelay * SR)), ir]
        ir /= np.linalg.norm(ir)
        out[:, ch] = oaconvolve(x[:, ch], ir)[: len(x)]
    return out


def _sections(bars, genre, loop):
    """Per-bar flags: intensity 0 (intro/outro), 1 (verse), 2 (hook), -1 (break)."""
    if loop:
        return [1 if (b // 8) % 2 == 0 else 2 for b in range(bars)]
    plan = []
    intro = 4 if bars >= 24 else 2 if bars >= 8 else 0
    outro = 4 if bars >= 32 else 2 if bars >= 12 else 0
    body = bars - intro - outro
    cycle = [1] * 8 + [2] * 8 + ([1] * 8 + [-1] * 4 + [2] * 8 if genre not in ("ambient",) else [])
    while len(plan) < body:
        plan += cycle
    return [0] * intro + plan[:body] + [0] * outro


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _progression(genre, rng):
    if genre in ("jazz",):
        return _pick(rng, [
            [(2, "m7"), (5, "7"), (1, "maj7"), (6, "7")],
            [(1, "maj7"), (6, "m7"), (2, "m7"), (5, "7")],
            [(4, "maj7"), (3, "m7"), (2, "m7"), (5, "7")],
        ])
    if genre in ("lofi", "boombap"):
        return _pick(rng, [
            [(4, "maj7"), (3, "m7"), (2, "m7"), (1, "maj7")],
            [(2, "m9"), (5, "9"), (1, "maj9"), (6, "m7")],
            [(2, "m7"), (5, "7"), (3, "m7"), (6, "m7")],
        ])
    if genre == "ambient":
        return _pick(rng, [[(1, "add9"), (6, "maj7"), (4, "add9"), (5, "sus2")], [(1, "maj7"), (4, "add9"), (6, "m7"), (5, "sus4")]])
    if genre == "cinematic":
        return _pick(rng, [[(1, "m"), (6, "maj"), (3, "maj"), (7, "maj")], [(1, "m"), (4, "m"), (6, "maj"), (5, "maj")]])
    return _pick(rng, [[(1, "m"), (6, "maj"), (3, "maj"), (7, "maj")], [(1, "m"), (1, "m"), (6, "maj"), (5, "m")], [(1, "m"), (4, "m"), (6, "maj"), (5, "maj")]])


QUALITY = {
    "m": [0, 3, 7], "maj": [0, 4, 7], "m7": [0, 3, 7, 10], "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11], "m9": [0, 3, 7, 10, 14], "9": [0, 4, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14], "add9": [0, 4, 7, 14], "sus2": [0, 2, 7], "sus4": [0, 5, 7],
}


def _chord(root, degree, quality, scale):
    r = root + scale[(degree - 1) % 7] + 12 * ((degree - 1) // 7)
    return r, [r + i for i in QUALITY[quality]]


def song(genre="lofi", seconds=60.0, bpm=None, key=None, seed=1, loop=False):
    """Return int16 stereo audio and a description of the arrangement."""
    genre = ALIASES.get(genre.lower().strip(), genre.lower().strip())
    if genre not in GENRES:
        raise ValueError("Genre must be one of: " + ", ".join(GENRES))
    if not 5 <= seconds <= 600:
        raise ValueError("Use 5–600 seconds")
    rng = np.random.default_rng(seed)
    lo, hi = TEMPO[genre]
    bpm = float(bpm or rng.integers(lo, hi + 1))
    if not 40 <= bpm <= 220:
        raise ValueError("Use 40–220 BPM")
    names = list(NOTE)
    key = key or rng.choice(["C", "D", "Eb", "E", "F", "G", "A", "Bb", "C#", "F#"])
    tonic = key.rstrip("m")
    if tonic not in NOTE:
        raise ValueError("Key must be a note name such as C, F# or Bbm")
    scale = {"jazz": MAJOR, "lofi": MAJOR, "boombap": DORIAN, "ambient": MAJOR}.get(genre, MINOR)
    if key.endswith("m") and scale is MAJOR:
        scale = DORIAN
    root = 36 + NOTE[tonic]
    beat = 60 / bpm
    bar = 4 * beat
    bars = max(2, int(round(seconds / bar))) if loop else max(2, int(np.ceil(seconds / bar)))
    total = bars * bar if loop else seconds
    n = int(round(total * SR)) + (0 if loop else int(3 * SR))
    plan = _sections(bars, genre, loop)
    prog = _progression(genre, rng)
    swing = SWING.get(genre, 0.0)
    if genre in band.GENRES:
        mixed, labels = band.render(genre, bpm, NOTE[tonic], bars, n, seed, loop, seconds)
        if loop:
            end = int(round(total * SR))
            tail = mixed[end:]
            mixed = mixed[:end].copy()
            mixed[: len(tail)] += tail[:end]
            mixed = band.limit(mixed, 0.89)
        else:
            end = int(seconds * SR)
            mixed = mixed[:end].copy()
            fade_in = int(min(0.02, total / 10) * SR)
            mixed[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
            fade = min(int(4 * SR), end // 6)
            mixed[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 1.5
        audio = np.round(np.clip(mixed, -0.891, 0.891) * 32767).astype("<i2")
        minor = genre in ("boombap", "cinematic") or key.endswith("m")
        info = dict(genre=genre, bpm=round(bpm, 2), key=tonic + ("m" if minor else ""), bars=bars,
                    seconds=round(len(audio) / SR, 3), loop=loop, progression=labels, seed=seed)
        return audio, info

    drums, bass, music, fx = Bus(n), Bus(n), Bus(n), Bus(n)
    kicks = []

    def step(b, s, div=16):
        """Onset time of step s (of div per bar) in bar b, with swing on off-steps."""
        unit = bar / div
        t = b * bar + s * unit
        if swing and div in (8, 16) and s % 2 == 1:
            t += swing * unit
        return t

    # Precomputed one-shots with small per-hit variation.
    K = [kick(rng, punch=1.2 if genre in ("trap", "phonk") else 0.8, tone=44 if genre in ("trap", "phonk") else 52) for _ in range(3)]
    SN = [snare(rng, tone=rng.uniform(170, 230)) for _ in range(3)]
    CL = [clap(rng) for _ in range(3)]
    HH = [hat(rng, tone=rng.uniform(7000, 9500)) for _ in range(4)]
    OH = hat(rng, True)
    RD = [ride(rng) for _ in range(3)]
    pick = lambda xs: xs[rng.integers(len(xs))]

    melody_cells = [rng.choice(len(scale), 8) for _ in range(2)]
    for b, level in enumerate(plan):
        r, chord = _chord(root, *prog[b % len(prog)], scale)
        t0 = b * bar
        drums_on = level >= 1 or (level == 0 and genre in ("jazz",) and b > 0)
        if genre in ("trap", "phonk"):
            if drums_on:
                kick_steps = [0, 10] if b % 2 == 0 else [0, 7, 11]
                if genre == "phonk":
                    kick_steps = [0, 6, 10] if b % 2 == 0 else [0, 3, 10, 14]
                for s in kick_steps:
                    drums.add(pick(K), step(b, s), 0.9)
                    kicks.append(step(b, s))
                drums.add(pick(CL) if genre == "phonk" or level == 2 else pick(SN), step(b, 8), 0.7)
                if genre == "phonk":
                    drums.add(pick(CL), step(b, 4), 0.55)
                    drums.add(pick(CL), step(b, 12), 0.55)
            if level != 0 or b % 2:
                s = 0
                while s < 16:
                    roll = level == 2 and rng.random() < 0.18
                    div = rng.choice([3, 4]) if roll else 1
                    for k in range(div):
                        drums.add(pick(HH), step(b, s + k * (2 / div), 16), (0.32 if k else 0.4) * rng.uniform(0.7, 1), 0.25)
                    s += 2
            if level >= 1:
                notes = [(0, 0.55), (10, 0.25)] if b % 2 == 0 else [(0, 0.3), (7, 0.2), (11, 0.35)]
                prev = None
                for s, dur in notes:
                    f = hz(r - 12 if r - 12 >= 31 else r)
                    bass.add(bass808(rng, f, dur * bar, glide_from=prev if rng.random() < 0.3 else None, drive=4.0 if genre == "phonk" else 2.0), step(b, s), 0.85)
                    prev = f * rng.choice([1, 1.5, 2]) if rng.random() < 0.3 else None
            if level != -1 or genre == "trap":
                cell = melody_cells[(b // 4) % 2]
                for i, deg in enumerate(cell):
                    if genre == "trap" and i % 2 and rng.random() < 0.5:
                        continue
                    m = root + 36 + scale[deg % 7]
                    if genre == "phonk":
                        music.add(cowbell(rng, hz(m - 12)), step(b, i * 2), 0.42, 0.15 * (-1) ** i)
                    else:
                        music.add(bell_lead(rng, hz(m), beat / 2), step(b, i * 2), 0.22, 0.3 * (-1) ** i)
            if level != 0 or genre == "trap":
                music.add(saw_stack(rng, hz(np.array(chord) + 24), bar, attack=0.3, cutoff=1400, voices=2), t0, 0.12)
        elif genre in ("boombap", "lofi"):
            if drums_on:
                ks = [0, 7, 10] if genre == "boombap" else [0, 6, 9]
                for s in ks:
                    drums.add(pick(K), step(b, s), 0.85 if s == 0 else 0.7)
                    kicks.append(step(b, s))
                for s in (4, 12):
                    drums.add(pick(SN), step(b, s), 0.6 if genre == "boombap" else 0.42)
                for s in range(0, 16, 2):
                    drums.add(pick(HH), step(b, s), (0.3 if s % 4 == 0 else 0.2) * rng.uniform(0.7, 1), 0.2)
                if rng.random() < 0.3:
                    drums.add(OH, step(b, 14), 0.15, 0.2)
            if level != 0:
                bass.add(upright(rng, hz(r), beat * 1.5), step(b, 0), 0.7)
                bass.add(upright(rng, hz(r + (7 if rng.random() < 0.5 else 12)), beat), step(b, 10), 0.55)
            voicing = hz(np.array(chord) + 24)
            for s, dur in [(0, 1.5), (6, 0.5), (10, 1.2)] if genre == "boombap" else [(0, 2.2), (10, 1.2)]:
                music.add(epiano(rng, voicing, dur * beat, bright=0.6), step(b, s), 0.45 if level else 0.35)
            if level == 2 and genre == "lofi":
                cell = melody_cells[(b // 4) % 2]
                for i in (0, 3, 5):
                    music.add(pluck(rng, hz(root + 36 + scale[cell[i] % 7]), beat * 0.8, 2500), step(b, i * 2), 0.15, 0.25)
        elif genre == "jazz":
            if drums_on:
                for beat_i in range(4):
                    drums.add(pick(RD), step(b, beat_i * 4), 0.32, 0.35)
                    if beat_i in (1, 3):
                        drums.add(pick(RD), step(b, beat_i * 4 + 3, 16) + 0.33 * bar / 16, 0.2, 0.35)
                        drums.add(pick(HH), step(b, beat_i * 4), 0.18, -0.2)
                    drums.add(brush(rng), step(b, beat_i * 4), 0.05, -0.3)
                    if rng.random() < 0.12:
                        drums.add(pick(SN), step(b, beat_i * 4 + 2), 0.12, 0.1)
                if rng.random() < 0.25:
                    drums.add(pick(K), step(b, 0), 0.25)
            # Walking bass: root, chord tone, scale tone, chromatic approach.
            nr, _ = _chord(root, *prog[(b + 1) % len(prog)], scale)
            line = [r, r + rng.choice([3, 4, 7]), r + rng.choice([7, 5, 9]), nr + rng.choice([-1, 1])]
            for i, m in enumerate(line):
                bass.add(upright(rng, hz(m), beat * 0.95), b * bar + i * beat, 0.7)
            rootless = np.array(chord[1:]) + 24
            for s in _pick(rng, [[0, 6], [3, 10], [2, 7, 14], [6, 12]]):
                music.add(piano(rng, hz(rootless), beat * 0.6, 0.7), step(b, s), 0.35, 0.15)
            if level == 2:
                m = root + 36 + scale[rng.integers(7)]
                for i in range(0, 8, rng.choice([1, 2])):
                    if rng.random() < 0.7:
                        m = root + 36 + scale[(scale.index((m - root) % 12) + rng.choice([-1, 1, 2]) if (m - root) % 12 in scale else 0) % 7] + 12 * int(rng.random() < 0.1)
                        music.add(piano(rng, hz(m), beat * 0.45, 1.0), step(b, i * 2, 16), 0.28, -0.1)
        elif genre == "ambient":
            if b % 2 == 0:
                music.add(saw_stack(rng, hz(np.array(chord) + 24), 2 * bar, attack=1.8, release=2.5, cutoff=1800, voices=3), t0, 0.35)
                bass.add(saw_stack(rng, hz([r]), 2 * bar, attack=2, release=2, cutoff=300, voices=2), t0, 0.35)
            for _ in range(rng.integers(0, 3)):
                m = root + 36 + scale[rng.integers(7)] + 12 * rng.integers(0, 2)
                music.add(piano(rng, hz(m), beat, 0.5), t0 + rng.integers(0, 8) * beat / 2, 0.18, rng.uniform(-0.5, 0.5))
        elif genre == "cinematic":
            music.add(saw_stack(rng, hz(np.array(chord) + 12), bar, attack=0.9, release=1.5, cutoff=1600 + 700 * max(level, 0), voices=3), t0, 0.3)
            if level >= 1:
                for s in range(0, 16, 2 if level == 1 else 1):
                    m = r + 24 + (12 if s % 4 == 2 else 0)
                    music.add(pluck(rng, hz(m), bar / 16, 1800 + 600 * level), step(b, s), 0.16, 0.3 * (-1) ** s)
            if level == 2:
                drums.add(pick(K), step(b, 0), 0.8)
                kicks.append(step(b, 0))
                drums.add(pick(SN), step(b, 8), 0.45)
                if b % 4 == 0:
                    bass.add(saw_stack(rng, hz([r, r + 7]), bar * 1.5, attack=0.15, release=1.2, cutoff=700, voices=4), t0, 0.55)
            if b + 1 < len(plan) and plan[b + 1] == 2 and level != 2:
                fx.add(riser(rng, bar), t0, 0.25)
            if level == 2 and (b == 0 or plan[b - 1] != 2):
                fx.add(impact(rng), t0, 0.7)
            bass.add(saw_stack(rng, hz([r]), bar, attack=0.3, release=0.6, cutoff=250, voices=2), t0, 0.4)

    # Sidechain bass and music against the kick.
    if kicks and genre in ("trap", "phonk", "boombap", "lofi"):
        duck = np.ones(n)
        depth = {"trap": 0.45, "phonk": 0.55}.get(genre, 0.25)
        tk = np.sort(np.array(kicks))
        idx = (tk * SR).astype(int)
        g = np.zeros(n)
        g[idx[idx < n]] = 1
        shape = np.exp(-np.arange(int(0.18 * SR)) / (0.08 * SR))
        duck -= depth * np.minimum(1, oaconvolve(g, shape)[:n])
        music.x *= duck[:, None]
        if genre in ("boombap", "lofi"):
            bass.x *= (1 - 0.5 * (1 - duck))[:, None]

    space = {"ambient": (4.5, 0.55), "cinematic": (3.0, 0.4), "phonk": (2.0, 0.35), "jazz": (1.4, 0.2), "lofi": (1.6, 0.25), "boombap": (1.0, 0.12), "trap": (1.8, 0.25)}[genre]
    wet = _reverb(music.x + 0.4 * fx.x + 0.15 * drums.x, rng, space[0])
    mixed = drums.x + bass.x + music.x + fx.x + space[1] * wet
    if genre == "lofi":
        mixed = _lp(mixed.T, 9000).T
        c = crackle(rng, n / SR)
        mixed += 0.06 * np.column_stack([c, np.roll(c, 311)])
    if genre == "phonk":
        mixed = np.tanh(1.8 * mixed / max(abs(mixed).max(), 1e-9)) * 0.9
    mixed = _hp(mixed.T, 28).T
    # Gentle glue compression then a soft limiter to about -1 dBFS.
    rms = np.sqrt(oaconvolve((mixed**2).mean(1), np.ones(2400) / 2400)[:n] + 1e-9)
    ref = np.percentile(rms, 90)
    gain = np.minimum(1, (ref / np.maximum(rms, 1e-9)) ** 0.35)
    mixed *= gain[:, None]
    if loop:
        tail = mixed[int(total * SR) :]
        mixed = mixed[: int(total * SR)].copy()
        mixed[: len(tail)] += tail[: int(total * SR)]
    else:
        fade_in = min(0.02, total / 10)
        mixed[: int(fade_in * SR)] *= np.linspace(0, 1, int(fade_in * SR))[:, None]
        end = int(seconds * SR)
        mixed = mixed[:end]
        fade = min(int(4 * SR), end // 6)
        mixed[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 1.5
    peak = max(abs(mixed).max(), 1e-9)
    out = np.tanh(1.1 * mixed / peak) / np.tanh(1.1)
    audio = np.round(out * 29200).astype("<i2")
    info = dict(genre=genre, bpm=round(bpm, 2), key=tonic + ("m" if scale is not MAJOR else ""), bars=bars,
                seconds=round(len(audio) / SR, 3), loop=loop,
                progression=[f"{d}{q}" for d, q in prog], seed=seed)
    return audio, info
