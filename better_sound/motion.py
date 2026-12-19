"""Straight-line motion and procedural transport sounds."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import butter, sosfilt
from .engine import SR

C = 343.0
SOUNDS = {
    "traffic/motor": "car engine exhaust",
    "traffic/road": "car tire wet asphalt spray",
    "rail/wheels": "train carriage continuous rolling rail",
    "rail/joint": "train axle rail joint clack",
    "traffic/spray": "tire puddle water splash",
    "rail/whistle": "train horn",
    "air/propeller": "airplane aircraft propeller engine",
}


class Motion(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    speed_mps: float = Field(
        ge=-100,
        le=100,
        description="Signed lateral speed. Positive moves left to right.",
    )
    distance_m: float = Field(
        ge=0.5, le=500, description="Closest distance to the listener in metres."
    )
    closest_s: float = Field(
        ge=0, le=30, description="Time of closest approach relative to the layer onset."
    )


def travel(x, motion):
    """Render in listener time. Subtract the common delay at closest approach."""
    t = np.arange(len(x)) / SR
    v = motion.speed_mps
    d = motion.distance_m
    offset = (t - motion.closest_s) * v
    r = np.hypot(offset, d)
    # Solve arrival = emission + (range - minimum range) / c.
    receive = t + (r - d) / C
    emission = np.interp(t, receive, t, left=-1)
    # Source-time onset protection also covers propagation-delayed arrivals.
    entrance = np.clip(emission / 0.006, 0, 1)
    side = (emission - motion.closest_s) * v
    radius = np.hypot(side, d)
    az = side / radius
    mono = x.mean(axis=1)
    # Limit upper bandwidth at the maximum approaching playback rate.
    mono = sosfilt(butter(4, 19800 * (1 - abs(v) / C), fs=SR, output="sos"), mono)
    detail = mono - sosfilt(butter(1, 1850, fs=SR, output="sos"), mono)
    air = 1 - np.exp(-radius * 0.009)
    result = np.empty_like(x, dtype=float)
    for ch, sign in enumerate((-1, 1)):
        # 17.5 cm ear spacing and a high-frequency head shadow.
        at = emission + sign * az * 0.0875 / C
        y = np.interp(at, t, mono, left=0, right=0)
        high = np.interp(at, t, detail, left=0, right=0)
        shadow = np.maximum(0, -sign * az) * 0.57
        result[:, ch] = (
            entrance
            * (y - high * (air + (1 - air) * shadow))
            * np.sqrt(1 + 0.65 * sign * az)
            / np.maximum(1, radius)
        )
    return result


def transport(key, n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR

    def texture(lo, hi):
        return sosfilt(
            butter(2, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=n),
        ) * np.sqrt(SR / (hi - lo) / 2)

    def fluctuation(rate):
        return np.interp(
            t,
            np.arange(int(t[-1] * rate) + 2) / rate,
            rng.normal(size=int(t[-1] * rate) + 2),
        )

    if key == "traffic/motor":
        # Combustion pulses through two exhaust resonances, under road noise.
        hz = rng.uniform(65, 81) * (1 + 0.004 * fluctuation(9) + 0.019 * fluctuation(1))
        phase = np.cumsum(hz / SR)
        fire = np.flatnonzero(np.diff(np.floor(phase)) > 0)
        impulses = np.zeros(n)
        impulses[fire] = rng.uniform(0.76, 1.15, len(fire)) * np.resize(
            [1, 0.88, 0.93, 0.8], len(fire)
        )
        body = sosfilt(
            butter(2, [48, 230], fs=SR, btype="bandpass", output="sos"), impulses
        )
        x = np.tanh(96 * body) + 0.36 * texture(40, 175) + 0.13 * texture(270, 940)
        x *= 1 + 0.08 * fluctuation(3)
    elif key == "air/propeller":
        freq = 74 * (1 + 0.006 * fluctuation(4) + 0.02 * np.sin(2 * np.pi * 0.31 * t))
        phase = np.cumsum(freq * 2 * np.pi / SR)
        x = np.zeros(n)
        for h in range(1, 23):
            x += (
                np.sin(h * phase + rng.uniform(0, 6.28))
                * h ** (-0.91)
                * (0.65 + 0.35 * np.cos(h * 2.1))
            )
        x += 0.32 * np.sin(0.5 * phase) + 0.1 * np.sin(1.5 * phase)
        blade = (0.52 + 0.48 * np.cos(phase)) ** 4
        x += (
            texture(65, 850) * (0.35 + blade * 1.45) + 0.21 * texture(900, 4800) * blade
        )
        x *= 1 + 0.09 * fluctuation(15)
    elif key == "traffic/road":
        tread = texture(510, 1260) * (0.9 + 0.08 * fluctuation(25))
        water = (texture(1800, 4900) + 0.35 * texture(5200, 11800)) * (
            0.58 + 0.12 * fluctuation(31)
        )
        x = (tread + water + 0.55 * texture(55, 310)) * (1 + 0.10 * fluctuation(6))
    elif key == "traffic/spray":
        # The patch of water stays at the curb as each wheel crosses it.
        x = 0.65 * texture(115, 590) + texture(880, 3900) + 0.52 * texture(3800, 12600)
        x *= (
            (1 - np.exp(-t / 0.012))
            * np.exp(-t / 0.085)
            * (1 + 0.22 * fluctuation(105))
        )
        for at in rng.exponential(0.104, 235):
            i = round(SR * at)
            if i >= n:
                continue
            u = t[: min(860, n - i)]
            f = rng.uniform(1250, 6900)
            x[i : i + len(u)] += (
                rng.uniform(0.05, 0.54)
                * np.exp(-u / 0.0028)
                * np.sin(2 * np.pi * f * u * (1 + 6 * u))
            )
    elif key == "rail/wheels":
        # Continuous rolling noise. Rail joint impacts are sequenced separately.
        x = (
            texture(41, 156)
            + 0.53 * texture(175, 650)
            + 0.38 * texture(740, 2150)
            + 0.15 * texture(2400, 6200)
        )
        x *= 1 + 0.09 * fluctuation(12) + 0.08 * fluctuation(4)
        rub = np.maximum(0, fluctuation(2))
        x += 0.13 * texture(1720, 1830) * rub + 0.12 * texture(3290, 3440) * rub
    elif key == "rail/joint":
        x = texture(80, 540) * np.exp(-t / 0.029) + 0.46 * texture(730, 6700) * np.exp(
            -t / 0.009
        )
        for f, tau, g in [
            (81, 0.094, 0.92),
            (163, 0.049, 0.77),
            (414, 0.061, 0.5),
            (892, 0.048, 0.36),
            (1989, 0.087, 0.18),
            (3221, 0.051, 0.08),
        ]:
            x += (
                g
                * np.exp(-t / tau)
                * np.sin(2 * np.pi * f * rng.uniform(0.986, 1.014) * t)
            )
        x += 0.28 * np.roll(x, round(0.018 * SR))
    elif key == "rail/whistle":
        # Two slightly unstable air horns with independent pressure build-up.
        x = 0.24 * texture(260, 2000)
        for f in (348, 433):
            drift = 1 - 0.04 * np.exp(-t / 0.055) + 0.0014 * fluctuation(12)
            phase = 2 * np.pi * f * np.cumsum(drift) / SR
            for h in range(1, 8):
                x += np.sin(h * phase + rng.uniform(0, 6.28)) * np.exp(-h * 0.44)
    else:
        raise ValueError("Unknown transport source")
    return np.column_stack((x, x))
