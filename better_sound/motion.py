"""Straight-line motion and procedural transport sounds."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import butter, sosfilt
from .engine import SR

C = 343.0
SOUNDS = {
    "traffic/motor": "car engine exhaust",
    "traffic/road": "car tire wet asphalt spray",
    "rail/wheels": "train carriage wheel track joint",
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

    if key in ("traffic/motor", "air/propeller"):
        prop = key == "air/propeller"
        freq = (74 if prop else 93) * (
            1 + 0.006 * fluctuation(4) + 0.02 * np.sin(2 * np.pi * 0.31 * t)
        )
        phase = np.cumsum(freq * 2 * np.pi / SR)
        x = np.zeros(n)
        for h in range(1, 23):
            x += (
                np.sin(h * phase + rng.uniform(0, 6.28))
                * h ** (-0.91 if prop else 0.77)
                * (0.65 + 0.35 * np.cos(h * 2.1))
            )
        x += 0.32 * np.sin(0.5 * phase) + 0.1 * np.sin(1.5 * phase)
        if prop:
            blade = (0.52 + 0.48 * np.cos(phase)) ** 4
            x += (
                texture(65, 850) * (0.35 + blade * 1.45)
                + 0.21 * texture(900, 4800) * blade
            )
        else:
            x = np.tanh(1.2 * x) + 0.33 * texture(60, 360) + 0.105 * texture(420, 1750)
        x *= 1 + 0.09 * fluctuation(15)
    elif key == "traffic/road":
        x = (
            0.68 * texture(55, 325)
            + texture(430, 1460)
            + 0.78 * texture(1540, 7800)
            + 0.28 * texture(8000, 15000)
        )
        x *= 1 + 0.13 * fluctuation(19) + 0.09 * fluctuation(3)
    elif key == "rail/wheels":
        x = 0.17 * texture(48, 290) + 0.055 * texture(450, 2700)
        for at in np.arange(0.12, t[-1], 0.64):
            for delta in (0, 0.115):
                i = round((at + delta) * SR)
                if i >= n:
                    continue
                u = t[: min(n - i, SR // 3)]
                strike = rng.normal(size=len(u)) * np.exp(-u * 230)
                for f, tau, gain in [
                    (87, 0.076, 1),
                    (247, 0.045, 0.7),
                    (641, 0.07, 0.26),
                    (1842, 0.044, 0.18),
                    (3260, 0.035, 0.07),
                ]:
                    strike += gain * np.sin(2 * np.pi * f * u) * np.exp(-u / tau)
                x[i : i + len(u)] += strike * rng.uniform(0.48, 0.86)
        x += 0.036 * texture(2450, 3050) * np.maximum(0, fluctuation(1.2))
    else:
        x = np.zeros(n)
        for f in [246.9, 311.1, 369.99, 466.16]:
            phase = 2 * np.pi * f * np.cumsum(1 + 0.0018 * fluctuation(7)) / SR
            for h in range(1, 9):
                x += np.sin(h * phase + rng.uniform(0, 6.28)) * np.exp(-h * 0.37)
        x += 0.22 * texture(350, 2700)
    return np.column_stack((x, x))
