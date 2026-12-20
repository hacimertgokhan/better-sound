"""Write site/samples.json (titles, durations, waveform peaks) for the web player.

Run after build_gallery.py: python scripts/build_site.py
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.io.wavfile import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from better_sound.music import GENRES  # noqa: E402
from better_sound.train import CAT  # noqa: E402

SCENES = {
    "asphalt": ("Motion", "Passing cars on wet pavement", "Arabalar ıslak asfalttan geçiyor"),
    "platform": ("Motion", "Train passing a station", "İstasyondan geçen tren"),
    "overhead": ("Motion", "Twin propellers overhead", "Tepeden geçen çift pervane"),
    "afterglow": ("Layered", "96 BPM groove", "96 BPM groove"),
    "eclipse": ("Layered", "Cinematic reveal", "Sinematik açılış"),
    "frost": ("Layered", "Snow footsteps", "Karda ayak sesleri"),
    "plasma": ("Layered", "Energy blast", "Enerji patlaması"),
    "relic": ("Layered", "Treasure discovery", "Hazine bulma"),
    "vault": ("Layered", "Heavy door", "Ağır kapı"),
    "window": ("Layered", "Rain against glass and rolling thunder", "Cama vuran yağmur ve gök gürültüsü"),
}


def peaks(path, bars=96):
    rate, x = read(path)
    x = abs(x.astype(float)).max(1) / 32768
    return rate, len(x) / rate, [round(float(c.max()), 3) for c in np.array_split(x, bars)]


def main():
    rows = []
    for key, (group, en, tr) in SCENES.items():
        rows.append(dict(id=key, group=group, en=en, tr=tr))
    for key, row in CAT.items():
        rows.append(dict(id=key, group=row[1], en=row[3].capitalize(), tr=None))
    for g, text in GENRES.items():
        rows.append(dict(id="music-" + g, group="Music beds", en=text, tr=None, genre=g))
    for r in rows:
        path = ROOT / "samples" / (r["id"] + ".wav")
        _, seconds, p = peaks(path)
        r.update(file="samples/" + path.name, seconds=round(seconds, 2), peaks=p)
    out = ROOT / "site" / "samples.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    print(len(rows), "samples ->", out)


if __name__ == "__main__":
    main()
