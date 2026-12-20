"""Link a downloaded CC0 index into the layout the trainers expect.

Usage: python scripts/prepare_data.py /path/to/open-game-sfx-index/audio /path/to/prepared

Each pack becomes a folder of symlinks with lowercase kebab-case stems, e.g.
footstep_snow_001.ogg -> footstep-snow-001.ogg and laserSmall3.ogg ->
laser-small-3.ogg. Byte-identical files are linked only once.
"""

import hashlib
import re
import sys
from pathlib import Path

AUDIO = {".wav", ".flac", ".ogg", ".mp3"}


def stem(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1-\2", name)
    name = re.sub(r"([A-Za-z])([0-9])", r"\1-\2", name)
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def main(src, dest):
    seen, count = set(), 0
    for f in sorted(src.rglob("*")):
        if f.suffix.lower() not in AUDIO or f.name.startswith("."):
            continue
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        pack = dest / f.relative_to(src).parts[0]
        pack.mkdir(parents=True, exist_ok=True)
        link = pack / (stem(f.stem) + f.suffix.lower())
        n = 2
        while link.exists() or link.is_symlink():
            link = pack / f"{stem(f.stem)}-x{n}{f.suffix.lower()}"
            n += 1
        link.symlink_to(f.resolve())
        count += 1
    print(count, "unique files")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
