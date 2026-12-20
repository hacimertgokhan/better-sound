import argparse
import json
from .studio import Layer, browse, mix
import os
import tempfile
from pathlib import Path
from scipy.io.wavfile import write
from .engine import SR, render
from .train import CAT, rank
from .music import GENRES, song


def search(prompt: str = "") -> list[dict]:
    """Find three presets by English description or list all with an empty prompt."""
    return [
        dict(id=k, category=CAT[k][1], seconds=float(CAT[k][2]), sound=CAT[k][3])
        for k in (rank(prompt) if prompt.strip() else CAT)
    ]


def generate(
    preset: str,
    seed: int = 42,
    semitones: float = 0,
    speed: float = 1,
    wet: float = 0.16,
) -> str:
    """Render a preset ID to a new local WAV. Pitch ±12, speed 0.5–2, wet 0–1."""
    if preset not in CAT:
        raise ValueError("Call search for valid preset IDs")
    audio = render(preset, seed, semitones, speed, wet)
    return save(preset, audio)


def music(
    genre: str = "lofi",
    seconds: float = 60,
    bpm: float | None = None,
    key: str | None = None,
    seed: int = 1,
    loop: bool = False,
) -> dict:
    """Render an original backing track to a new local WAV (5–600 seconds). Genres: trap, phonk, boombap (rap), lofi, jazz, ambient (background), cinematic. Optional bpm 40–220, key like F#m or Bb, seed for another take, loop for a seamless whole-bar loop. Returns the path and the arrangement."""
    audio, info = song(genre, seconds, bpm, key, seed, loop)
    return dict(path=save(info["genre"], audio), **info)


def save(preset, audio):
    folder = Path(os.getenv("BETTER_SOUND_DIR", "renders")).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=folder, prefix=preset + "-", suffix=".wav", delete=False
    ) as f:
        write(f, SR, audio)
        return f.name


def serve():
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("better-sound")
    app.tool()(search)
    app.tool()(generate)
    app.tool()(browse)
    app.tool()(compose)
    app.tool()(music)
    app.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", nargs="?", choices=CAT)
    parser.add_argument("--search", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semitones", type=float, default=0)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--wet", type=float, default=0.16)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--browse")
    group.add_argument("--compose", type=Path)
    group.add_argument("--music", metavar="GENRE", help=", ".join(GENRES))
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--key")
    parser.add_argument("--loop", action="store_true")
    group.add_argument(
        "--install-skill", choices=["all", "claude", "codex", "opencode"]
    )
    args = vars(parser.parse_args())
    extra = {k: args.pop(k) for k in ("seconds", "bpm", "key", "loop")}
    if genre := args.pop("music"):
        print(json.dumps(music(genre, seed=args["seed"], **extra), indent=2))
        return
    if client := args.pop("install_skill"):
        return install_skill(client)
    if (query := args.pop("browse")) is not None:
        print(json.dumps(browse(query), indent=2))
        return
    if path := args.pop("compose"):
        spec = json.loads(path.read_text(encoding="utf-8"))
        events = [Layer(**x) for x in spec.pop("layers")]
        print(compose(events, **spec))
        return
    prompt = args.pop("search")
    if args["preset"]:
        print(generate(**args))
    else:
        for row in search(prompt):
            print(row)


def compose(
    layers: list[Layer], seconds: float, room: float = 0.18, seed: int = 42
) -> str:
    """Mix 1–96 events to stereo WAV (0.05–30 seconds). Use browse IDs, at in seconds, db relative, pitch in semitones, pan ±1, cutoff Hz, room 0–1. Optional motion uses speed_mps, distance_m and closest_s. Returns local path."""
    return save("mix", mix(layers, seconds, room, seed))


def install_skill(client):
    import hashlib
    import shutil
    from importlib.resources import files

    roots = {
        "codex": ".agents/skills",
        "claude": ".claude/skills",
        "opencode": ".config/opencode/skills",
    }
    for key in ["codex", "claude"] if client == "all" else [client]:
        dest = Path.home() / roots[key] / "better-sound"
        if dest.exists():
            entry = dest / "SKILL.md"
            prior = {
                "e6890ca3674c08db1321170391fc48e5ac2bb923a8b8078f319b54c50a60ffe1",
                "5822ce6ca57af1456174e1360baa17f90b6fc3fc98eab16301472dc73a3eb4ab",
                "279ad3c6f82a60abf56182386bc09754b39b85b50374ad2db0f0cff0e141be89",
                "b9242497f31422e71756f749e1f5edfb54bd6d8238ff8516ce471c0b74d551df",
            }
            if (
                entry.is_file()
                and not dest.is_symlink()
                and not entry.is_symlink()
                and hashlib.sha256(entry.read_bytes()).hexdigest() in prior
            ):
                shutil.copyfile(
                    str(files("better_sound") / "skill" / "SKILL.md"), entry
                )
                print("Updated:", entry)
            else:
                print("Already present, skipped:", dest)
            continue
        shutil.copytree(str(files("better_sound") / "skill"), dest)
        print("Installed:", dest)
