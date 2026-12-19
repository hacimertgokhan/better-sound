import argparse
import os
import tempfile
from pathlib import Path
from scipy.io.wavfile import write
from .engine import SR, render
from .train import CAT, rank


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
    app.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", nargs="?", choices=CAT)
    parser.add_argument("--search", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semitones", type=float, default=0)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--wet", type=float, default=0.16)
    args = vars(parser.parse_args())
    prompt = args.pop("search")
    if args["preset"]:
        print(generate(**args))
    else:
        for row in search(prompt):
            print(row)
