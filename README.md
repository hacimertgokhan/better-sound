<div align="center">

![Better Sound](brand/banner.svg)

**Describe a sound. Direct the mix. Render a WAV.**

[![Release](https://img.shields.io/github/v/release/hacimertgokhan/better-sound?style=flat-square&color=87e3ac)](https://github.com/hacimertgokhan/better-sound/releases/latest)
[![Tests](https://github.com/hacimertgokhan/better-sound/actions/workflows/package.yml/badge.svg)](https://github.com/hacimertgokhan/better-sound/actions/workflows/package.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square)](pyproject.toml)
[![Code](https://img.shields.io/badge/Code-Apache%202.0-87e3ac?style=flat-square)](LICENSE)

[Install](#install) · [Create](#create) · [MCP](#mcp) · [Releases](https://github.com/hacimertgokhan/better-sound/releases) · [Packages](https://github.com/hacimertgokhan/better-sound/pkgs/container/better-sound) · [Contribute](#contribute)

</div>

**[Listen to the previews →](https://hacimertgokhan.github.io/better-sound/)**

> “Make a three-second ice spell. Start with a quiet glass shimmer, sweep from left to right, then land a deep hit at 1.8 seconds. Keep the tail short.”

Use **Codex, Claude Code or OpenCode** to turn a brief into an editable timeline. Ask for another take, move one hit, or change the perspective while keeping the rest of the mix intact.

| Source library | Layer editor | Output |
| --- | --- | --- |
| 154 learned sound families × 12 styles, 15 synth recipes, weather, seven transport generators and seven music genres | Up to 96 events with timing, pitch, gain, pan, filtering, envelopes and reverse playback | 48 kHz stereo PCM WAV, 16-bit, up to 30 seconds per cue and 10 minutes per music bed |

## Install

With [uv](https://docs.astral.sh/uv/) installed, run these commands in your terminal. Restart your agent after installation.

```sh
uv tool install --python 3.12 https://github.com/hacimertgokhan/better-sound/releases/download/v0.7.0/better_sound-0.7.0-py3-none-any.whl
better-sound --install-skill all
```

Prefer a single client? Replace `all` with `codex`, `claude` or `opencode`. The installer updates unchanged v0.3–v0.5.1 skill instructions and skips customized copies. The shared install uses the Codex and Claude locations, which OpenCode also discovers.

| Client | Start a request | Single-client skill location |
| --- | --- | --- |
| [Codex](https://developers.openai.com/codex/skills/) | `$better-sound` followed by your brief | `~/.agents/skills/better-sound` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `/better-sound` followed by your brief | `~/.claude/skills/better-sound` |
| [OpenCode](https://opencode.ai/docs/skills/) | Ask it to use the `better-sound` skill | `~/.config/opencode/skills/better-sound` |

## Create

Give your agent a material, movement, duration and sync point. Use your own language. Ask it to save the JSON score alongside the WAV so you can refine the same arrangement.

**Working without an agent?** Find a source with `better-sound --browse "footstep snow"`. Save this as `cue.json` and run `better-sound --compose cue.json`.

```json
{
  "seconds": 1.2,
  "room": 0.12,
  "layers": [
    {"source": "cloth/soft", "db": -13, "pan": -0.2},
    {"source": "footstep-snow/natural", "at": 0.08, "pitch": -2}
  ]
}
```

The CLI prints a new local path. Set `BETTER_SOUND_DIR` to choose an output directory. Each export peaks near −2 dBFS. Match perceived loudness in your final mix.

[Layer parameters](better_sound/skill/SKILL.md) · [Editable scores](scores/) · [How synthesis works](TRAINING.md)

### Direct a moving source

Ask for a vehicle to pass from left to right at 21 m/s, four metres away, crossing at 3.2 seconds. The agent can use this layer in a score of eight seconds.

```json
{"source":"traffic/motor","motion":{"speed_mps":21,"distance_m":4,"closest_s":3.2}}
```

Negative speed reverses travel. The closest time is relative to the layer start. Moving layers use a mono emitter, relative propagation delay, Doppler shift, distance attenuation and approximate interaural timing and filtering. Final peak normalization preserves relative levels inside a mix. Allow a lead-in for distant sources. This is a straight path in stereo, with no elevation or obstruction model.

For vehicles, separate the moving sound from contact with a fixed surface. Use `rail/wheels` for continuous rolling and place `rail/joint` at each axle crossing. Use `traffic/road` for tires and trigger `traffic/spray` twice at a puddle, separated by wheelbase divided by speed. In 0.5.1 the rolling layer no longer repeats impact sounds automatically.

Try [passing traffic](scores/asphalt.json), [a train at a station](scores/platform.json) or [twin propellers](scores/overhead.json). All three scores synthesize audio locally.

## Music beds

Ask for a backing track by genre, length and mood: “Two minutes of dark trap at 140 BPM in F minor” or “a ten-minute lo-fi loop for a stream”. Each bed is arranged into intro, verse, hook, break and outro sections, or into whole bars when you ask for a seamless loop.

```sh
better-sound --music phonk --seconds 90
better-sound --music jazz --seconds 300 --bpm 132 --key Bb --seed 4
better-sound --music lofi --seconds 60 --loop
```

| Genre | Character |
| --- | --- |
| `trap` | Half-time snare, rolling hi-hats, sliding 808, bell melody |
| `phonk` | Distorted 808, cowbell riff, fast hats, saturated mix |
| `boombap` | Rap beat with dusty swung drums, upright bass and keys (alias `rap`, `hiphop`) |
| `lofi` | Swung soft drums, jazzy electric piano, vinyl crackle |
| `jazz` | Ride swing, walking bass, rootless piano comping |
| `ambient` | Evolving pads and sparse piano for background beds (alias `background`) |
| `cinematic` | Pulsing ostinato, low brass swells, risers and hits (alias `trailer`) |

Trap and phonk use 808-style synthesis. Lo-fi, boom bap, jazz, ambient and cinematic beds are played by modelled instruments: Karplus-Strong upright bass and guitar, a modal piano with hammer and soundboard, an FM electric piano, a vibraphone, membrane drums, inharmonic cymbals and band-limited string and brass ensembles. Chords are voice-led, melodies are developed from short motifs, drums swing with humanised timing, and every bed is mixed per bus and mastered to a loudness target. Beds are generated from these rules and models. No recordings, samples or melodies from existing songs are used, and there are no vocals. Change the seed for another take with the same settings.

## MCP

The skill can use the CLI directly. For native tool calls, launch `better-sound-mcp` over stdio. Use an absolute executable path if your client has a different PATH.

```json
{"mcpServers":{"better-sound":{"command":"better-sound-mcp","args":[]}}}
```

For OpenCode use `{"mcp":{"better-sound":{"type":"local","command":["better-sound-mcp"]}}}`. For Codex run `codex mcp add better-sound -- better-sound-mcp`.

| Tool | Purpose |
| --- | --- |
| `browse` | Find source IDs using English keywords, limit and offset |
| `compose` | Mix a timed score to a new local WAV |
| `search` | Rank synth presets using a small trained English classifier |
| `generate` | Render one synth preset with pitch, speed, seed and room controls |
| `music` | Render a backing track by genre, length, tempo, key, seed and loop |

Rendering runs locally without an API key. Your agent handles language interpretation and may require its own network connection. The engine generates fresh waveforms from aggregate acoustic parameters, noise and oscillators. No training recordings ship with the package. It cannot clone voices or guarantee an exact recording of an absent source.

## Releases and packages

[Download the latest release](https://github.com/hacimertgokhan/better-sound/releases/latest) for the Python wheel, source distribution, skill ZIP and SHA-256 checksums. For a complete local listening room, extract the repository ZIP and open `index.html`.

The [GitHub container package](https://github.com/hacimertgokhan/better-sound/pkgs/container/better-sound) runs the MCP server. Mount a writable directory to retrieve renders. Paths returned inside Docker start with `/audio`.

```sh
mkdir -p renders
docker run --rm -i --user "$(id -u):$(id -g)" -v "$PWD/renders:/audio" ghcr.io/hacimertgokhan/better-sound:v0.7.0
```

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, audio provenance and testing. [Open an issue](https://github.com/hacimertgokhan/better-sound/issues) with a brief, score and expected behavior.

## License

The code, trained profiles and generated previews are released under [Apache-2.0](LICENSE). See the [training notes](TRAINING.md) for model limitations and training data provenance.
