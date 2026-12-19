# better-sound

Design stereo game effects, video transitions and musical cues from English prompts. A small trained classifier retrieves recipes. A procedural synthesizer renders them offline, with no samples, API keys or hosted inference.

**Listen** · Clone or download the repository and open [index.html](index.html) locally. The player shows actual waveform peaks and pauses the previous sound when you start another. Start with low playback volume.

| Game | Video | Music |
| --- | --- | --- |
| [Switch](samples/switch.wav) · UI tap | [Impact](samples/impact.wav) · trailer hit | [Kick](samples/kick.wav) · bass drum |
| [Loot](samples/loot.wav) · pickup | [Rise](samples/rise.wav) · build | [Snare](samples/snare.wav) · layered clap |
| [Shield](samples/shield.wav) · force field | [Pass](samples/pass.wav) · stereo whoosh | [Keys](samples/keys.wav) · electric piano |
| [Dash](samples/dash.wav) · movement | [Rewind](samples/rewind.wav) · tape glitch | [Cloud](samples/cloud.wav) · ambient pad |
| [Level](samples/level.wav) · victory | [Beacon](samples/beacon.wav) · logo | [Orbit](samples/orbit.wav) · four bars at 120 BPM |

## Quick start

Use Python 3.11 or later. These commands assume a POSIX shell.

```sh
git clone https://github.com/hacimertgokhan/better-sound.git
cd better-sound
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
better-sound --search "sparkling coin pickup"
better-sound loot --semitones 3 --speed 1.2 --wet 0.10
```

Run `better-sound` to list IDs. Files go to `./renders` or the folder in `BETTER_SOUND_DIR`. Each call writes a new 48 kHz, 16-bit stereo PCM WAV. Peaks are normalized to about −2 dBFS. Match perceived loudness in your mix.

## MCP over stdio

Replace the absolute paths below in your local MCP client configuration. On Windows use the executable in .venv/Scripts.

```json
{
  "mcpServers": {
    "better-sound": {
      "command": "/absolute/path/better-sound/.venv/bin/better-sound-mcp",
      "env": {"BETTER_SOUND_DIR": "/absolute/path/to/audio"}
    }
  }
}
```

1. Call `search` with an English `prompt` for up to three matches. An empty string lists the catalog.
2. Call `generate` with the chosen `preset` ID. The result is a path on the server machine. The client needs access to that filesystem.
3. For a short game cue, audition a dry version before adding reflections. For a scene cut, align the loudest part of Pass with the cut. Keep Orbit at speed 1 for 120 BPM.

Pitch shift (−12 to +12 semitones) affects tonal layers. Speed (0.5–2) changes timing. Wet (0–1) adds stereo reflections except on Orbit. Seed (nonnegative integer) controls noise, detuning and reflections where present. Defaults are 0, 1, 0.16 and 42 respectively.

## Training and development

```sh
python -m better_sound.train
python build_gallery.py
python test_sound.py
```

The final phrase in each [catalog row](better_sound/catalog.txt) is reserved for evaluation. The preceding four phrases train a ridge classifier on normalized word and character trigram features. The bundled model scored 15/15 top-1 on these closely related prompts. This is a small sanity check. Unfamiliar wording can produce irrelevant matches or no result. The classifier only selects existing recipes. Audio comes from [DSP code](better_sound/engine.py), with no neural audio model or external training corpus.

To add a sound, add a unique ID, category, duration and five phrases to the catalog, implement its layers in render(), then run all three commands above. Review changes on headphones, speakers and in mono before release.

## License

[Apache-2.0](LICENSE) covers the code, catalog, model and included original WAV previews.
