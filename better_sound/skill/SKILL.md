---
name: better-sound
description: Create and revise local stereo WAV effects, game Foley, film and video transitions, layered soundscapes and instrumental music beds (trap, phonk, rap, lo-fi, jazz, ambient, cinematic) from natural language in any language. Use for sound design, background music and timed audio rendering, including Turkish requests such as ses efekti üret or fon müziği yap. Excludes voice cloning, vocals and copies of existing songs.
---

# Better Sound

Interpret the brief in the user's language. Translate source concepts to short English keywords. Identify the event, material, timing, perspective, mood and constraints. Preserve explicit timing. Choose sensible defaults for missing details and report them briefly.

Use the better-sound MCP tools if available. Otherwise use the installed better-sound CLI. If neither exists, point to https://github.com/hacimertgokhan/better-sound#install and provide an editable score when possible.

- Discover real IDs through browse or `better-sound --browse "footstep snow"`. Search one concept at a time. Try singular forms and fewer words if needed. search is only for the 15 synth presets.
- For moving sources use a layer's motion object, e.g. {"speed_mps":21,"distance_m":4,"closest_s":3.2}. Positive speed crosses left to right. Closest approach is relative to the layer start. Omit extra pan or pitch automation. Align traffic/motor and traffic/road for a car, stagger rail/wheels for carriages and use air/propeller for a flyby. Leave time for propagation delay.
- Place traffic/spray at a fixed puddle, twice per car with a spacing of wheelbase in metres divided by absolute speed in m/s. For trains, rail/wheels supplies continuous rolling. Add stationary rail/joint events at the track joint using each axle distance divided by absolute speed. Avoid overlapping free-running click loops.
- For natural scenes, begin with the natural style. Separate the contact, weight and release. Use a quiet room outdoors. For rain or distant thunder use weather/rain and weather/thunder, each ten seconds long.
- Arrange 1–96 layers. For a heavy door, try a latch, a quiet creak, a wood impact and a lower, delayed body. For steps, alternate takes, vary pitch slightly and pan subtly. For a distant event reduce cutoff and raise room. For music schedule beats at 60/BPM seconds. Avoid a clipped tail unless requested.
- For background music or beats use the music tool or `better-sound --music GENRE --seconds N`. Genres: trap, phonk, boombap (rap, hiphop), lofi, jazz, ambient (background), cinematic (trailer). Lengths are 5–600 seconds. Set bpm and key (e.g. F#m, Bb) when the user specifies them, loop for a seamless whole-bar loop, and another seed for a new take. Do not promise a copy of an existing song or artist; describe the result as an original instrumental in that style. To combine effects with a bed, render them separately and mix them in the user's editor.
- Call compose with the score or write JSON in the project and run `better-sound --compose cue.json`. The CLI prints a new file path. Set BETTER_SOUND_DIR to the desired destination. Keep the score to revise the same cue.
- Confirm the output exists and its duration matches. Return a playable file link and the score. If an exact source is missing, describe any approximation. Never claim you listened if you only inspected metadata.

Example score for a snow step with clothing movement

```json
{"seconds":1.2,"room":0.12,"seed":7,"layers":[
  {"source":"cloth/soft","db":-13,"pan":-0.2},
  {"source":"footstep-snow/natural","at":0.08,"pitch":-2}
]}
```

Seconds range from 0.05 to 30. Room is 0–1. Seed is a nonnegative integer. Each layer accepts source, at (seconds), db (relative −60 to +12), pitch (±24 semitones, changes playback duration), pan (−1 left to +1 right), reverse (boolean), cutoff (80–20000 Hz), length (optional trim), attack and release (seconds). Output is peak normalized. For longer scenes render sections and assemble in the user's editor.
