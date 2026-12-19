# Acoustic model card

The training set includes 1,449 decoded, deduplicated CC0 references from 18 collections in the [source ledger](https://github.com/Mcamento8/open-game-sfx-index/blob/34bbe8b525b5ceff3804915ea745532af11f6055/ATTRIBUTION.md). Original files stay outside the repository and release packages.

## Synthesis

The duration model estimates regularized log durations using the entire corpus as a prior. The acoustic model pools families with at least three takes. Two analysis windows (2,048 and 384 samples at 48 kHz) resolve low resonances and high-frequency attacks. Each of the 154 families retains a pooled magnitude envelope at 176 frequencies and 96 time positions. Neither phases nor individual recordings are saved. The initial ten-band estimates remain in profiles.json for backwards compatibility.

Each render excites the envelope with fresh seeded noise. Short impulses simulate contact, with additional spectral contrast for ringing surfaces. The direct source is centred before panning and stereo room reflections. Twelve transformations control timing, spectral balance and resonance. Rain and thunder use independent procedural generators. These are statistical and procedural models. They cannot reconstruct dialogue, detailed melodies or the exact motion of a real object.

## Refit locally

Install with `python -m pip install -e '.[training]'`. Prepare private audio folders, one per pack, with lowercase numbered names such as `footstep-snow-001.ogg`. Matching stems are grouped across packs. Run both trainers on the same dataset.

```sh
python better_sound/fit.py /path/to/private-data
python -m better_sound.acoustics /path/to/private-data
python build_gallery.py
python test_sound.py
```

## Reference check

A development check compared five seeds (0–4) in the natural style against each family's mean normalized log spectrum. Welch power was summed in 24 logarithmic bands from 60 Hz to 15 kHz, with a −60 dB floor. Mean absolute band error fell from 14.40 dB to 4.75 dB across snow, wood and concrete footsteps, heavy metal and wood impacts, light glass impacts, cloth, closing doors, creaks and small metal. This compares training references, not held-out sounds. It measures timbre only. Audition motion, timing and realism separately.
