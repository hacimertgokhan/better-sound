# Acoustic model card

The training set includes 1,449 decoded, deduplicated CC0 references from 18 collections in the [source ledger](https://github.com/Mcamento8/open-game-sfx-index/blob/34bbe8b525b5ceff3804915ea745532af11f6055/ATTRIBUTION.md). Original files stay outside the repository and release packages.

## Synthesis

The duration model estimates regularized log durations using the entire corpus as a prior. The ten-band estimates remain in profiles.json for backwards compatibility.

Since 0.6 every family is modelled as **sinusoidal partials plus a residual noise envelope**:

- Each take is analysed with a 2,048-sample window, zero-padded to 8,192 bins. Spectral peaks with at least 14 dB prominence become partials. Their share of the energy decides whether the take is tonal (at least 50 %) or shaped noise.
- For tonal takes, the residual envelope keeps the 25th percentile across neighbouring bins, so the partials are not counted twice. Noise-like takes keep the full two-resolution envelope (2,048 and 384 samples) at 176 frequencies and 96 time positions.
- Takes are clustered by envelope and partial content into up to four variants. Each variant pools at least two takes. Before pooling, takes are transposed to the variant's median pitch, so takes in different keys do not merge into a chord. The spread of pitch is kept and applied as random transposition.
- Pooled partials are stored as 24 continuous tracks over 160 time positions (5-cent frequency steps). Neither phases nor individual recordings are saved.

Each render chooses a variant, then drives the noise envelope with fresh seeded noise and the partials with phase-continuous oscillators. Both use the same random time warp and pitch jitter. Short impulses simulate contact, with additional spectral contrast for ringing surfaces. Rain, thunder, transport and music use independent procedural generators. These are statistical and procedural models. They cannot reconstruct dialogue, detailed melodies or the exact motion of a real object.

## Held-out evaluation

`scripts/evaluate.py` holds out every fourth take of each family with at least four takes (319 takes), refits on the rest and compares three renders per held-out take. The oracle row compares each held-out take with the real held-in takes of its family: the spread between real recordings. Values are mean absolute dB errors, lower is better.

| Model | 24 log bands | RMS envelope | Log-mel 64×48 | Spectral flatness |
| --- | --- | --- | --- | --- |
| Real takes (oracle) | 10.48 | 7.61 | 15.29 | 5.98 |
| 0.5 noise envelope | 10.14 | 6.11 | 15.51 | 8.98 |
| **0.6 partials + noise** | **10.00** | **5.76** | **14.72** | **6.84** |

Flatness measures the balance between tone and noise. The 0.5 model rendered every family as filtered noise, so coins, power-ups, interface tones and jingles sounded hissy. Band, envelope and mel errors reward averages, so they should be read with flatness and by listening. Remaining weak spots are soft heavy impacts and tightly tuned glass.

## Refit locally

Install with `python -m pip install -e '.[training]'`. Prepare private audio folders, one per pack, with lowercase numbered names such as `footstep-snow-001.ogg`. Matching stems are grouped across packs. `scripts/prepare_data.py` builds that layout from the source index.

```sh
git clone --depth 1 https://github.com/Mcamento8/open-game-sfx-index /path/to/index
python scripts/prepare_data.py /path/to/index/audio /path/to/prepared
python better_sound/fit.py /path/to/prepared
python -m better_sound.partials /path/to/prepared
python scripts/evaluate.py /path/to/prepared
python build_gallery.py
python test_sound.py
```

## Adding film and cinematic families

Training data must be CC0 or explicitly licensed for model training and redistribution of derived parameters. Do not train on audio ripped from YouTube, Spotify or other streaming services, Sonniss GDC bundles, or the Pixabay library. Their terms do not allow this use.

`scripts/fetch_freesound.py` downloads Creative Commons 0 previews only, with a Freesound API token, and writes a ledger of sound IDs and authors. `scripts/film_families.txt` lists 24 film families, including whooshes, braams, sub drops, risers, trailer hits, explosions, glass, fire, wind and footsteps. Fetch them into the prepared folder, then refit as above. List the ledger in this file before publishing a model trained on it.

## Music

Music beds are rule-based and contain no learned parameters. Trap and phonk use 808-style oscillators and noise. Lo-fi, boom bap, jazz, ambient and cinematic (`better_sound/band.py`) use physical and FM instrument models. The bass and guitar are Karplus-Strong strings. The piano has inharmonic partials, three detuned strings per note, two-stage decay, a hammer and a soundboard. The electric piano is FM, and the drums are membrane modes with inharmonic cymbals. Chords are voiced for the shortest movement, melodies develop two-bar motifs and snap strong beats to chord tones, and jazz bass walks toward the next root. Each bus is EQ'd and compressed. Reverb uses generated stereo impulse responses with frequency-dependent decay. Masters are normalised by an ITU-R BS.1770 loudness estimate (−12 to −18 LUFS by genre) and peak-limited to −1 dBFS.
