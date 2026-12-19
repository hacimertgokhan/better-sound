# Acoustic model card

The v0.3 model uses 1,449 decoded and deduplicated CC0 reference clips from 18 collections listed in the [source ledger](https://github.com/Mcamento8/open-game-sfx-index/blob/34bbe8b525b5ceff3804915ea745532af11f6055/ATTRIBUTION.md). The original files stay outside the repository and release packages.

## Method

For each example, trim quiet margins and estimate ten frequency bands over sixteen time windows. Fit a regularized conditional mean for log duration and the normalized band amplitudes. The global prior uses every clip. Families require at least three examples. The fitted model retains 154 aggregate profiles. No waveforms, source phases or individual training features are distributed.

At render time, the engine excites ten filters and detuned resonators with seeded noise and oscillators. Twelve style transformations change duration, resonance and brightness. The 1,848 combinations share 154 learned profiles. A separate bank of 15 hand-designed synth recipes handles pitched music and other cues.

## Refit locally

Install with `python -m pip install -e '.[training]'`. Prepare a private directory with one subfolder per pack and normalized names such as `footstep-snow-001.ogg`. Use lowercase hyphenated, numbered stems. The trainer groups matching stems across packs. Run `python better_sound/fit.py /path/to/private-data`, then rebuild previews with `python build_gallery.py`.

The statistics capture broad timbre and dynamics. They do not preserve exact pitches, speech, melodies or spatial detail. Some closely related families can sound similar. Automated checks verify signal integrity and repeatability. They do not measure listener preference or perceptual realism.
