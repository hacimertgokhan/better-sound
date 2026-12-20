# Contributing to better-sound

Start with a reproducible brief. Include the intended sound, duration, placement, client, operating system and the score or command. For bugs, include observed and expected behavior. Remove personal paths from logs.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python test_sound.py
```

## Submit a change

- Keep changes focused. Describe how to audition a new sound and what changed in the mix.
- Keep reference audio out of Git. Document the training source and license in TRAINING.md. Submit aggregate model parameters, scores and original synthesized previews only.
- For DSP changes, include a deterministic score. Check stereo, mono compatibility, headroom and tail length. Run `python build_gallery.py` and `python scripts/build_site.py` when changing previews and review the diff. The listening room in `site/` deploys to GitHub Pages on every push to main.
- For changes to the acoustic model, run `python scripts/evaluate.py` on the prepared data and report the table against the previous release. Add training audio only when it is CC0 or licensed for training.
- For music changes, render each genre with a fixed seed and describe what changed in the arrangement or mix.
- For changes to the synth catalog, rerun `python -m better_sound.train`. Keep evaluation prompts separate from training.
- Test the installed wheel and MCP tools when changing packaging. Open a pull request with test results, relevant sample links and any known limitations.

Contribute code and documentation under Apache-2.0. Keep third-party license notices intact.
