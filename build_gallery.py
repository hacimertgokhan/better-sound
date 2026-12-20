"""Regenerate default previews and the local browser player."""

from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from better_sound import CAT, SR, render
from better_sound.music import GENRES, song

Path("samples").mkdir(exist_ok=True)
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>better-sound / Listening room</title>
<style>
body{background:#111416;color:#faf7ee;font:16px system-ui;margin:5vw auto;padding:0 5%;max-width:1040px}
h1{font-size:clamp(44px,8vw,96px);letter-spacing:-.07em;margin:12px 0}
header,p,small{color:#afbaba}header,h2,a{font:600 14px monospace;letter-spacing:.08em}
h2,a{color:#afff96}h2{margin-top:48px;text-transform:uppercase}
article{display:grid;grid-template-columns:1fr 18% 34% 48px;align-items:center;gap:18px;padding:18px 0;border-top:1px solid #353938}
strong{font-size:21px}small{display:block;margin-top:5px}
audio,svg{width:100%}audio{height:38px}svg{fill:#7eb09f}
article:has(audio.playing) svg{fill:#afff96}
@media(max-width:760px){article{grid-template-columns:1fr 60px}svg{max-height:40px}}
</style>
<header>BS / 06 &nbsp; · &nbsp; SOUND LIBRARY</header>
<h1>Better Sound</h1><p>10 layered cues + 15 synth previews + 7 music beds &nbsp; / &nbsp; 48 kHz stereo &nbsp; / &nbsp; Apache 2.0</p>
"""
last = ""
import json
from better_sound.studio import mix, Layer

scores = {
    p.stem: json.loads(p.read_text()) for p in sorted(Path("scores").glob("*.json"))
}
titles = {
    "asphalt": "Passing cars on wet pavement",
    "platform": "Train passing a station",
    "overhead": "Twin propellers overhead",
    "afterglow": "96 BPM groove",
    "eclipse": "Cinematic reveal",
    "frost": "Snow footsteps",
    "plasma": "Energy blast",
    "relic": "Treasure discovery",
    "vault": "Heavy door",
    "window": "Rain against glass and rolling thunder",
}
rows = {
    k: [
        k,
        "Motion" if k in ("asphalt", "platform", "overhead") else "Layered cues",
        scores[k]["seconds"],
        title,
    ]
    for k, title in titles.items()
}
for i, (key, row) in enumerate((rows | CAT).items(), 1):
    if last != row[1]:
        last = row[1]
        html += f"<h2>{last}</h2>"
    path = f"samples/{key}.wav"
    if key in scores:
        spec = scores[key]
        x = mix([Layer(**l) for l in spec["layers"]], spec["seconds"], spec["room"], 42)
    else:
        x = render(key)
    write(path, SR, x)
    bars = ""
    for j, chunk in enumerate(np.array_split(x, 60)):
        h = max(2, round(abs(chunk).max() / 26028 * 40))
        bars += f'<rect x="{j * 3}" y="{20 - h / 2}" width="2" height="{h}"/>'
    html += f"""<article><div><strong>{i:02} &nbsp; {key.title()}</strong>
    <small>{row[3]} · {row[2]}s</small></div><svg viewBox="0 0 180 40">{bars}</svg>
    <audio controls preload="metadata" aria-label="{key}" src="{path}"></audio>
    <a download href="{path}">WAV</a></article>"""
MUSIC = {g: [f"music-{g}", "Music beds", 12, GENRES[g]] for g in GENRES}
html += "<h2>Music beds</h2>"
for j, (g, row) in enumerate(MUSIC.items(), i + 1):
    path = f"samples/{row[0]}.wav"
    x, _ = song(g, row[2], seed=7)
    write(path, SR, x)
    bars = ""
    for k, chunk in enumerate(np.array_split(x, 60)):
        h = max(2, round(abs(chunk).max() / 29200 * 40))
        bars += f'<rect x="{k * 3}" y="{20 - h / 2}" width="2" height="{h}"/>'
    html += f"""<article><div><strong>{j:02} &nbsp; {g.title()}</strong>
    <small>{row[3]} · {row[2]}s excerpt</small></div><svg viewBox="0 0 180 40">{bars}</svg>
    <audio controls preload="metadata" aria-label="{g}" src="{path}"></audio>
    <a download href="{path}">WAV</a></article>"""
html += """<script>
const clips = [...document.querySelectorAll('audio')];
for(const clip of clips){
 clip.onplay=()=>{for(const other of clips)if(other!==clip)other.pause();clip.classList.add('playing')};
 clip.onpause=()=>clip.classList.remove('playing');
}
</script></html>"""
Path("index.html").write_text(html)
