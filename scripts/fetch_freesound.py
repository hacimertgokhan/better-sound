"""Download CC0-only Freesound previews to extend the training set.

Usage:
  FREESOUND_TOKEN=... python scripts/fetch_freesound.py families.txt /path/to/prepared

families.txt holds one family per line: "<family>|<search query>", e.g.
  whoosh-cinematic|cinematic whoosh
  braam|braam trailer
  sub-drop|sub drop
Only sounds whose license is exactly Creative Commons 0 are fetched. Each
file lands in <dest>/freesound/<family>-<nnn>.mp3 and a ledger row with the
sound ID, author and URL is appended to <dest>/freesound/LEDGER.tsv, so
provenance can be listed in TRAINING.md. Get an API token at
https://freesound.org/apiv2/apply. Respect Freesound's API terms: keep the
audio local and publish only aggregate model parameters.
"""

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://freesound.org/apiv2/search/text/"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "better-sound-trainer"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(spec, dest, per_family=40):
    token = os.environ["FREESOUND_TOKEN"]
    out = dest / "freesound"
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "LEDGER.tsv"
    seen = set()
    if ledger.exists():
        seen = {line.split("\t")[1] for line in ledger.read_text().splitlines()}
    for line in spec.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        family, query = (s.strip() for s in line.split("|", 1))
        params = dict(
            query=query,
            filter='license:"Creative Commons 0" duration:[0.1 TO 30]',
            fields="id,name,license,username,url,previews",
            page_size=min(150, per_family),
            sort="rating_desc",
            token=token,
        )
        data = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
        count = len(list(out.glob(family + "-*.mp3")))
        for s in data["results"]:
            if str(s["id"]) in seen or "publicdomain/zero" not in s["license"]:
                continue
            count += 1
            path = out / f"{family}-{count:03}.mp3"
            path.write_bytes(get(s["previews"]["preview-hq-mp3"]))
            with ledger.open("a") as f:
                f.write(f"{family}\t{s['id']}\t{s['username']}\t{s['url']}\tCC0-1.0\n")
            seen.add(str(s["id"]))
            time.sleep(0.3)
        print(family, count, "files")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
