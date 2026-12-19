"""Fit a small ridge classifier on word and character features."""

from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).parent
ROWS = [line.split("|") for line in (ROOT / "catalog.txt").read_text().splitlines()]
CAT = {r[0]: r for r in ROWS}


def features(text):
    for word in re.findall("[a-z0-9]+", text.lower()):
        yield word
        for i in range(len(word) - 2):
            yield "#" + word[i : i + 3]


def matrix(texts, vocab):
    x = np.zeros((len(texts), len(vocab)))
    for i, text in enumerate(texts):
        for token in features(text):
            if token in vocab:
                x[i, vocab[token]] = 1 if token.startswith("#") else 2
    return x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))


def rank(prompt, count=3):
    with np.load(ROOT / "model.npz") as model:
        x = matrix([prompt], dict(zip(model["tokens"], range(len(model["tokens"])))))
        scores = (x @ model["weights"])[0]
    return [ROWS[i][0] for i in np.argsort(-scores)[:count] if scores[i] > 0]


if __name__ == "__main__":
    texts = [p for r in ROWS for p in r[3:-1]]
    tokens = sorted(set(t for p in texts for t in features(p)))
    x = matrix(texts, {t: i for i, t in enumerate(tokens)})
    y = np.repeat(np.eye(len(ROWS)), 4, axis=0)
    w = x.T @ np.linalg.solve(x @ x.T + 0.25 * np.eye(len(x)), y)
    np.savez_compressed(ROOT / "model.npz", tokens=tokens, weights=w)
    print("Held-out top 1:", sum(rank(r[-1])[0] == r[0] for r in ROWS), "/", len(ROWS))
