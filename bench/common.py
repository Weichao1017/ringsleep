import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from ringsleep import core  # noqa: E402

SPLIT = json.loads((HERE / "split.json").read_text())


def load(name):
    return pickle.load(open(HERE / "cache" / f"{name}.pkl", "rb"))


def train_nights():
    """[(dataset, night)] for the 31 + 31 training people."""
    keep = set(SPLIT["bidsleep_train"])
    return [("walch", r) for r in load("walch")] + [("bidsleep", r) for r in load("bidsleep") if r["person"] in keep]


def test_nights():
    keep = set(SPLIT["bidsleep_test"])
    return [("bidsleep", r) for r in load("bidsleep") if r["person"] in keep]


def window(r):
    s = int(r["start"] // 60 * 60)
    e = int(-(-(r["start"] + 30 * len(r["epochs"])) // 60) * 60)
    return s, e


def minute_truth(r):
    """Stage per window minute: the epoch whose middle falls in it (first one scored), -1 if none."""
    s, e = window(r)
    out = np.full((e - s) // 60, -1)
    for i, st in enumerate(r["epochs"]):
        m = int((r["start"] + 30 * i + 15 - s) // 60)
        if st >= 0 and out[m] < 0:
            out[m] = st
    return out


def epoch_labels(r, stages):
    """Predicted label for every 30-s epoch from per-minute stages of the window."""
    s, _ = window(r)
    return np.array([stages[int((r["start"] + 30 * i + 15 - s) // 60)] for i in range(len(r["epochs"]))])


def kappa(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    po = np.mean(y == p)
    pe = y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def score(r, stages):
    """Metrics of one night, inside the scored period."""
    ep = r["epochs"]
    lab = epoch_labels(r, stages)
    ok = ep >= 0
    y = ep[ok] > 0
    p = np.isin(lab[ok], ["light", "deep"])
    first = lambda v: int(np.argmax(v)) / 2 if v.any() else len(v) / 2
    last = lambda v: (len(v) - int(np.argmax(v[::-1]))) / 2 if v.any() else 0.0
    d = dict(kappa=kappa(y, p), wake_found=float(np.mean(~p[~y])) if (~y).any() else np.nan, sleep_found=float(np.mean(p[y])),
             tst_error=(p.sum() - y.sum()) / 2, tst_abs_error=abs(p.sum() - y.sum()) / 2,
             onset_abs_error=abs(first(p) - first(y)), awakening_abs_error=abs(last(p) - last(y)))
    both = ok.copy()
    both[ok] = y & p
    if both.sum() > 60:
        d["deep_kappa"] = kappa(ep[both] == 3, lab[both] == "deep")
    return d


def summarise(rows, seed=0, n=2000):
    """rows: [(person, metrics)] -> {metric: [mean, low, high]}; nights averaged per person, people resampled."""
    people = sorted({p for p, _ in rows})
    out = {}
    for m in ["kappa", "wake_found", "sleep_found", "tst_error", "tst_abs_error", "onset_abs_error", "awakening_abs_error", "deep_kappa"]:
        v = [[d[m] for p, d in rows if p == q and m in d and not np.isnan(d[m])] for q in people]
        v = np.array([np.mean(x) for x in v if x])
        if len(v):
            b = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
            out[m] = [round(float(x), 3) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]
    return {"people": len(people), "nights": len(rows), **out}
