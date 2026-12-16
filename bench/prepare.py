"""Convert the two public datasets to the coarse ring format.

    python bench/prepare.py walch    DIR_WITH_labels_motion_heart_rate
    python bench/prepare.py bidsleep DIR_WITH_BidslabXX_FOLDERS

Writes bench/cache/{walch,bidsleep}.pkl: [{person, night, start, minutes, hr, epochs}], epochs = 30-s reference stages
(0 wake, 1-3 NREM, 5 REM, -1 not scored).
"""
import glob
import os
import pickle
import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "cache"


def per_minute(t, xyz):
    dev = np.abs(np.sqrt((xyz ** 2).sum(1)) - 1.0) * 1000
    m = np.floor(t / 60).astype(np.int64)
    u, idx, cnt = np.unique(m, return_index=True, return_counts=True)
    ok = cnt >= 0.5 * np.median(cnt)
    val = np.rint(np.add.reduceat(dev, idx) / cnt).astype(int)
    return {int(a) * 60: int(v) for a, v in zip(u[ok], val[ok])}


def every_5_min(t, v):
    out = []
    for g in range(int(np.ceil((t[0] - 150) / 300) * 300), int(t[-1]) + 151, 300):
        j = int(np.searchsorted(t, g))
        near = [i for i in (j - 1, j) if 0 <= i < len(t) and abs(t[i] - g) <= 150]
        if near:
            out.append((g, float(v[min(near, key=lambda i: abs(t[i] - g))])))
    return out


def crop(d, hr, lo, hi):
    return {t: a for t, a in d.items() if lo - 60 < t < hi}, [(t, v) for t, v in hr if lo - 600 <= t <= hi + 600]


def walch_one(arg):
    root, sid = arg
    lab = np.loadtxt(f"{root}/labels/{sid}_labeled_sleep.txt")
    mo = np.loadtxt(f"{root}/motion/{sid}_acceleration.txt")
    hr = np.loadtxt(f"{root}/heart_rate/{sid}_heartrate.txt", delimiter=",")
    mo, hr = mo[np.argsort(mo[:, 0])], hr[np.argsort(hr[:, 0])]
    n = int(lab[-1, 0] // 30) + 1
    ep = np.full(n, -1)
    for t, s in lab:
        if t >= 0:
            ep[int(t // 30)] = 3 if s == 4 else int(s)
    minutes, h = crop(per_minute(mo[:, 0], mo[:, 1:4]), every_5_min(hr[:, 0], hr[:, 1]), 0, n * 30)
    return dict(person=sid, night=1, start=0.0, minutes=minutes, hr=h, epochs=ep)


def bidsleep_one(folder):
    import scipy.io as sio
    person, night = folder.rstrip("/").split("/")[-2:]
    m = sio.loadmat(f"{folder}/labels.mat", squeeze_me=True)
    rs = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%b-%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%m/%d/%Y %H:%M:%S"):
        try:
            rs = datetime.strptime(str(m["recStart"]).strip()[:20], fmt).replace(tzinfo=ZoneInfo("America/New_York")).timestamp()
            break
        except ValueError:
            pass
    raw = np.asarray(m["expert_label"]).astype(int).ravel()      # 0 wake 1-3 NREM 4 REM 5 unscored
    ep = np.select([raw == 5, raw == 4], [-1, 5], raw)
    end = rs + 30 * len(ep)
    mo = pd.read_csv(f"{folder}/motion.csv", dtype=float).to_numpy()
    hr = pd.read_csv(f"{folder}/hr.csv", header=None, dtype=float).to_numpy()
    mo, hr = mo[np.isfinite(mo).all(1)], hr[np.isfinite(hr).all(1)]
    mo, hr = mo[np.argsort(mo[:, 0])], hr[np.argsort(hr[:, 0])]
    d0 = (min(mo[0, 0], hr[0, 0]) - rs) / 60
    d1 = (max(mo[-1, 0], hr[-1, 0]) - end) / 60
    shift = next((h for h in range(-6, 7) if h and abs(d0 - 60 * h) <= 5 and abs(d1 - 60 * h) <= 5), 0)
    minutes, h = crop(per_minute(mo[:, 0] - 3600 * shift, mo[:, 1:4]), every_5_min(hr[:, 0] - 3600 * shift, hr[:, 1]), rs, end)
    mids = [int((rs + 30 * i + 15) // 60 * 60) for i in range(len(ep)) if ep[i] >= 0]
    slots = np.arange(np.floor(rs / 300) * 300, end, 300)
    have = {int(t) for t, _ in h}
    cover = min(np.mean([t in minutes for t in mids]), np.mean([int(s) in have for s in slots])) if mids else 0
    return dict(person=person, night=int(night), start=rs, minutes=minutes, hr=h, epochs=ep, cover=float(cover), shift_h=shift)


if __name__ == "__main__":
    which, root = sys.argv[1], sys.argv[2]
    CACHE.mkdir(exist_ok=True)
    with Pool(min(6, os.cpu_count())) as pool:
        if which == "walch":
            ids = sorted(os.path.basename(p).split("_")[0] for p in glob.glob(f"{root}/labels/*_labeled_sleep.txt"))
            rows = pool.map(walch_one, [(root, s) for s in ids], chunksize=1)
        else:
            rows = pool.map(bidsleep_one, sorted(os.path.dirname(p) for p in glob.glob(f"{root}/Bidslab*/*/labels.mat")), chunksize=1)
            dropped = [f"{r['person']}/{r['night']}" for r in rows if r["cover"] < 0.8]
            print("dropped for coverage:", dropped, "shifted:", [f"{r['person']}/{r['night']}" for r in rows if r["shift_h"]])
            rows = [r for r in rows if r["cover"] >= 0.8]
    pickle.dump(rows, open(CACHE / f"{which}.pkl", "wb"))
    print(which, len(rows), "nights", len({r["person"] for r in rows}), "people")
