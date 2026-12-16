"""Fit the two models and score the training people out of fold. Writes src/ringsleep/model.json and bench/results_train.json."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import HERE, core, minute_truth, score, summarise, train_nights, window

data = train_nights()
KEYS = sorted({(d, r["person"]) for d, r in data})
CUTS = np.round(np.arange(0.2, 0.91, 0.02), 2)


def arrays(r):
    s, e = window(r)
    sig = core.night_signals(r["minutes"], r["hr"], s, e)
    return sig, minute_truth(r)


prep = [(d, r, *arrays(r)) for d, r in data]


def matrix(sig, names, idx):
    return np.array([[sig[f][i] for f in names] for i in idx], float)


def build(kind):
    """Per night: X, y and the minute indices used for fitting."""
    out = []
    for d, r, sig, truth in prep:
        rec = np.array(sig["recorded"])
        if kind == "sleep":
            idx = np.where((truth >= 0) & rec)[0]
            out.append((matrix(sig, core.WAKE_FEATURES, idx), truth[idx] > 0, idx))
        else:
            sl = np.where(truth > 0)[0]
            core.add_elapsed(sig, int(sl[0]), int(sl[-1]) + 1)
            idx = np.where((truth > 0) & rec)[0]
            out.append((matrix(sig, core.DEEP_FEATURES, idx), truth[idx] == 3, idx))
    return out


def fit(sets, use, names):
    """Both datasets carry the same total weight."""
    X = np.vstack([sets[i][0] for i in use])
    y = np.concatenate([sets[i][1] for i in use])
    n = {d: sum(len(sets[i][1]) for i in use if prep[i][0] == d) for d in ("walch", "bidsleep")}
    w = np.concatenate([np.full(len(sets[i][1]), len(y) / 2 / n[prep[i][0]]) for i in use])
    m, s = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(max_iter=5000, C=1.0).fit((X - m) / s, y, sample_weight=w)
    r6 = lambda a: [round(float(x), 6) for x in a]
    return dict(features=names, mean=r6(m), scale=r6(s), coef=r6(lr.coef_[0]), intercept=round(float(lr.intercept_[0]), 6))


def run(i, model):
    _, r, _, _ = prep[i]
    n = core.score_window(r["minutes"], r["hr"], *window(r), model)
    return n["stages"] if n else ["out"] * ((window(r)[1] - window(r)[0]) // 60)


def by_dataset(rows):
    return {d: [(p, m) for dd, p, m in rows if dd == d] for d in ("walch", "bidsleep")}


if __name__ == "__main__":
    S, D = build("sleep"), build("deep")
    folds = {}
    for k in KEYS:
        use = [i for i, (d, r, *_) in enumerate(prep) if (d, r["person"]) != k]
        folds[k] = dict(sleep=fit(S, use, core.WAKE_FEATURES), deep=fit(D, use, core.DEEP_FEATURES))
    held = [folds[(d, r["person"])] for d, r, *_ in prep]

    def oof(cut_s, cut_d):
        rows = []
        for i, f in enumerate(held):
            m = dict(sleep={**f["sleep"], "threshold": cut_s}, deep={**f["deep"], "threshold": cut_d})
            rows.append((prep[i][0], prep[i][1]["person"], score(prep[i][1], run(i, m))))
        return {d: summarise(v, n=50) for d, v in by_dataset(rows).items()}, rows

    grid = {float(c): np.mean([v["tst_abs_error"][0] for v in oof(float(c), 0.5)[0].values()]) for c in CUTS}
    cut = min(grid, key=grid.get)
    grid_d = {float(c): np.mean([v["deep_kappa"][0] for v in oof(cut, float(c))[0].values()]) for c in np.round(np.arange(0.1, 0.61, 0.04), 2)}
    cut_d = max(grid_d, key=grid_d.get)
    rows = oof(cut, cut_d)[1]
    everyone = list(range(len(prep)))
    model = dict(sleep={**fit(S, everyone, core.WAKE_FEATURES), "threshold": cut}, deep={**fit(D, everyone, core.DEEP_FEATURES), "threshold": cut_d},
                 trained_on="Walch 2019 (31 people) and BIDSleep (31 people), both ODC-By 1.0")
    (HERE.parent / "src/ringsleep/model.json").write_text(json.dumps(model, indent=1))
    res = dict(thresholds=dict(sleep=cut, deep=cut_d), tst_error_by_threshold={k: round(v, 2) for k, v in grid.items()},
               leave_one_person_out={d: summarise(v) for d, v in by_dataset(rows).items()})
    full = {r["person"] for d, r, sig, _ in prep if np.mean(sig["recorded"]) >= 0.5}
    res["leave_one_person_out"]["walch_reliable_nights"] = summarise([(p, m) for d, p, m in rows if d == "walch" and p in full])
    (HERE / "results_train.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
