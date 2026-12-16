"""Score the frozen model on the 16 test people, the baselines on every set, and a few stress tests. Writes bench/results_test.json."""
import json

import numpy as np

from common import HERE, core, minute_truth, score, summarise, test_nights, train_nights, window

MODEL = core.load_model()
CK = [106, 54, 58, 76, 230, 74, 67]      # Cole-Kripke 1992, minutes -4 .. +2


def ours(r, minutes=None, hr=None):
    n = core.score_window(minutes or r["minutes"], r["hr"] if hr is None else hr, *window(r), MODEL)
    return n["stages"] if n else ["out"] * ((window(r)[1] - window(r)[0]) // 60)


def cole_kripke(scale):
    def f(r):
        s, e = window(r)
        a = np.array([r["minutes"].get(t, 0) for t in range(s, e, 60)], float) * scale
        a = np.pad(np.minimum(a, 300), (4, 2))
        d = 0.001 * sum(w * a[i:len(a) - 6 + i] for i, w in enumerate(CK))
        return ["light" if x < 1 else "awake" for x in d]
    return f


def all_sleep(r):
    s, e = window(r)
    return ["light"] * ((e - s) // 60)


def table(nights, f):
    return summarise([(r["person"], score(r, f(r))) for _, r in nights])


def covered(r):
    s, e = window(r)
    return sum(s <= t < e for t in r["minutes"]) >= 0.5 * (e - s) / 60


if __name__ == "__main__":
    tr, te = train_nights(), test_nights()
    walch, bids = [x for x in tr if x[0] == "walch"], [x for x in tr if x[0] == "bidsleep"]
    scales = np.geomspace(0.02, 5, 40)
    err = [np.mean([table(g, cole_kripke(c))["tst_abs_error"][0] for g in (walch, bids)]) for c in scales]
    ck = cole_kripke(float(scales[int(np.argmin(err))]))
    base = {}
    for name, g in (("walch", walch), ("walch_covered", [x for x in walch if covered(x[1])]), ("bidsleep_train", bids), ("bidsleep_test", te)):
        base[name] = dict(cole_kripke=table(g, ck), all_sleep=table(g, all_sleep))

    diff = []
    for _, r in te:
        x, y = score(r, ours(r)), score(r, ck(r))
        diff.append((r["person"], {m: x[m] - y[m] for m in ("kappa", "tst_abs_error")}))

    def floor0(r):       # a ring that reports 0 when still
        m = np.median(list(r["minutes"].values()))
        return {t: max(0, round((a - m) / 2)) for t, a in r["minutes"].items()}

    def cut(r):          # one hour missing in the middle of the night
        s, e = window(r)
        a = s + int((e - s) * 0.4)
        return {t: v for t, v in r["minutes"].items() if not a <= t < a + 3600}, [(t, v) for t, v in r["hr"] if not a <= t < a + 3600]

    stress = {
        "as_is": lambda r: ours(r),
        "activity_x0.3_rounded": lambda r: ours(r, {t: round(a * 0.3) for t, a in r["minutes"].items()}),
        "activity_x5": lambda r: ours(r, {t: a * 5 for t, a in r["minutes"].items()}),
        "zero_when_still": lambda r: ours(r, floor0(r)),
        "hr_every_10_min": lambda r: ours(r, hr=r["hr"][::2]),
        "no_hr": lambda r: ours(r, hr=[]),
    }
    res = dict(test=table(te, ours), test_minus_cole_kripke=summarise(diff), baselines=base, cole_kripke_scale=round(float(scales[int(np.argmin(err))]), 3),
               stress_on_training_people={k: {g: {m: t[m][0] for m in ("kappa", "tst_error", "tst_abs_error", "wake_found")}
                                              for g, t in (("walch", table(walch, f)), ("bidsleep", table(bids, f)))} for k, f in stress.items()})

    gap = []
    for _, r in walch + bids:
        n0 = core.score_window(r["minutes"], r["hr"], *window(r), MODEL)
        n1 = core.score_window(*cut(r), *window(r), MODEL)
        if n0 and n1 and n0["reliable"]:
            gap.append((r["person"], n1["total_sleep_min"] - n0["total_sleep_min"], n1["total_sleep_min"] - n1["estimated_in_gaps_min"] - n0["total_sleep_min"]))
    res["one_hour_gap_change_in_total_sleep"] = dict(filled=round(float(np.mean([g[1] for g in gap])), 1), not_filled=round(float(np.mean([g[2] for g in gap])), 1),
                                                     filled_mean_abs=round(float(np.mean([abs(g[1]) for g in gap])), 1))
    (HERE / "results_test.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
