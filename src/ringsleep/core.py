"""The estimator. Standard library only.

Input
    minutes: {minute start, unix seconds: activity count}. Any unit; only the pattern within a night matters.
    hr:      [(unix seconds, beats per minute), ...], every 5 minutes or denser.

Steps
    1. Find rest windows: split the surrounding three days of smoothed activity into a low and a high level
       (Otsu 1979), bridge short interruptions and keep the longest low block (after van Hees et al. 2018).
    2. Inside a window, score each minute asleep or awake with a logistic model. Heart rate is placed on that
       night's own 5th-95th percentile range (the idea used by Altini & Kinnunen 2021).
    3. Onset and final awakening are the ends of the first and last steady runs of sleep.
    4. Minutes the device did not record are counted at the night's own sleep share.
    5. A second logistic model marks deep sleep among the sleeping minutes.

Each window is judged on its own. Nothing is learned about the wearer over time.
"""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

MIN = 60
DAY = 86400

# Rest windows
REST_SMOOTH = 30         # minutes of activity averaged before splitting it into low and high
REST_CONTEXT_H = 24      # the split is made on the day itself plus this many hours on each side
REST_MIN_BLOCK = 30      # shorter rest blocks are ignored (van Hees 2018)
REST_BRIDGE = 60         # gaps up to an hour between blocks are bridged (van Hees 2018)
REST_MIN_WINDOW = 180    # a night is at least 3 h
SHORT_RECORDING_H = 16   # shorter recordings are taken as already cropped to time in bed
WORN_HR_GAP = 45         # no heart rate within 45 min on either side: treat as not worn

# Inside a window
HR_FILL = 20             # interpolate heart rate across at most 20 min
STILL_CAP = 60
STEADY_RUN = 10          # onset / final awakening need 10 min of sleep...
STEADY_MISS = 1          # ...with at most one wake minute
FILL_MIN_RECORDED = 60   # fill unrecorded minutes only with at least an hour recorded...
FILL_MIN_COVER = 0.5     # ...and at least half of the night recorded

WAKE_FEATURES = ["act", "act_max5", "act_mean11", "act_mean31", "moving21", "since_move", "until_move",
                 "hr", "hr_mean21", "hr_sd31", "hr_rel61", "hr_missing"]
DEEP_FEATURES = ["moving5", "moving21", "since_move", "until_move", "hr", "hr_mean21", "hr_sd31", "hr_rel61",
                 "night_share", "early", "hours"]

_MODEL = None


def load_model(path: str | Path | None = None) -> dict:
    global _MODEL
    if path is not None:
        return json.loads(Path(path).read_text())
    if _MODEL is None:
        _MODEL = json.loads((Path(__file__).parent / "model.json").read_text())
    return _MODEL


def percentile(values, q: float) -> float:
    v = sorted(values)
    if not v:
        return math.nan
    x = (len(v) - 1) * q / 100
    i = int(x)
    return v[i] if i + 1 >= len(v) else v[i] + (v[i + 1] - v[i]) * (x - i)


# ---------------------------------------------------------------- rest windows

def find_rest_windows(minutes: dict[int, float], hr: list[tuple[float, float]] = ()) -> list[tuple[int, int]]:
    """Return [(start, end)] in unix seconds, at most one main window per 24 h of data."""
    if not minutes:
        return []
    keys = sorted(minutes)
    t0, t1 = keys[0], keys[-1] + MIN
    if t1 - t0 < SHORT_RECORDING_H * 3600:
        return [(t0, t1)]
    n = (t1 - t0) // MIN
    act = [minutes.get(t0 + i * MIN) for i in range(n)]
    total, count = [0.0], [0]
    for a in act:
        total.append(total[-1] + (a or 0.0))
        count.append(count[-1] + (a is not None))

    def mean(a: int, b: int):
        a, b = max(0, a), min(n, b)
        c = count[b] - count[a]
        return (total[b] - total[a]) / c if c else None

    hr_t = sorted(t for t, _ in hr)

    def worn(t: int) -> bool:
        if not hr_t:
            return True
        i = bisect.bisect_left(hr_t, t)
        return any(0 <= j < len(hr_t) and abs(hr_t[j] - t) <= WORN_HR_GAP * MIN for j in (i - 1, i))

    half = REST_SMOOTH // 2
    level = [mean(i - half, i + half) for i in range(n)]
    level = [None if v is None or not worn(t0 + i * MIN) else math.log1p(v) for i, v in enumerate(level)]
    rest = [False] * n
    for a in range(0, n, 1440):
        near = [v for v in level[max(0, a - REST_CONTEXT_H * 60):a + 1440 + REST_CONTEXT_H * 60] if v is not None]
        cut = split_level(near)
        if cut is not None:
            for i in range(a, min(n, a + 1440)):
                rest[i] = level[i] is not None and level[i] <= cut
    blocks = [b for b in _runs(rest) if b[1] - b[0] >= REST_MIN_BLOCK]
    joined: list[list[int]] = []
    for a, b in blocks:
        if joined and a - joined[-1][1] <= REST_BRIDGE:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    joined = [w for w in joined if w[1] - w[0] >= REST_MIN_WINDOW]
    # longest first; a shorter one is kept only if its middle is at least 14 h away from every kept one
    kept: list[list[int]] = []
    for w in sorted(joined, key=lambda w: w[0] - w[1]):
        mid = (w[0] + w[1]) / 2
        if all(abs(mid - (k[0] + k[1]) / 2) >= 14 * 60 for k in kept):
            kept.append(w)
    return [(t0 + a * MIN, t0 + b * MIN) for a, b in sorted(kept)]


def split_level(values, bins: int = 64) -> float | None:
    """Otsu's threshold: the cut that best separates the values into a low and a high group."""
    if len(values) < 600:
        return None
    lo, hi = min(values), max(values)
    if hi <= lo:
        return None
    width = (hi - lo) / bins
    hist = [0] * bins
    for v in values:
        hist[min(int((v - lo) / width), bins - 1)] += 1
    n, total = len(values), sum(i * h for i, h in enumerate(hist))
    best, cut, n0, s0 = -1.0, None, 0, 0.0
    for i, h in enumerate(hist[:-1]):
        n0 += h
        s0 += i * h
        if n0 == 0 or n0 == n:
            continue
        between = n0 * (n - n0) * (s0 / n0 - (total - s0) / (n - n0)) ** 2
        if between > best:
            best, cut = between, lo + (i + 1) * width
    return cut


def _runs(flags) -> list[tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    return out


# ---------------------------------------------------------------- features

def night_signals(minutes: dict[int, float], hr: list[tuple[float, float]], start: int, end: int) -> dict:
    """Per-minute arrays for one window. Activity and heart rate are both scaled by the window itself."""
    n = (end - start) // MIN
    raw = [minutes.get(start + i * MIN) for i in range(n)]
    seen = [a for a in raw if a is not None]
    floor = percentile(seen, 50) if seen else 0.0
    spread = (percentile(seen, 95) - floor) if seen else 0.0
    if spread <= 0:
        spread = max(seen, default=0.0) - floor
    if spread <= 0:
        spread = 1.0
    act = [0.0 if a is None else math.sqrt(min(max(a - floor, 0.0) / spread, 9.0)) for a in raw]
    moving = [1.0 if a > 0.5 else 0.0 for a in act]      # a quarter of the way from the night's median to its 95th pct

    pts = sorted((t, v) for t, v in hr if start - 600 <= t <= end + 600 and v > 0)
    inside = [v for t, v in pts if start <= t < end]
    lo, hi = (percentile(inside, 5), percentile(inside, 95)) if len(inside) >= 5 else (math.nan, math.nan)
    ts = [p[0] for p in pts]
    hr_pos, missing = [], []
    for i in range(n):
        c = start + i * MIN + 30
        j = bisect.bisect_left(ts, c)
        v = None
        if 0 < j < len(ts) and ts[j] - ts[j - 1] <= HR_FILL * MIN:
            w = (c - ts[j - 1]) / (ts[j] - ts[j - 1])
            v = pts[j - 1][1] * (1 - w) + pts[j][1] * w
        else:
            near = [p for p in (pts[j - 1] if j else None, pts[j] if j < len(ts) else None) if p and abs(p[0] - c) <= 300]
            if near:
                v = min(near, key=lambda p: abs(p[0] - c))[1]
        ok = v is not None and not math.isnan(lo)
        hr_pos.append(min(max((v - lo) / max(hi - lo, 4.0), -0.5), 2.0) if ok else 0.5)
        missing.append(0.0 if ok else 1.0)

    since, until = [0.0] * n, [0.0] * n
    c = STILL_CAP
    for i in range(n):
        c = 0 if moving[i] else min(c + 1, STILL_CAP)
        since[i] = math.log1p(c)
    c = STILL_CAP
    for i in range(n - 1, -1, -1):
        c = 0 if moving[i] else min(c + 1, STILL_CAP)
        until[i] = math.log1p(c)
    hr_mean21 = _roll_mean(hr_pos, 10)
    return {
        "recorded": [a is not None for a in raw],
        "act": act, "act_max5": [max(act[max(0, i - 2):i + 3]) for i in range(n)],
        "act_mean11": _roll_mean(act, 5), "act_mean31": _roll_mean(act, 15),
        "moving5": _roll_mean(moving, 2), "moving21": _roll_mean(moving, 10),
        "since_move": since, "until_move": until,
        "hr": hr_pos, "hr_mean21": hr_mean21, "hr_sd31": _roll_sd(hr_pos, 15),
        "hr_rel61": [a - b for a, b in zip(hr_pos, _roll_mean(hr_pos, 30))], "hr_missing": missing,
    }


def _roll_mean(x, w):
    s = [0.0]
    for v in x:
        s.append(s[-1] + v)
    n = len(x)
    return [(s[min(n, i + w + 1)] - s[max(0, i - w)]) / (min(n, i + w + 1) - max(0, i - w)) for i in range(n)]


def _roll_sd(x, w):
    m, m2 = _roll_mean(x, w), _roll_mean([v * v for v in x], w)
    return [math.sqrt(max(b - a * a, 0.0)) for a, b in zip(m, m2)]


def add_elapsed(sig: dict, a: int, b: int) -> None:
    """Time features for deep sleep, counted from sleep onset (index a) to final awakening (index b)."""
    n = len(sig["act"])
    sig["night_share"] = [(i - a) / max(b - a, 60) for i in range(n)]
    sig["hours"] = [min(max(i - a, 0) / 60, 10.0) for i in range(n)]
    sig["early"] = [math.exp(-max(i - a, 0) / 120) for i in range(n)]


def probability(sig: dict, i: int, model: dict) -> float:
    z = model["intercept"]
    for name, m, s, c in zip(model["features"], model["mean"], model["scale"], model["coef"]):
        z += c * (sig[name][i] - m) / s
    return 1 / (1 + math.exp(-max(min(z, 35.0), -35.0)))


# ---------------------------------------------------------------- one night

def steady_bounds(asleep: list[bool]) -> tuple[int, int] | None:
    """First and last minute (exclusive) covered by a steady run of sleep."""
    n, first, last = len(asleep), None, None
    s = [0]
    for v in asleep:
        s.append(s[-1] + (not v))
    for i in range(n - STEADY_RUN + 1):
        if s[i + STEADY_RUN] - s[i] <= STEADY_MISS:
            j, k = i, i + STEADY_RUN
            while not asleep[j]:
                j += 1
            while not asleep[k - 1]:
                k -= 1
            first = j if first is None else first
            last = k
    return None if first is None else (first, last)


def score_window(minutes, hr, start: int, end: int, model: dict | None = None) -> dict | None:
    model = model or load_model()
    sig = night_signals(minutes, hr, start, end)
    n = len(sig["act"])
    rec = sig["recorded"]
    p = [probability(sig, i, model["sleep"]) for i in range(n)]
    cut = model["sleep"]["threshold"]
    # unrecorded minutes take the nearest recorded label here, only so that they do not break a steady run
    label: list[bool] = []
    for i in range(n):
        label.append(p[i] >= cut if rec[i] else (label[-1] if label else False))
    bounds = steady_bounds(label)
    if bounds is None:
        return None
    a, b = bounds
    add_elapsed(sig, a, b)
    stages = []
    for i in range(n):
        if i < a or i >= b:
            stages.append("out")
        elif not rec[i]:
            stages.append("unrecorded")
        elif not label[i]:
            stages.append("awake")
        else:
            stages.append("deep" if probability(sig, i, model["deep"]) >= model["deep"]["threshold"] else "light")
    sleep = sum(s in ("deep", "light") for s in stages)
    awake = stages.count("awake")
    gap = stages.count("unrecorded")
    seen = sleep + awake
    filled = round(gap * sleep / seen) if gap and seen >= FILL_MIN_RECORDED and seen >= FILL_MIN_COVER * (b - a) else 0
    return {
        "window_start": start, "window_end": end,
        "sleep_onset": start + a * MIN, "final_awakening": start + b * MIN,
        "total_sleep_min": sleep + filled, "awake_min": awake, "deep_min": stages.count("deep"),
        "light_min": stages.count("light"), "unrecorded_min": gap, "estimated_in_gaps_min": filled,
        "quiet_before_min": a, "quiet_after_min": n - b,
        "activity_coverage": round(sum(rec) / n, 3), "reliable": sum(rec) >= FILL_MIN_COVER * n,
        "stages": stages,
    }


def estimate(minutes: dict[int, float], hr: list[tuple[float, float]], model: dict | None = None) -> list[dict]:
    """Estimate every night in the data. Times are unix seconds, `stages` has one label per minute of the window."""
    minutes = {int(t // MIN * MIN): float(a) for t, a in minutes.items()}
    if any(not math.isfinite(a) or a < 0 for a in minutes.values()):
        raise ValueError("activity must be a finite number of 0 or more; leave unrecorded minutes out")
    hr = sorted((float(t), float(v)) for t, v in hr if v > 0)      # some devices write 0 when they could not measure
    out = []
    for start, end in find_rest_windows(minutes, hr):
        night = score_window(minutes, hr, start, end, model)
        if night:
            out.append(night)
    return out
