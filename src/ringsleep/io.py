"""One CSV in: `time,activity,hr`. Either value may be empty on a row."""
from __future__ import annotations

import csv
import math
from datetime import datetime


def parse_time(s: str) -> float:
    s = s.strip()
    try:
        x = float(s)
        return x / 1000 if x > 1e11 else x
    except ValueError:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_number(s: str) -> float:
    x = float(s)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"expected a number of 0 or more, got {s!r}")
    return x


def read_csv(path) -> tuple[dict[int, float], list[tuple[float, float]]]:
    minutes: dict[int, float] = {}
    hr: list[tuple[float, float]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"time", "activity", "hr"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}; expected time,activity,hr")
        for row in reader:
            try:
                t = parse_time(row["time"])
                if (row["activity"] or "").strip():
                    minutes[int(t // 60 * 60)] = parse_number(row["activity"])
                if (row["hr"] or "").strip():
                    hr.append((t, parse_number(row["hr"])))
            except ValueError as e:
                raise ValueError(f"{path}, line {reader.line_num}: {e}") from None
    return minutes, hr
