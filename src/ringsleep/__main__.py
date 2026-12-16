"""python -m ringsleep night.csv [--json]"""
import argparse
import json
from datetime import datetime

from . import estimate, read_csv


def hm(m: int) -> str:
    return f"{m // 60}h{m % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(prog="ringsleep", description="Estimate sleep from per-minute activity and sparse heart rate.")
    ap.add_argument("csv", help="file with columns time,activity,hr")
    ap.add_argument("--json", action="store_true", help="full output, including one label per minute")
    a = ap.parse_args()
    try:
        nights = estimate(*read_csv(a.csv))
    except (OSError, ValueError) as e:
        ap.exit(2, f"ringsleep: {e}\n")
    if a.json:
        print(json.dumps(nights, indent=1))
        return
    if not nights:
        print("No night found.")
    for n in nights:
        on, off = (datetime.fromtimestamp(n[k]).strftime("%Y-%m-%d %H:%M") for k in ("sleep_onset", "final_awakening"))
        line = f"{on} -> {off[11:]}  asleep {hm(n['total_sleep_min'])}  awake {hm(n['awake_min'])}  deep {hm(n['deep_min'])}"
        if n["unrecorded_min"]:
            line += f"  (no data for {hm(n['unrecorded_min'])}, {hm(n['estimated_in_gaps_min'])} of it counted as sleep)"
        if not n["reliable"]:
            line += "  [unreliable: less than half of the night has activity data]"
        print(line)


if __name__ == "__main__":
    main()
