"""Write examples/example.csv: two made-up days. Synthetic, nobody's data."""
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

rnd = random.Random(7)
t = datetime(2026, 1, 5, 8, 0, tzinfo=timezone(timedelta(hours=8)))
rows = ["time,activity,hr"]
for m in range(2 * 1440):
    asleep = 905 <= m % 1440 < 1365
    stir = asleep and rnd.random() < 0.06
    act = rnd.randint(8, 30) if stir else rnd.randint(1, 4) if asleep else rnd.randint(6, 70)
    phase = (m % 1440 - 905) / 460
    hr = round((58 - 5 * phase + rnd.gauss(0, 2)) if asleep else 76 + rnd.gauss(0, 6)) if m % 5 == 0 else ""
    rows.append(f"{(t + timedelta(minutes=m)).isoformat()},{act},{hr}")
Path(__file__).with_name("example.csv").write_text("\n".join(rows) + "\n")
