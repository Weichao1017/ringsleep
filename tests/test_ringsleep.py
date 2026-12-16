import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from ringsleep import estimate, find_rest_windows, read_csv

T0 = 1_750_000_020 // 60 * 60


def synthetic(days=3, unit=1.0, floor=3, seed=1):
    """Days of 24 h: awake, then asleep from hour 15 to hour 23."""
    rnd = random.Random(seed)
    minutes, hr = {}, []
    for m in range(days * 1440):
        asleep = 900 <= m % 1440 < 1380
        a = (rnd.choice([0] * 12 + [4, 12]) if asleep else rnd.randint(8, 60)) + floor
        minutes[T0 + 60 * m] = a * unit
        if m % 5 == 0:
            hr.append((T0 + 60 * m, (54 if asleep else 76) + rnd.gauss(0, 3)))
    return minutes, hr


class Test(unittest.TestCase):
    def test_finds_each_night(self):
        nights = estimate(*synthetic())
        self.assertEqual(len(nights), 3)
        for d, n in enumerate(nights):
            self.assertLess(abs(n["sleep_onset"] - (T0 + 60 * (1440 * d + 900))), 45 * 60)
            self.assertLess(abs(n["final_awakening"] - (T0 + 60 * (1440 * d + 1380))), 45 * 60)

    def test_unit_does_not_matter(self):
        a, b = (estimate(*synthetic(unit=u)) for u in (1, 7))
        for x, y in zip(a, b):
            self.assertLess(abs(x["total_sleep_min"] - y["total_sleep_min"]), 15)

    def test_gap_counts_at_the_nights_own_share(self):
        minutes, hr = synthetic(1)
        a = T0 + 60 * 1080
        whole = estimate(minutes, hr)[0]
        cut = estimate({t: v for t, v in minutes.items() if not a <= t < a + 3600}, [p for p in hr if not a <= p[0] < a + 3600])[0]
        self.assertEqual(cut["unrecorded_min"], 60)
        self.assertGreater(cut["estimated_in_gaps_min"], 40)
        self.assertLess(abs(cut["total_sleep_min"] - whole["total_sleep_min"]), 20)

    def test_no_heart_rate_for_hours_is_not_worn(self):
        minutes, hr = synthetic(1)
        hr = [p for p in hr if p[0] < T0 + 60 * 880]
        self.assertEqual(find_rest_windows(minutes, hr), [])

    def test_mostly_missing_night_is_flagged(self):
        minutes, hr = synthetic(1)
        night = {t: v for i, (t, v) in enumerate(minutes.items()) if 900 <= i < 1380 and (i < 1000)}
        night[T0 + 60 * 1379] = 3
        out = estimate(night, hr)
        self.assertTrue(all(not n["reliable"] for n in out))

    def test_heart_rate_of_zero_is_no_reading(self):
        minutes, hr = synthetic()
        self.assertEqual(estimate(minutes, hr + [(t + 120, 0) for t, _ in hr]), estimate(minutes, hr))

    def test_bad_values(self):
        for bad in (-1, float("nan")):
            with self.assertRaises(ValueError):
                estimate({T0: bad}, [])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("time,activity,hr\n2026-01-01T23:00:00+08:00,abc,61\n")
            with self.assertRaisesRegex(ValueError, "line 2"):
                read_csv(p)

    def test_empty(self):
        self.assertEqual(estimate({}, []), [])

    def test_stages_add_up(self):
        for n in estimate(*synthetic()):
            s = n["stages"]
            self.assertEqual(len(s), (n["window_end"] - n["window_start"]) // 60)
            self.assertEqual(s.count("deep") + s.count("light") + n["estimated_in_gaps_min"], n["total_sleep_min"])

    def test_example_file(self):
        nights = estimate(*read_csv(Path(__file__).parent.parent / "examples" / "example.csv"))
        self.assertEqual([(n["total_sleep_min"], n["awake_min"], n["deep_min"]) for n in nights], [(423, 18, 55), (436, 6, 102)])

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("time,activity,hr\n2026-01-01T23:00:00+08:00,3,61\n1767279660,4,\n")
            minutes, hr = read_csv(p)
            self.assertEqual(list(minutes.values()), [3.0, 4.0])
            self.assertEqual([v for _, v in hr], [61.0])
            p.write_text("t,a\n1,2\n")
            with self.assertRaises(ValueError):
                read_csv(p)


if __name__ == "__main__":
    unittest.main()
