# ringsleep

[中文说明](README.zh.md)

Cheap smart rings give very little data: one activity count per minute and a heart-rate reading every five minutes or so. This is a small sleep estimator that works on exactly that, with the test scores and the code that produced them.

**Accuracy, on public datasets**

| Dataset | Compared with | Total sleep is off by | Kappa |
|---|---|---|---|
| BIDSleep, 16 people and 89 nights never used for fitting | EEG headband | 24 min a night | 0.43 |
| Walch 2019, 31 people and 31 nights, each scored by a model that had not seen them | Sleep lab (polysomnography) | 30 min a night | 0.37 |

These are the accuracy figures for the algorithm: Apple Watch recordings reduced to the data a cheap ring gives. A comparison on real rings has not been done yet. [Full table](#how-good-is-it), [datasets](#which-data-we-used), [how to rerun it](#check-the-numbers-yourself).

**Use it for** when you fell asleep, when you woke up and how long you slept, from one movement count a minute and occasional heart rate. From that little data, its sleep/wake agreement falls in the range published for big-brand trackers ([comparison](#next-to-commercial-trackers)).

It is plain Python with no dependencies. It runs on your own computer and sends nothing anywhere.

```bash
pip install .
ringsleep examples/example.csv
```

```
2026-01-05 23:13 -> 06:34  asleep 7h03  awake 0h18  deep 0h55
2026-01-06 23:16 -> 06:38  asleep 7h16  awake 0h06  deep 1h42
```

The example is made-up data (see [`examples/make_example.py`](examples/make_example.py)). Times are shown in your computer's time zone; the output above is from a computer set to UTC+8.

Run the tests with `python -m unittest discover -s tests`.

## Your data

One CSV with three columns. Leave `activity` or `hr` empty on rows that do not have it.

```
time,activity,hr
2026-01-05T23:00:00+08:00,3,61
2026-01-05T23:01:00+08:00,0,
```

- `activity`: one movement count per minute, in any unit. Step counts alone are not enough.
- `hr`: beats per minute, every 5 to 10 minutes or denser.
- `time`: ISO 8601 or unix time. Without an offset such as `+08:00` it is read in your computer's time zone.
- Include the daytime too, at least 16 hours in total. A shorter file is treated as time in bed from start to end, so do not pass in a few daytime hours.

**Reading a ring is not part of this project.** You need an app or tool that exports these two signals for your device.

## Which data we used

| Dataset | What was recorded | Reference for sleep | What we used | Role here |
|---|---|---|---|---|
| [Walch 2019 (`sleep-accel`)](https://physionet.org/content/sleep-accel/1.0.0/) | Apple Watch movement and heart rate, one night in a sleep lab | Lab polysomnography (PSG) | 31 people, 31 nights | Fitting, and leave-one-person-out scores |
| [BIDSleep](https://doi.org/10.13026/a0sy-7t69), training part | Apple Watch movement and heart rate, several nights per person | EEG headband, expert-reviewed | 31 people, 150 nights | Fitting, and leave-one-person-out scores |
| BIDSleep, test part | Same | Same | 16 other people, 89 nights | Held out, never fitted on |

- Both are public on PhysioNet under ODC-By 1.0. We do not redistribute them.
- Before use, each recording is reduced to what a cheap ring gives: one movement number per minute and one heart rate every five minutes ([`bench/prepare.py`](bench/prepare.py)).
- 14 BIDSleep nights with too many missing signals were left out.
- Who is in the test part is listed in [`bench/split.json`](bench/split.json). We had used those 16 people to test other algorithms before, so we had seen how hard their nights are.
- The models were fitted on these public datasets only. The way of finding the night within a full day was chosen on a few of our own rings; those recordings are private and not included.

## How good is it?

Tested on public recordings from an Apple Watch, reduced to what a ring would give. Each number is an average per person, with a 95% interval.

| Tested on | Total sleep is off by | Agreement (kappa) | Awake time it finds | Deep sleep agreement (kappa) |
|---|---|---|---|---|
| 16 people, 89 nights, never used for fitting; EEG headband | 24 min (17 to 32) | 0.43 (0.36 to 0.49) | 43% | 0.50 |
| 31 people in a sleep lab, each scored by a model that had not seen them | 30 min (15 to 51) | 0.37 (0.29 to 0.45) | 51% | 0.39 |
| The same lab nights, without one that had almost no activity data | 20 min (14 to 28) | 0.39 (0.31 to 0.46) | 50% | 0.40 |

Kappa is agreement beyond chance: 1 is perfect, 0 is guessing. "Awake time it finds" is the share of truly awake time inside the recording that is marked awake. On the 89 nights, sleep onset is off by 22 min on average and final awakening by 6 min. The asleep/awake and deep sleep cut-offs were chosen on the fitting people's held-out predictions, so the two lab rows may be slightly optimistic; the 89-night row is not affected.

For scale, on the same 89 nights the classic Cole-Kripke formula from 1992, which uses movement only, is off by 27 min with kappa 0.37. Our kappa is slightly better (+0.06, 0.01 to 0.11). For total sleep the difference is too small to call. On the 31 lab nights the two are close as well: kappa 0.37 against 0.34, total sleep off by 30 min against 26. Assuming you slept the whole time is off by 51 min on the 89 nights.

### Next to commercial trackers

Agreement with lab polysomnography on asleep versus awake (kappa, higher is better):

| | Kappa |
|---|---|
| Oura Ring Gen 2 | 0.51 |
| WHOOP 3.0 | 0.44 |
| Polar Vantage V | 0.44 |
| **ringsleep, 31 lab nights** | **0.37** |
| Garmin Forerunner 245 | 0.35 |
| Apple Watch S6 | 0.30 |

The commercial figures are from [Miller et al. 2022](https://doi.org/10.3390/s22166317) (53 adults, one lab night), which judged all its devices valid for the timing and duration of sleep. Both compare every 30 seconds of time in bed with the lab. Two differences: ours are other people and other nights, recorded on an Apple Watch and reduced to ring-like data; and ringsleep was told when time in bed started and ended, while most of those devices found the sleep period themselves. So this shows the range, not a head-to-head ranking.

**What it gets wrong**

- It misses more than half of the time you lie awake without moving. At this data rate, lying still awake looks much like light sleep.
- It tends to report too much sleep, by about 18 min on the 89 nights.
- Without heart rate it is clearly worse: kappa drops to about 0.2 (measured on the people used for fitting).

**What has not been tested**

- No ring has been checked against a sleep lab here.
- The public recordings cover time in bed only, so finding the night within a full day has no reference score. We tried it on a few rings against our own software: on one newer ring most nights agreed closely, on older rings many were off by more than an hour. Expect this to depend a lot on your ring, and check the bed and wake times against what you remember.
- A ring lying still on a table for hours can be taken for sleep, if it keeps reporting heart rate or if the file has no heart rate at all. The real night next to it can then be missed. Leave out the hours you were not wearing it.
- Naps and a second sleep on the same day are not reported.

This is not a medical device and cannot diagnose a sleep disorder.

## How it works

1. **Find the night.** Split smoothed activity into a low and a high level (Otsu 1979), bridge short interruptions, keep the longest quiet block (after van Hees 2018).
2. **Score each minute** asleep or awake with a logistic model on movement and heart rate. Heart rate is placed on that night's own range, an idea used by Altini & Kinnunen 2021.
3. **Onset and waking** are the ends of the first and last steady 10 minutes of sleep.
4. **Missing minutes** inside the night count at that night's own share of sleep. With an hour cut out, total sleep moves by 5 min on average; left out, it drops by 66 min (measured on the people used for fitting).
5. **Deep sleep** comes from a second logistic model. There is no REM: we could not get it to our own bar at this data rate.

All constants are at the top of [`core.py`](src/ringsleep/core.py). All coefficients are in [`model.json`](src/ringsleep/model.json).

This is not the algorithm in the PebbleMind app. It is a separate, simpler one built from published methods, and it learns nothing about you from one night to the next.

## What the PebbleMind app does that this does not

This project is a starting point. The algorithm in our app is a different one and does more. It is not open source.

| | This project | PebbleMind app |
|---|---|---|
| Learns your own heart-rate levels over many nights | No | Yes |
| Asleep, awake, and the half-asleep time in between | Asleep or awake | All three |
| REM sleep | No | Yes, when heart rate is read often enough |
| Naps | No | Yes |
| Nights when your heart rate runs high | No special handling | Adjusts for them |
| Telling a ring left on the table from sleep | A simple check | Several checks |
| Reading the ring for you | No | Yes |

The scores above are for this project only.

## Check the numbers yourself

Download [Walch 2019](https://physionet.org/content/sleep-accel/1.0.0/) and [BIDSleep](https://doi.org/10.13026/a0sy-7t69) from PhysioNet, then:

```bash
pip install ".[bench]"
python bench/prepare.py walch PATH_TO_WALCH
python bench/prepare.py bidsleep PATH_TO_BIDSLEEP
python bench/train.py
python bench/evaluate.py
```

The rules were written down before fitting, and later changes are listed, in [`bench/PROTOCOL.md`](bench/PROTOCOL.md).

## Licence and credits

Code and model: MIT. The model was fitted on two open datasets, both under ODC-By 1.0; see [`DATA.md`](DATA.md). No recordings are included here.
