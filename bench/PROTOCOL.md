# Evaluation protocol

Written before any model in this repository was fitted or scored.

**Question.** With only one activity count per minute and one heart-rate reading every five minutes, how close does a small, fully open estimator get to expert sleep scoring?

**Data.** Both sets are public and are converted to the coarse format a cheap ring gives: per-minute mean of |‖a‖ − 1 g| in mg, rounded to an integer, and the heart-rate reading closest to each 5-minute mark (within 150 s).

| Set | Reference | Role |
|---|---|---|
| Walch 2019 (PhysioNet `sleep-accel`), 31 people, 1 night each | laboratory PSG | training, leave-one-person-out score |
| BIDSleep (PhysioNet), 31 people | EEG headband, expert-reviewed | training, leave-one-person-out score |
| BIDSleep, 16 other people (`split.json`) | EEG headband, expert-reviewed | scored once, after everything is fixed |

BIDSleep nights are dropped when fewer than 80% of scored minutes have motion, or fewer than 80% of 5-minute slots have heart rate. A night whose signal is offset from its labels by a whole number of hours at both ends (within 5 min) is shifted back.

The 16 people were used as a test set in earlier, separate work by the authors with other algorithms. No model in this repository was fitted to them or chosen on them, but the authors had seen other methods' scores on these nights.

**Model.** Logistic regression on the features in `core.py`. No time-since-recording-start feature: in these datasets the recording starts near lights-off, which a ring worn all day does not know.

**Thresholds.** Sleep/wake: the cut that minimises the mean absolute error of total sleep time on out-of-fold training predictions, with the two datasets weighted equally. Deep sleep: the cut that maximises mean per-person kappa on the same predictions.

**Scoring.** 30-second epochs, inside the scored period only. One value per night, averaged per person, then across people. 95% intervals: 2000 bootstrap samples of people, seed 0.

**Baselines on the same nights.** Everything is sleep; Cole-Kripke (1992) with its activity scale fitted on the training people by the same total-sleep rule.

**What this cannot show.** The recordings cover time in bed only, so finding the night in a full day of data, naps and "ring not worn" are not tested. The signals come from an Apple Watch, not from a ring.

## Amendments

1. After scoring the training people and before touching the 16 test people: one Walch person (7749105) has activity for only 65 of 480 minutes, and the estimate is off by 313 min. The estimator now marks any night with activity on less than half of its minutes as `reliable: false`. Model and thresholds were not refitted. Walch results are given both with all 31 people and without such nights.
2. After the test people had been scored: the first way of finding the night in a full day of data (rest = below 15% of the 24-hour mean, Roenneberg 2015) missed many nights on real rings, where night and day activity differ less than on a watch. It was replaced by an Otsu split. The choice was made by comparison with our own software on a few of our own rings, not with a sleep lab, so it has no accuracy figure; agreement varied a lot between rings, with differences of over an hour on some. Those recordings are private. This part is not used when scoring the public recordings, which already cover time in bed only, so the scores above are unchanged.
