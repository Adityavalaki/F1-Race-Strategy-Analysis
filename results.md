# Poster results: F1 strategy as a Big Data problem

Final verified numbers, 26 Sep 2026. Every figure comes from a script in `data/`
and a saved output file, named under each section. Data: FastF1, 2022–2024
seasons, 59 dry races (wet races with >10% rain samples excluded).

---

## Headline numbers

| | |
|---|---|
| **709,820** | telemetry rows from a single race |
| **511 million** | rows over 10 seasons (all sessions): **155 GB** as loaded in pandas, **63 GB** when stored with proper types |
| **30 races / 21 million rows** | data needed before the tyre-wear signal can be detected reliably (80% power) |
| **72% → 31%** | undercut success rate within 1 s of the car ahead vs. 2–3 s behind |
| **4.99 laps** | pit-lap prediction error, **19% better** than the strongest heuristic |

**Main message:** the strategic signals in F1 data are small. They only become
measurable at scale, and only when the comparison is set up correctly. More data
is necessary but not sufficient.

---

## 1. Data scale: why this is a Big Data problem

Source: `analysis1_scale.py` → `analysis1_per_driver.csv` (2024 British GP, race)

| Metric | Value |
|---|---|
| Telemetry rows, one race | **709,820** |
| Memory, naive pandas load | **215.6 MB** |
| Memory, text columns stored as categoricals | **88.1 MB** (2.45× smaller) |
| Sampling rate | **7.75 Hz** per car (the same for all 19 cars) |
| Channels | **18** |
| Cars with telemetry | 19 of 20 |
| Rows per car | min 24,273 (Russell, retired) · median 38,094 · max 38,443 |

### The four V's

| V | Evidence |
|---|---|
| **Volume** | 709,820 rows per race, about 38k per car |
| **Velocity** | 7.75 Hz × 20 cars ≈ 155 samples/s, live during the session |
| **Variety** | 18 channels: numeric (speed, RPM, throttle), boolean (brake), categorical (gear, DRS, status), spatial (X/Y/Z), temporal. The 7.75 Hz stream is itself a merge of two separate ~4 Hz feeds (car data + position data). |
| **Veracity** | 1 car (Gasly) missing entirely; 2 more with incomplete feeds. Russell has 36% fewer rows because he retired, so data volume tracks race distance completed. |

### Scale extrapolation

Assumption (state it on the poster): one race weekend ≈ 3 race-equivalents of
running (practice + qualifying + race); 24 weekends per season.

| Scope | Rows | Naive pandas | Typed storage |
|---|---|---|---|
| 1 race | 709,820 | 0.22 GB | 0.09 GB |
| 1 season | 51,107,040 | 15.5 GB | 6.3 GB |
| **10 seasons** | **511,070,400** | **155 GB** | **63 GB** |

60% of the naive size is three text columns (`Source`, `Status`,
`DriverAhead`) repeating short strings. The 2.45× saving from typing them is
itself an argument for columnar storage (e.g. Parquet).

---

## 2. Tyre degradation by compound

Sources: `analysis2_degradation.py` → `analysis2_results.txt`,
`analysis2_stint_slopes.csv` · `robustness.py` → `robustness_results.txt`

Method: lap time vs. tyre age, fitted **within each driver's stint**, on green-flag
laps only, with lap times corrected for fuel burn (0.030 s/lap).
**2,686 stints, 59 races.**

### Headline: compared within the same race

| vs. HARD | Extra wear per lap | 95% CI | p |
|---|---|---|---|
| **SOFT** | **+0.020 s/lap** | [+0.007, +0.032] | 0.002 |
| **MEDIUM** | **+0.017 s/lap** | [+0.008, +0.025] | <0.001 |

Model: race + stint-number fixed effects, standard errors clustered by race.
Soft and medium cannot be separated from each other.

### Why "within the same race" matters

| How the comparison is done | SOFT − HARD |
|---|---|
| Pooled across all races | +0.039 s/lap |
| Same circuit | +0.020 s/lap |
| Same race | +0.017 s/lap |
| **Same race + same stint number** | **+0.020 s/lap** |

Pooling roughly **doubles** the apparent effect, because soft tyres are used
far more at some tracks (0% to 70% of stints depending on the race). The pooled
comparison partly compares tracks, not tyres.

### Pooled medians (descriptive only; do not use for the compound comparison)

| Compound | Stints | Median slope | 95% CI |
|---|---|---|---|
| SOFT | 415 | +0.065 s/lap | [+0.056, +0.073] |
| MEDIUM | 1,121 | +0.041 s/lap | [+0.038, +0.045] |
| HARD | 1,150 | +0.032 s/lap | [+0.028, +0.035] |

### Caveats

- **Absolute wear rates depend on the fuel assumption.** Within a stint, tyre age
  and lap number rise together, so the fuel correction adds exactly 0.030 to
  every slope. Without it: SOFT +0.035, MEDIUM +0.011, HARD +0.002 s/lap.
  **The differences between compounds don't depend on this assumption. Lead with
  the differences.**
- Filtering keeps 71% / 79% / 83% of soft / medium / hard laps; no race loses all
  of a compound. (The "missing mediums" at 2024 Bahrain were real: no one ran
  them.)
- Don't report R² (0.00–0.18). Lap-to-lap noise from traffic and driving swamps
  a small, systematic effect. The p-values and confidence intervals carry the
  claim.

---

## 3. Undercut success

Sources: `analysis3_undercut.py` → `analysis3_undercuts.csv` ·
`robustness.py` → `robustness_results.txt`

Definition: during green-flag running, driver B pits while within 3 s behind
driver A; A pits 1–3 laps later. **Success** = B is ahead two laps after A's
stop. Excluded: safety-car stops, and pairs whose tyre ages differ by more than
4 laps (different strategies). **242 pairs detected across 49 races.**

### Overall: no better than a coin flip

| | |
|---|---|
| Success within 2 s | **63 / 116 = 54.3%** |
| 95% CI (Wilson) | [45.3%, 63.1%], which includes 50% |
| vs. 50% | p = 0.40, not significant |

### What decides it: the gap

| Gap before the stop | Success | 95% CI |
|---|---|---|
| **0–1 s** | **34/47 = 72%** | [58%, 83%] |
| 1–2 s | 29/69 = 42% | [31%, 54%] |
| **2–3 s** | **33/107 = 31%** | [23%, 40%] |

0–1 s vs. 2–3 s: Fisher exact **p = 2.8 × 10⁻⁶**

### Everything at once: logistic regression (n = 223, SEs clustered by race)

| Factor | Odds ratio | 95% CI | p | Reading |
|---|---|---|---|---|
| **Gap (+1 s)** | **0.42** | [0.28, 0.62] | **<0.0001** | each extra second cuts the odds by 58% |
| Tyre-age difference (+1 lap) | 0.98 | [0.76, 1.27] | 0.88 | **no effect** |
| Rival pits later (+1 lap) | 1.52 | [0.91, 2.53] | 0.11 | suggestive, not significant |
| Pit-lane time (+1 s) | 0.93 | [0.86, 1.01] | 0.07 | borderline |

**Predicted success by gap** (other factors at median). Chart data:

| Gap | 0.5 s | 1.0 s | 1.5 s | 2.0 s | 2.5 s | 3.0 s |
|---|---|---|---|---|---|---|
| Success | **66%** | 55% | 45% | 34% | 25% | **18%** |

**Interpretation:** tyre wear is real (Finding 2), yet a tyre-age advantage does
not predict who wins an undercut. The undercut is decided by track position and
the out-lap, not by accumulated tyre wear.

Caveat: success is measured 2 laps after the rival's stop, so it captures the
immediate outcome of the move, not the final race result.

---

## 4. Pit-window prediction model

Sources: `analysis4_model.py` → `analysis4_results.txt`, `analysis4_importance.csv` ·
`analysis4_model_v3.py` → `analysis4_v3_results.txt`

Task: on any green-flag lap, predict **how many laps until this driver pits**.
**33,561 laps · 59 races · 25 circuits · 9 features · random forest.**
Validation: 5-fold cross-validation **grouped by race**, so every score is
measured on races the model never saw.

### Model vs. baselines

| Method | MAE (laps) |
|---|---|
| Predict the average | 6.70 |
| Fixed stint length | 6.55 |
| Fixed stint length per compound | 6.25 |
| This circuit's history (other seasons) | 6.18 ← strongest baseline |
| **Random forest** | **4.99 ± 0.42** |

- **19% better than the strongest baseline**, and better in **5 of 5** folds
- 24% better than the simple fixed-stint heuristic
- Per-fold MAE: 5.28, 5.62, 4.93, 4.72, 4.42

### Feature importance

| Feature | Importance |
|---|---|
| **Laps remaining in the race** | **0.206** |
| **Pace loss vs. the stint's best lap** | **0.181** |
| **Tyre age** | **0.170** |
| Compound | 0.102 |
| Gap to car ahead | 0.096 |
| Gap to car behind | 0.080 |
| Position | 0.071 |
| Lap number | 0.065 |
| Stint number | 0.028 |

"Pace loss" is the only feature that is a live measurement rather than a count or
a clock. It is the tyre wear from Finding 2, measured in real time, and it ranks
second.

### Validation trap (Veracity talking point)

A standard random 5-fold split gives **3.90 laps**, which looks 22% better than
the honest score. Consecutive laps in the same stint are near-duplicates, so a
random split puts them in both training and test. **Report 4.99, not 3.90.**

### Tried and not kept

Adding circuit-history features (fitted inside each fold) gave MAE 5.05, no
better within the noise. The simpler model stays.

---

## 5. How much data does the finding need?

Source: `robustness.py` → `analysis5_power_robust.csv`

Method: repeatedly sample N races at random, test SOFT vs. HARD with the
within-race model from Finding 2, and record how often the effect is detected
(p < 0.05). 200 trials per point.

| Races | Stints | Telemetry rows | Detected |
|---|---|---|---|
| 2 | 91 | 1.4 M | **14%** |
| 5 | 224 | 3.5 M | 30% |
| 12 | 531 | 8.5 M | 40% |
| 16 | 719 | 11.4 M | 56% |
| 20 | 892 | 14.2 M | 66% |
| **30** | **1,337** | **21.3 M** | **83%** |
| 40 | 1,784 | 28.4 M | 97% |
| 59 | 2,632 | 41.9 M | 100% |

- **80% detection power needs ~30 races ≈ 21 million telemetry rows ≈ 6.5 GB.**
- A 2-race study (the original Analysis 2) had a **14%** chance of finding the
  effect.

> Note: `analysis5_power.csv` / `analysis5_results.txt` use the pooled test and
> report 80% power at 12 races. That test is inflated by track mix (see
> Finding 2) and overstates how early the signal appears. **Use
> `analysis5_power_robust.csv`.** The honest version supports the Big Data
> argument more strongly: roughly 2.5× more data is needed.

---

## Suggested poster text

**Problem.** A single F1 race produces 709,820 telemetry rows across 18
channels at 7.75 Hz per car. Over ten seasons that is over 500 million rows.
Can strategy signals be found in it, and how much data does that take?

**Finding 1: tyre wear is real but small.** Within the same race, soft and
medium tyres lose about 0.02 s/lap more than hards (p ≤ 0.002). Pooling
across tracks doubles the apparent effect. Scale alone isn't enough; the
comparison has to be designed correctly.

**Finding 2: signals need scale.** Detecting the tyre effect reliably takes
about 30 races (21 million rows). A 2-race study has a 14% chance of seeing it.

**Finding 3: the undercut is about the gap, not the tyres.** Overall success is
a coin flip (54%). But within 1 s it succeeds 72% of the time vs. 31% at
2–3 s (p = 2.8 × 10⁻⁶). Tyre-age advantage has no effect (p = 0.88).

**Finding 4: pit windows are predictable.** A random forest predicts the pit
lap to within 4.99 laps on unseen races, 19% better than the strongest
heuristic. Its top live signal is pace loss, i.e. real-time tyre wear.

**Lesson.** Random cross-validation overstated model accuracy by 22%, and
pooled comparison doubled the tyre effect. At this scale, getting the setup
right matters as much as the volume of data.

---

## Claims to avoid

| Don't write | Because |
|---|---|
| "Soft tyres degrade twice as fast as hards" | That's the pooled figure, inflated by track mix. Use +0.020 s/lap within race. |
| "Softs degrade faster than mediums" | Not separable (0.020 vs 0.017, CIs overlap). |
| "The undercut works 54% of the time" (without a CI) | 95% CI 45–63%; not different from chance. |
| "Tyre-age advantage drives the undercut" | Tested directly: OR 0.98, p = 0.88. |
| "MAE 3.90 laps" | Leaky validation; honest score is 4.99. |
| "80% power at 12 races" | Pooled test; within-race needs ~30. |
| Any R² value | 0.00–0.18; invites an easy attack on otherwise sound results. |
| "216 MB of telemetry" (without context) | Say "216 MB loaded naively, 88 MB typed." |

---

## Figures: status

All figures are drawn by `make_charts_v4.py` from the saved CSVs (no race
loading). Every plotted number is also written to `charts/charts_v4_values.txt`.
Print-resolution copies are in `charts/hires/`.

| Figure | Poster panel | Data | Status |
|---|---|---|---|
| `charts/chart4_tyre_within_race.png` | 04 Tyre wear | `analysis2_stint_slopes.csv` (within-race vs. pooled estimates) | On poster |
| `charts/chart5_power_robust.png` | 05 Signal needs scale | `analysis5_power_robust.csv`, with `analysis5_power.csv` (pooled) shown for comparison | On poster |
| `charts/chart6_undercut_gap.png` | 06 Undercut | `analysis3_undercuts.csv` (logistic model with 95% band, observed 1-s bins with Wilson CIs) | On poster |
| `diagram/architecture_v4.png` | 02 Pipeline | Cropped from `diagram/architecture.drawio.png`, with the wrong "152 GB" footer removed | On poster |

Feature importance (Finding 4) is reported as a table only; it has no chart.

## Reproduce

```
cd data
python analysis1_scale.py           # Finding: scale
python analysis2_degradation.py     # tyre slopes (slow: scans 66 races)
python analysis3_undercut.py        # undercut pairs (slow: scans 66 races)
python analysis4_model.py           # model (caches laps_dataset.csv)
python analysis4_model_v3.py        # stronger baselines
python analysis5_power.py           # pooled power curve (comparison only)
python robustness.py                # within-race tyre model, undercut regression, power curve
python make_charts_v4.py            # poster charts + architecture diagram
python make_poster_v6.py            # final/poster_A3_v6.pdf
```

Requires Python 3.11 with fastf1, pandas, scipy, scikit-learn, statsmodels.
The FastF1 cache (`data/cache/`, ~560 MB) makes re-runs fast.
