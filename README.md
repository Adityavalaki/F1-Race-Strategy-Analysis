# F1 Race Strategy Analysis

**Big Data Analytics for real-time pit stop strategy in Formula 1.** This was a 7th-semester Big Data Analytics poster
project (202047803) at G H Patel College of Engineering & Technology, CVM University.

It uses FastF1 data from 59 dry races in the 2022–2024 seasons. A pit call takes about three seconds and rests on
effects smaller than lap-to-lap noise. The project asks how much data you need before those effects show up, and
whether the way you compare the data changes the answer.

![Final poster](final/print/BDA_Poster_A3_300dpi.png)

## Key findings

| Finding | Result |
|---|---|
| **Data scale** | One race produces 709,820 telemetry rows (18 channels, 7.75 Hz per car). Over ten seasons that is about 511 million rows: 155 GB loaded naively in pandas, or 63 GB with typed columns. |
| **Tyre wear is real but small** | Compared within the same race, soft and medium tyres lose about 0.02 s/lap more than hards (p ≤ 0.002). Pooling races from different circuits makes the soft effect look twice as large. |
| **The signal needs scale** | Detecting that tyre effect reliably (80% power) takes about 30 races, or 21 M rows. A two-race study catches it only 14% of the time. |
| **The undercut is about the gap** | Pitting first from within 1 s of the car ahead succeeds 72% of the time, against 31% from 2–3 s back (p = 2.8 × 10⁻⁶). A tyre-age edge of up to 4 laps made no difference (p = 0.88). |
| **Pit windows are predictable** | A random forest predicts the number of laps until the next pit stop to within 4.99 laps on races it never saw. That is 19% better than the strongest heuristic. A random cross-validation split would have overstated accuracy at 3.90 laps. |

The full numbers, methods, caveats and a list of claims to avoid are in [results.md](results.md).

## What the code does

All analysis runs offline in Python (pandas, scikit-learn, statsmodels) on data from the
[FastF1](https://github.com/theOehrly/Fast-F1) library. The Kafka → Parquet → Spark pipeline shown on the poster is a
design for ten-season scale. It is not deployed in this repository.

| Script (`data/`) | What it does | Output |
|---|---|---|
| `analysis1_scale.py` | Loads one race's telemetry (2024 British GP) and measures the row count, memory use, sampling rate and channels | `analysis1_per_driver.csv` |
| `analysis2_degradation.py` | Fits lap time against tyre age within each driver's stint, using green-flag laps corrected for fuel burn | `analysis2_stint_slopes.csv`, `analysis2_results.txt` |
| `analysis3_undercut.py` | Finds undercut attempts (B pits within 3 s behind A, and A pits 1–3 laps later) and scores whether each succeeded | `analysis3_undercuts.csv` |
| `analysis4_model.py` | Builds the lap dataset and trains a random forest to predict laps until the next pit stop, cross-validated by race | `laps_dataset.csv`, `analysis4_results.txt`, `analysis4_importance.csv` |
| `analysis4_model_v3.py` | Compares the model against stronger baselines, such as the circuit's own history | `analysis4_v3_results.txt`, `analysis4_v3_importance.csv` |
| `analysis5_power.py` | Power curve with the original pooled test, kept for comparison | `analysis5_power.csv`, `analysis5_results.txt` |
| `robustness.py` | Within-race tyre model with race fixed effects, logistic regression on undercut success, and a power curve from repeated race sampling | `robustness_results.txt`, `analysis5_power_robust.csv` |
| `make_charts_v4.py` | Draws the poster charts and crops the architecture diagram | `charts/*.png`, `charts/charts_v4_values.txt`, `diagram/architecture_v4.png` |
| `make_poster_v6.py` | Lays out the A3 poster in matplotlib | `final/poster_A3_v6.pdf` |
| `dATA.PY` | Early scratch version of `analysis1_scale.py` | Printed to the console |

The print files in `final/print/` (A0, A3 and an A2 Canva export) were produced from the v6 layout outside these
scripts.

## Repository layout

```
assets/        college logos used on the poster
charts/        poster charts (hires/ holds the print-resolution versions)
data/          analysis scripts and their CSV/TXT outputs
diagram/       pipeline architecture diagram
final/         generated poster PDF and the print exports
results.md     every number on the poster, with its source file
```

## Running it

Requirements: Python 3.11 with `fastf1`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`
and `pillow`.

```bash
cd data
python analysis1_scale.py          # data scale
python analysis2_degradation.py    # tyre slopes (slow: scans 66 races)
python analysis3_undercut.py       # undercut pairs (slow: scans 66 races)
python analysis4_model.py          # pit-window model; caches laps_dataset.csv
python analysis4_model_v3.py       # stronger baselines
python analysis5_power.py          # pooled power curve (comparison only)
python robustness.py               # within-race models and the robust power curve
python make_charts_v4.py           # charts
python make_poster_v6.py           # poster PDF
```

On first run, FastF1 downloads the race data into `data/cache/` (about 560 MB). That folder is gitignored. The CSV and
TXT outputs are committed, so you can rebuild the charts and poster without downloading anything.

## Data source

Timing and telemetry come from the [FastF1](https://github.com/theOehrly/Fast-F1) Python library (v3.8.3), which reads
the Formula 1 live-timing feed for 2022–2024. This is an unofficial student project. It is not affiliated with Formula 1.

## Author

Aditya J. Valaki, Department of Information Technology, GCET (CVM University)
