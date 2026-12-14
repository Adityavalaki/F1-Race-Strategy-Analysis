"""Analysis 5 - How much data does the finding need? (NEW)

This is the analysis that turns the project into a Big Data poster rather
than a machine-learning poster.

Analysis 2 v1 used 2 races. It found nothing: SOFT +0.067 / MEDIUM +0.040 /
HARD -0.006 s/lap, R2 between 0.00 and 0.18, no separation.
Analysis 2 v2 used 59 races. It found a clean, monotonic, highly significant
ordering: SOFT +0.065 > MEDIUM +0.041 > HARD +0.032 s/lap, all pairs p<0.0001.

Same method. Same code. Only the data volume changed.

This script quantifies that. It repeatedly draws a random subset of N races,
tests SOFT vs HARD degradation, and records how often the effect is detected
at p<0.05. The output is a detection-power curve: the minimum data volume
required before the strategic signal becomes visible at all.

Input:  analysis2_stint_slopes.csv  (produced by analysis2_degradation.py v2)
Output: analysis5_power.csv         (chart data)
        analysis5_results.txt       (poster numbers)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
SLOPES = HERE / "analysis2_stint_slopes.csv"
POWER_CSV = HERE / "analysis5_power.csv"
RESULTS = HERE / "analysis5_results.txt"

RACE_COUNTS = [1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 59]
TRIALS = 300
ALPHA = 0.05
PAIR = ('SOFT', 'HARD')
SEED = 0

# Rows of telemetry per race, measured in Analysis 1 (2024 Silverstone).
ROWS_PER_RACE = 709_820
MB_PER_RACE = 215.6

df = pd.read_csv(SLOPES)
races = df['race'].unique()
rng = np.random.default_rng(SEED)

lines = []


def say(msg=""):
    print(msg)
    lines.append(msg)


say("=== Analysis 5: detection power vs data volume ===")
say(f"source: {len(df)} driver-stints from {len(races)} dry races")
say(f"test: {PAIR[0]} vs {PAIR[1]} degradation slope, Mann-Whitney U, "
    f"alpha={ALPHA}, {TRIALS} trials per point")
say()
say(f"{'races':>6} {'stints':>8} {'telemetry rows':>16} {'detected':>10} {'median p':>10}")

out = []
for n in RACE_COUNTS:
    hits, ps, sizes = [], [], []
    for _ in range(TRIALS):
        sel = rng.choice(races, size=n, replace=False)
        sub = df[df['race'].isin(sel)]
        a = sub[sub['compound'] == PAIR[0]]['slope'].values
        b = sub[sub['compound'] == PAIR[1]]['slope'].values
        sizes.append(len(sub))
        if len(a) < 3 or len(b) < 3:
            hits.append(0)
            ps.append(1.0)
            continue
        p = mannwhitneyu(a, b, alternative='two-sided').pvalue
        ps.append(p)
        hits.append(1 if p < ALPHA else 0)

    rate = 100 * np.mean(hits)
    stints = int(np.median(sizes))
    rows = n * ROWS_PER_RACE
    out.append({
        'races': n,
        'stints': stints,
        'telemetry_rows': rows,
        'telemetry_gb': round(n * MB_PER_RACE / 1024, 2),
        'detection_rate_pct': round(rate, 1),
        'median_p': float(np.median(ps)),
    })
    say(f"{n:>6} {stints:>8} {rows:>16,} {rate:>9.0f}% {np.median(ps):>10.4f}")

power = pd.DataFrame(out)
power.to_csv(POWER_CSV, index=False)

# Smallest race count reaching 80% and 95% power.
say()
for target in (80, 95):
    hit = power[power['detection_rate_pct'] >= target]
    if len(hit):
        r = hit.iloc[0]
        say(f"{target}% detection power needs >= {int(r['races'])} races "
            f"({int(r['stints'])} stints, {int(r['telemetry_rows']):,} telemetry rows, "
            f"{r['telemetry_gb']:.1f} GB)")
    else:
        say(f"{target}% detection power not reached within {max(RACE_COUNTS)} races")

two = power[power['races'] == 2]
if len(two):
    say()
    say(f"the original 2-race analysis had only a "
        f"{two.iloc[0]['detection_rate_pct']:.0f}% chance of detecting the effect")
    say("it found nothing - that was a data volume failure, not a method failure")

RESULTS.write_text("\n".join(lines), encoding='utf-8')
say()
say(f"wrote {POWER_CSV.name} and {RESULTS.name}")