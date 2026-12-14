"""Analysis 2 - Tyre degradation by compound. (v2)

WHY THIS WAS REWRITTEN:
  v1 fitted two races. Silverstone gave SOFT +0.067 / MEDIUM +0.040 /
  HARD -0.006 s/lap off 12 / 22 / 3 stints, and Bahrain gave SOFT +0.068 /
  HARD +0.068. R2 ran 0.00 to 0.18 throughout. Two races cannot separate the
  compounds - the per-stint sample is far too small, and a 3-stint median is
  noise. v2 pools every dry race across three seasons so each compound gets
  hundreds of stints, and reports confidence intervals so the poster can say
  whether the difference is real.

METHOD (unchanged where it was already right):
  1. Fuel burn: cars lose ~100 kg over a race and gain ~0.03 s/lap doing it,
     which masks degradation. Lap times are normalised to a constant fuel load.
  2. Driver/stint pace: a pooled fit mixes fast and slow drivers, inflating
     scatter. Slopes are fitted WITHIN each driver-stint, then aggregated.
  3. Green-flag quick laps only; wet-compound laps excluded; wet races skipped.

OUTPUTS:
  analysis2_stint_slopes.csv  - one row per driver-stint. This is your chart data.
  analysis2_results.txt       - the summary table for the poster.
"""
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from scipy.stats import linregress, mannwhitneyu

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)

SLOPES_CSV = HERE / "analysis2_stint_slopes.csv"
RESULTS = HERE / "analysis2_results.txt"

SEASONS = (2022, 2023, 2024)
FUEL_EFFECT = 0.030
DRY = ('SOFT', 'MEDIUM', 'HARD')
MIN_STINT_LAPS = 5
WET_MAX = 0.10


def race_slopes(year, gp):
    """One row per driver-stint: compound, slope, laps used, tyre-age span."""
    s = fastf1.get_session(year, gp, 'R')
    s.load(telemetry=False)
    if s.weather_data['Rainfall'].mean() > WET_MAX:
        return None, None

    total_laps = s.laps['LapNumber'].max()

    # Diagnostic: how many laps exist on each compound BEFORE filtering.
    raw_counts = s.laps[s.laps['Compound'].isin(DRY)]['Compound'].value_counts()

    laps = s.laps.pick_quicklaps()
    laps = laps[laps['TrackStatus'].astype(str) == '1'].copy()
    laps['sec'] = laps['LapTime'].dt.total_seconds()
    laps['sec_fuel'] = laps['sec'] - FUEL_EFFECT * (total_laps - laps['LapNumber'])
    laps = laps[laps['Compound'].isin(DRY)]

    rows = []
    for (drv, stint), g in laps.groupby(['Driver', 'Stint']):
        if len(g) < MIN_STINT_LAPS or g['TyreLife'].nunique() < MIN_STINT_LAPS:
            continue
        fit = linregress(g['TyreLife'], g['sec_fuel'])
        rows.append({
            'race': f'{year} {gp}',
            'driver': drv,
            'stint': stint,
            'compound': g['Compound'].iloc[0],
            'slope': fit.slope,
            'r2': fit.rvalue ** 2,
            'laps': len(g),
            'age_min': int(g['TyreLife'].min()),
            'age_max': int(g['TyreLife'].max()),
        })

    kept = laps['Compound'].value_counts()
    diag = {'race': f'{year} {gp}'}
    for c in DRY:
        diag[f'{c.lower()}_raw'] = int(raw_counts.get(c, 0))
        diag[f'{c.lower()}_kept'] = int(kept.get(c, 0))
    return pd.DataFrame(rows), diag


def boot_ci(values, n=5000, seed=0):
    """Bootstrap 95% CI of the median."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    meds = [np.median(rng.choice(v, size=len(v), replace=True)) for _ in range(n)]
    return np.percentile(meds, 2.5), np.percentile(meds, 97.5)


all_rows, diags = [], []
for year in SEASONS:
    print(f"\nscanning {year}:")
    sched = fastf1.get_event_schedule(year, include_testing=False)
    for _, ev in sched.iterrows():
        gp = ev['EventName']
        try:
            d, diag = race_slopes(year, gp)
            if d is None:
                print(f"  {gp:26s} skipped - wet")
                continue
            all_rows.append(d)
            diags.append(diag)
            print(f"  {gp:26s} {len(d):3d} stints")
        except Exception as e:
            print(f"  {gp:26s} ERROR {type(e).__name__}")

df = pd.concat(all_rows, ignore_index=True)
diag_df = pd.DataFrame(diags)

lines = []


def say(msg=""):
    print(msg)
    lines.append(msg)


say("=== Analysis 2: tyre degradation, pooled across dry races ===")
say(f"{len(df)} driver-stints from {df['race'].nunique()} dry races, "
    f"{SEASONS[0]}-{SEASONS[-1]}")
say(f"fuel correction {FUEL_EFFECT} s/lap | min {MIN_STINT_LAPS} laps per stint")
say()
say(f"{'compound':9s} {'stints':>7s} {'median':>9s} {'95% CI':>18s} {'mean':>8s} {'IQR':>16s}")

summary = {}
for comp in DRY:
    d = df[df['compound'] == comp]
    if len(d) < 10:
        say(f"{comp:9s} {len(d):>7d}   too few stints")
        continue
    med = d['slope'].median()
    lo, hi = boot_ci(d['slope'].values)
    q1, q3 = d['slope'].quantile([0.25, 0.75])
    summary[comp] = d['slope'].values
    say(f"{comp:9s} {len(d):>7d} {med:>+9.3f} "
        f"{f'[{lo:+.3f}, {hi:+.3f}]':>18s} {d['slope'].mean():>+8.3f} "
        f"{f'[{q1:+.3f}, {q3:+.3f}]':>16s}")

say()
say("pairwise tests (Mann-Whitney U, two-sided):")
comps = list(summary)
for i in range(len(comps)):
    for j in range(i + 1, len(comps)):
        a, b = comps[i], comps[j]
        u = mannwhitneyu(summary[a], summary[b], alternative='two-sided')
        verdict = "DIFFERENT" if u.pvalue < 0.05 else "not distinguishable"
        say(f"  {a:7s} vs {b:7s}  p={u.pvalue:.4f}  -> {verdict}")

say()
say("--- MEDIUM-COMPOUND FILTER CHECK (the Bahrain n=0 question) ---")
tot_raw = {c: int(diag_df[f'{c.lower()}_raw'].sum()) for c in DRY}
tot_kept = {c: int(diag_df[f'{c.lower()}_kept'].sum()) for c in DRY}
for c in DRY:
    pct = 100 * tot_kept[c] / tot_raw[c] if tot_raw[c] else 0
    say(f"  {c:7s} {tot_raw[c]:6d} raw laps -> {tot_kept[c]:6d} kept ({pct:.0f}%)")
zero = diag_df[(diag_df['medium_raw'] > 20) & (diag_df['medium_kept'] == 0)]
if len(zero):
    say(f"  races where MEDIUM had >20 raw laps but 0 survived filtering: {len(zero)}")
    for _, r in zero.head(5).iterrows():
        say(f"    {r['race']}: {int(r['medium_raw'])} raw -> 0 kept")
    say("  -> pick_quicklaps() or the TrackStatus=='1' filter is over-cutting.")
else:
    say("  no race loses all its MEDIUM laps to filtering.")

df.to_csv(SLOPES_CSV, index=False)
RESULTS.write_text("\n".join(lines), encoding='utf-8')
say()
say(f"wrote {SLOPES_CSV.name} ({len(df)} stints) and {RESULTS.name}")
