"""Analysis 3 - Undercut success rate.

An undercut: a driver pits BEFORE the rival directly ahead, betting that
fresh-tyre pace over the next 1-3 laps beats the rival's track position.

Detection, for every green-flag pit stop by driver B on lap L:
  - find rival A ahead of B at the end of lap L-1, within GAP_MAX seconds
  - require A to pit LAG_MIN..LAG_MAX laps later (also green flag)
  - settle SETTLE laps after A's stop, then ask: is B now ahead of A?

Excluded: safety-car stops (a different strategic event), and pairs whose
tyre ages differ by more than OUT_OF_SEQ laps (different strategies, so
pitting first is not an undercut attempt).
"""
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)

SEASONS = (2022, 2023, 2024)
GAP_MAX = 3.0      # collected out to 3s; headline reported at <=2s
GAP_HEAD = 2.0
LAG_MIN, LAG_MAX = 1, 3
SETTLE = 2         # laps after the rival's stop before judging
WET_MAX = 0.10     # skip races with more rain than this
OUT_OF_SEQ = 4     # |tyre-age delta| above this = not an undercut


def race_undercuts(year, gp):
    s = fastf1.get_session(year, gp, 'R')
    s.load(telemetry=False)

    if s.weather_data['Rainfall'].mean() > WET_MAX:
        print(f"  {gp:26s} skipped - wet")
        return []

    laps = s.laps
    idx = laps.set_index(['Driver', 'LapNumber'])
    t = idx['Time'].dt.total_seconds().to_dict()
    pos = idx['Position'].to_dict()
    life = idx['TyreLife'].to_dict()
    status = idx['TrackStatus'].astype(str).to_dict()

    stops = laps[laps['PitInTime'].notna()][['Driver', 'LapNumber']]
    pit_lap = {d: sorted(g['LapNumber'].tolist())
               for d, g in stops.groupby('Driver')}

    out = []
    for _, row in stops.iterrows():
        B, L = row['Driver'], row['LapNumber']
        prev = L - 1
        if status.get((B, L)) != '1':
            continue
        if (B, prev) not in t:
            continue

        for A in pit_lap:
            if A == B:
                continue
            later = [pl for pl in pit_lap[A] if LAG_MIN <= pl - L <= LAG_MAX]
            if not later:
                continue
            La = later[0]
            if status.get((A, La)) != '1':
                continue
            if (A, prev) not in t:
                continue

            gap = t[(B, prev)] - t[(A, prev)]
            if not (0 < gap <= GAP_MAX):
                continue
            if not (pos.get((A, prev), 99) < pos.get((B, prev), 99)):
                continue

            settle = La + SETTLE
            if (A, settle) not in pos or (B, settle) not in pos:
                continue

            pin = idx.loc[(B, L), 'PitInTime']
            pout = idx.loc[(B, L + 1), 'PitOutTime'] if (B, L + 1) in t else pd.NaT
            loss = ((pout - pin).total_seconds()
                    if pd.notna(pout) and pd.notna(pin) else np.nan)

            out.append({
                'race': f'{year} {gp}', 'attacker': B, 'defender': A,
                'lap': int(L), 'lag': int(La - L), 'gap_before': round(gap, 3),
                'tyre_age_delta': life.get((A, prev), np.nan) - life.get((B, prev), np.nan),
                'pit_loss': loss,
                'success': bool(pos[(B, settle)] < pos[(A, settle)]),
            })
    print(f"  {gp:26s} {len(out):2d} attempts")
    return out


rows = []
for year in SEASONS:
    print()
    print(f"scanning {year}:")
    sched = fastf1.get_event_schedule(year, include_testing=False)
    for _, ev in sched.iterrows():
        gp = ev['EventName']
        try:
            rows += race_undercuts(year, gp)
        except Exception as e:
            print(f"  {gp:26s} ERROR {type(e).__name__}")

raw = pd.DataFrame(rows).drop_duplicates(
    subset=['race', 'attacker', 'defender', 'lap'])
raw['out_of_sequence'] = raw['tyre_age_delta'].abs() > OUT_OF_SEQ

# Headline population: genuine undercuts, within 2s, same strategy phase.
df = raw[(~raw['out_of_sequence']) & (raw['gap_before'] <= GAP_HEAD)]

n, k = len(df), int(df['success'].sum())
print()
print("=== Analysis 3: undercut success, " + str(SEASONS[0]) + "-" + str(SEASONS[-1]) + " dry races ===")
print(f"detected {len(raw)} pit-stop pairs; {int(raw['out_of_sequence'].sum())} dropped as out-of-sequence, "
      f"{int((~raw['out_of_sequence'] & (raw['gap_before'] > GAP_HEAD)).sum())} beyond {GAP_HEAD}s")
print(f"The undercut succeeded in {k} of {n} cases ({k/n:.0%})")


def bucket(label, d):
    if len(d):
        print(f"  {label:22s} {int(d['success'].sum()):3d}/{len(d):3d} ({d['success'].mean():.0%})")


print()
print("by tyre-age delta (defender's tyre relative to attacker's):")
bucket('defender fresher', df[df['tyre_age_delta'] < 0])
bucket('identical age', df[df['tyre_age_delta'] == 0])
bucket('older by 1-3 laps', df[(df['tyre_age_delta'] >= 1) & (df['tyre_age_delta'] <= 3)])
bucket(f'older by {OUT_OF_SEQ}+ laps', raw[raw['tyre_age_delta'] >= OUT_OF_SEQ])

print()
print("by gap before the stop:")
for lo, hi in [(0, 1.0), (1.0, 2.0), (2.0, 3.0)]:
    bucket(f'{lo:.1f}-{hi:.1f}s',
           raw[(~raw['out_of_sequence']) & (raw['gap_before'] > lo) & (raw['gap_before'] <= hi)])

print()
print("by pit loss (attacker's pit-lane time):")
med = df['pit_loss'].median()
bucket(f'fast (<={med:.1f}s)', df[df['pit_loss'] <= med])
bucket(f'slow (>{med:.1f}s)', df[df['pit_loss'] > med])

print()
print("by lag (laps later the defender pitted):")
for lag in (1, 2, 3):
    bucket(f'+{lag} lap', df[df['lag'] == lag])

out = Path(__file__).resolve().parent / "analysis3_undercuts.csv"
try:
    raw.to_csv(out, index=False)
    print()
    print(f"wrote {out.name} ({len(raw)} rows)")
except PermissionError:
    alt = out.with_name(f"{out.stem}_new.csv")
    raw.to_csv(alt, index=False)
    print()
    print(f"{out.name} is LOCKED - wrote {alt.name} instead")
