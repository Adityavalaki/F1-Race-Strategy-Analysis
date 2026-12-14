"""Analysis 4 - Model performance and feature importance. (v2)

CHANGES FROM v1:
  1. The built dataset is cached to laps_dataset.csv. Building it scans 66
     races and takes several minutes; without the cache you pay that cost on
     every re-run. Delete the CSV to force a rebuild.
  2. Every headline number is written to analysis4_results.txt, and feature
     importances to analysis4_importance.csv, so nothing lives only in a
     console window you will later close.
  3. CV_TREES is separate from FINAL_TREES. Cross-validation fits the forest
     5 times; 100 trees is enough to rank models, 200 only for the final fit.

Task: at any green-flag lap, predict LAPS UNTIL THIS DRIVER PITS.

Validation note: consecutive laps inside one stint are near-duplicates, so a
plain KFold puts sibling laps in train and test and the model memorises the
stint. All headline numbers use GroupKFold grouped by RACE; the leaky
KFold score is printed alongside to show the size of the illusion.

Baselines (a model without one means nothing):
  1. global mean   - predict the training mean of laps-to-pit
  2. fixed-stint   - assume every stint lasts N laps, predict N - tyre_life
"""
import os
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)

DATASET = HERE / "laps_dataset.csv"
RESULTS = HERE / "analysis4_results.txt"
IMPORTANCE = HERE / "analysis4_importance.csv"

SEASONS = (2022, 2023, 2024)
WET_MAX = 0.10
COMPOUND = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3}
FUEL_EFFECT = 0.030

CV_TREES = 100          # 5 fits during cross-validation
FINAL_TREES = 200       # 1 fit for feature importance
N_JOBS = os.cpu_count() or 1

FEATURES = ['tyre_life', 'compound', 'lap_number', 'laps_remaining',
            'position', 'stint', 'gap_ahead', 'gap_behind', 'pace_delta']


def build_race(year, gp):
    s = fastf1.get_session(year, gp, 'R')
    s.load(telemetry=False)
    if s.weather_data['Rainfall'].mean() > WET_MAX:
        return None

    laps = s.laps.copy()
    total = laps['LapNumber'].max()
    laps['sec'] = laps['LapTime'].dt.total_seconds()
    laps['t'] = laps['Time'].dt.total_seconds()

    # Gaps to the cars immediately ahead/behind on the same lap.
    laps = laps.sort_values(['LapNumber', 't'])
    laps['gap_ahead'] = laps.groupby('LapNumber')['t'].diff()
    laps['gap_behind'] = laps.groupby('LapNumber')['t'].diff(-1).abs()

    # Fuel-corrected pace, and how far off the driver's own stint best.
    laps['sec_fuel'] = laps['sec'] - FUEL_EFFECT * (total - laps['LapNumber'])
    laps['stint_best'] = laps.groupby(['Driver', 'Stint'])['sec_fuel'].cummin()
    laps['pace_delta'] = laps['sec_fuel'] - laps['stint_best']

    out = []
    for (drv, stint), g in laps.groupby(['Driver', 'Stint']):
        g = g.sort_values('LapNumber')
        pit = g[g['PitInTime'].notna()]
        if pit.empty:
            continue                      # final stint - never pits
        pit_lap = pit['LapNumber'].iloc[0]
        for _, r in g.iterrows():
            if r['LapNumber'] > pit_lap:
                continue
            if str(r['TrackStatus']) != '1':
                continue                  # decisions under SC are different
            if pd.isna(r['sec']) or pd.isna(r['TyreLife']):
                continue
            comp = COMPOUND.get(r['Compound'])
            if comp is None:
                continue                  # wet compound
            out.append({
                'race': f'{year} {gp}',
                'tyre_life': r['TyreLife'],
                'compound': comp,
                'lap_number': r['LapNumber'],
                'laps_remaining': total - r['LapNumber'],
                'position': r['Position'],
                'stint': stint,
                'gap_ahead': min(r['gap_ahead'], 60) if pd.notna(r['gap_ahead']) else 60,
                'gap_behind': min(r['gap_behind'], 60) if pd.notna(r['gap_behind']) else 60,
                'pace_delta': r['pace_delta'] if pd.notna(r['pace_delta']) else 0.0,
                'y': pit_lap - r['LapNumber'],
            })
    return pd.DataFrame(out)


def build_all():
    frames = []
    for year in SEASONS:
        print(f"\nbuilding {year}:")
        sched = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in sched.iterrows():
            gp = ev['EventName']
            try:
                d = build_race(year, gp)
                if d is None:
                    print(f"  {gp:26s} skipped - wet")
                else:
                    frames.append(d)
                    print(f"  {gp:26s} {len(d):5d} laps")
            except Exception as e:
                print(f"  {gp:26s} ERROR {type(e).__name__}")
    return pd.concat(frames, ignore_index=True).dropna()


# --- load or build -----------------------------------------------------
if DATASET.exists():
    df = pd.read_csv(DATASET)
    print(f"loaded cached dataset: {DATASET.name} ({len(df):,} rows)")
    print("delete this file to force a rebuild")
else:
    df = build_all()
    df.to_csv(DATASET, index=False)
    print(f"\nwrote {DATASET.name} ({len(df):,} rows)")

X, y, groups = df[FEATURES], df['y'], df['race']

lines = []


def say(msg=""):
    print(msg)
    lines.append(msg)


say("=== Analysis 4: predicting laps-until-pit ===")
say(f"{len(df):,} green-flag laps from {df['race'].nunique()} dry races, "
    f"{len(FEATURES)} features")
say(f"target: mean {y.mean():.1f}, median {y.median():.0f}, max {y.max():.0f} laps")
say(f"cores in use: {N_JOBS}")

cv_model = RandomForestRegressor(n_estimators=CV_TREES, min_samples_leaf=5,
                                 random_state=0, n_jobs=N_JOBS)

gkf = GroupKFold(n_splits=5)
say("\nrunning GroupKFold cross-validation (this is the slow part)...")
scores = -cross_val_score(cv_model, X, y, cv=gkf, groups=groups,
                          scoring='neg_mean_absolute_error')
say("running leaky KFold for comparison...")
leaky = -cross_val_score(cv_model, X, y, cv=KFold(5, shuffle=True, random_state=0),
                         scoring='neg_mean_absolute_error')

# Baseline 1: predict the training-fold mean.
b_mean = []
for tr, te in gkf.split(X, y, groups):
    b_mean.append(np.abs(y.iloc[te] - y.iloc[tr].mean()).mean())

# Baseline 2: every stint is N laps long -> N - tyre_life laps remain.
b_fix = []
for tr, te in gkf.split(X, y, groups):
    n_lap = (df.iloc[tr]['tyre_life'] + df.iloc[tr]['y']).median()
    pred = (n_lap - df.iloc[te]['tyre_life']).clip(lower=0)
    b_fix.append(np.abs(y.iloc[te] - pred).mean())

say()
say("--- POSTER NUMBERS ---")
say(f"MAE {scores.mean():.2f} +/- {scores.std():.2f} laps   (GroupKFold by race)")
say(f"    per-fold: {', '.join(f'{s:.2f}' for s in scores)}")
say(f"    versus {np.mean(b_mean):.2f} laps for a global-mean baseline")
say(f"    versus {np.mean(b_fix):.2f} laps for a fixed-stint-length heuristic")
say(f"    ({leaky.mean():.2f} laps under a leaky plain KFold - do not report this)")
improve = 100 * (1 - scores.mean() / np.mean(b_fix))
say(f"    improvement over the fixed-lap heuristic: {improve:.0f}%")
say(f"    leakage inflation: {100 * (1 - leaky.mean() / scores.mean()):.0f}% "
    f"better than honest - use as a veracity talking point")

say("\nfitting final model for feature importance...")
final = RandomForestRegressor(n_estimators=FINAL_TREES, min_samples_leaf=5,
                              random_state=0, n_jobs=N_JOBS)
final.fit(X, y)
imp = pd.Series(final.feature_importances_, index=FEATURES).sort_values(ascending=False)

say("\nfeature importance:")
for f, v in imp.items():
    say(f"  {f:16s} {v:.3f}")
say("\ntop 3: " + ", ".join(imp.head(3).index))

imp.rename('importance').rename_axis('feature').to_csv(IMPORTANCE)
RESULTS.write_text("\n".join(lines), encoding='utf-8')
print(f"\nwrote {RESULTS.name} and {IMPORTANCE.name}")
