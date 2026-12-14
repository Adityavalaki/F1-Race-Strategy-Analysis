"""Analysis 4 - Model performance, v3 (improvements over v2).

Reads laps_dataset.csv (built by analysis4_model.py) - no race loading.

WHAT v3 ADDS:
  1. Stronger baselines. v2 only beat a heuristic that ignores compound and
     circuit. A strategist knows both, so the model must beat those too:
       - fixed stint per compound   (median stint length for this compound)
       - circuit history            (median stint length for this circuit
                                     and compound in OTHER seasons)
  2. Circuit-history features, computed inside each training fold only, so
     the test race never contributes to its own encoding (no leakage). With
     GroupKFold by race, the same circuit in other years stays in training -
     which mirrors reality: teams know last year's strategy at this track.
  3. Gradient boosting (HistGradientBoosting) alongside the random forest.

Everything is GroupKFold by race, same folds for every model and baseline.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
DATASET = HERE / "laps_dataset.csv"
RESULTS = HERE / "analysis4_v3_results.txt"
IMPORTANCE = HERE / "analysis4_v3_importance.csv"

N_JOBS = os.cpu_count() or 1
BASE = ['tyre_life', 'compound', 'lap_number', 'laps_remaining',
        'position', 'stint', 'gap_ahead', 'gap_behind', 'pace_delta']
HIST = ['hist_stint_len', 'hist_remaining', 'lap_frac']

df = pd.read_csv(DATASET)
df['circuit'] = df['race'].str[5:]
df['stint_len'] = df['tyre_life'] + df['y']      # tyre age when the stop came
df['lap_frac'] = df['lap_number'] / (df['lap_number'] + df['laps_remaining'])
y, groups = df['y'], df['race']


def add_history(train, test):
    """Circuit+compound stint-length history, from the training fold only."""
    by_cc = train.groupby(['circuit', 'compound'])['stint_len'].median()
    by_c = train.groupby('compound')['stint_len'].median()
    out = []
    for part in (train, test):
        p = part.copy()
        key = list(zip(p['circuit'], p['compound']))
        p['hist_stint_len'] = [by_cc.get(k, np.nan) for k in key]
        p['hist_stint_len'] = p['hist_stint_len'].fillna(p['compound'].map(by_c))
        p['hist_remaining'] = p['hist_stint_len'] - p['tyre_life']
        out.append(p)
    return out


def rf():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                 random_state=0, n_jobs=N_JOBS)


def hgb():
    return HistGradientBoostingRegressor(loss='absolute_error', max_iter=400,
                                         learning_rate=0.05, random_state=0)


MODELS = {
    'RF, v2 features':          (rf, BASE),
    'RF, + circuit history':    (rf, BASE + HIST),
    'HGB, + circuit history':   (hgb, BASE + HIST),
}
BASELINES = ['global mean', 'fixed stint (all)', 'fixed stint per compound',
             'circuit history']

err = {k: [] for k in list(MODELS) + BASELINES}
imps = []
gkf = GroupKFold(n_splits=5)
for fold, (tr, te) in enumerate(gkf.split(df, y, groups), 1):
    train, test = add_history(df.iloc[tr], df.iloc[te])
    yt = test['y']

    def mae(pred):
        return float(np.abs(yt - pred).mean())

    err['global mean'].append(mae(train['y'].mean()))
    err['fixed stint (all)'].append(
        mae((train['stint_len'].median() - test['tyre_life']).clip(lower=0)))
    per_comp = train.groupby('compound')['stint_len'].median()
    err['fixed stint per compound'].append(
        mae((test['compound'].map(per_comp) - test['tyre_life']).clip(lower=0)))
    err['circuit history'].append(mae(test['hist_remaining'].clip(lower=0)))

    for name, (make, feats) in MODELS.items():
        m = make().fit(train[feats], train['y'])
        err[name].append(mae(m.predict(test[feats])))
        if name == 'RF, + circuit history':
            imps.append(pd.Series(m.feature_importances_, index=feats))
    print(f"fold {fold} done")

lines = []


def say(msg=""):
    print(msg)
    lines.append(msg)


say("=== Analysis 4 v3: predicting laps-until-pit ===")
say(f"{len(df):,} green-flag laps, {df['race'].nunique()} dry races, "
    f"{df['circuit'].nunique()} circuits, GroupKFold(5) by race")
say()
say(f"{'method':28s} {'MAE':>6s} {'+/-':>6s}   per-fold")
for k in BASELINES + list(MODELS):
    v = np.array(err[k])
    tag = 'baseline' if k in BASELINES else 'model'
    say(f"{k:28s} {v.mean():6.2f} {v.std():6.2f}   "
        f"{', '.join(f'{x:.2f}' for x in v)}   [{tag}]")

best_model = min(MODELS, key=lambda k: np.mean(err[k]))
best_base = min(BASELINES, key=lambda k: np.mean(err[k]))
bm, bb = np.mean(err[best_model]), np.mean(err[best_base])
say()
say("--- POSTER NUMBERS ---")
say(f"best model:    {best_model}  MAE {bm:.2f} +/- {np.std(err[best_model]):.2f} laps")
say(f"best baseline: {best_base}  MAE {bb:.2f} laps")
say(f"improvement over the STRONGEST baseline: {100 * (1 - bm / bb):.0f}%")
say(f"improvement over the v2 fixed-stint heuristic: "
    f"{100 * (1 - bm / np.mean(err['fixed stint (all)'])):.0f}%")
wins = sum(a < b for a, b in zip(err[best_model], err[best_base]))
say(f"model beats the strongest baseline in {wins}/5 folds")

imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
say()
say("feature importance (RF + circuit history, mean over folds):")
for f, v in imp.items():
    say(f"  {f:16s} {v:.3f}")

imp.rename('importance').rename_axis('feature').to_csv(IMPORTANCE)
RESULTS.write_text("\n".join(lines), encoding='utf-8')
print(f"\nwrote {RESULTS.name} and {IMPORTANCE.name}")
