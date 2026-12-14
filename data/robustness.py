"""Robustness checks for Analyses 2 and 3.

Reads the saved CSVs only (no race loading) - runs in seconds.

A2: the pooled compound comparison in analysis2_degradation.py mixes
    circuits. Soft share of stints ranges from 0% to 70% by race, so a
    pooled soft-vs-hard gap is partly a track-vs-track gap. Here the
    compound effect is estimated WITHIN races (race fixed effects) and
    within stint number, with race-clustered standard errors.
    Stint length is deliberately NOT controlled: teams pit early because
    tyres fade, so stint length is an outcome of degradation, and
    controlling for it would absorb the effect being measured.

    Also reported: slopes without the fuel correction. Within a stint,
    tyre age and lap number both rise by 1 per lap, so the fuel correction
    adds exactly FUEL_EFFECT to every slope. Absolute degradation depends
    on that assumption; compound DIFFERENCES do not.

A3: logistic regression of undercut success on gap, tyre-age delta, lag
    and pit loss jointly, race-clustered SEs, so each effect is estimated
    holding the others fixed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "robustness_results.txt"
FUEL_EFFECT = 0.030
OUT_OF_SEQ = 4

lines = []


def say(msg=""):
    print(msg)
    lines.append(msg)


def race_codes(frame):
    return frame['race'].astype('category').cat.codes


# ---------------------------------------------------------------- A2
d = pd.read_csv(HERE / "analysis2_stint_slopes.csv")
d['circuit'] = d['race'].str[5:]
d['compound'] = pd.Categorical(d['compound'], ['HARD', 'MEDIUM', 'SOFT'])
lo, hi = d['slope'].quantile([0.01, 0.99])
t = d[(d['slope'] >= lo) & (d['slope'] <= hi)].copy()

say("=== A2 robustness: compound effect on degradation (s/lap vs HARD) ===")
say(f"{len(t)} stints after trimming the top/bottom 1% of slopes")
say()
specs = [
    ("pooled (as in analysis2_results.txt)", "slope ~ compound"),
    ("+ circuit fixed effects", "slope ~ compound + C(circuit)"),
    ("+ race fixed effects", "slope ~ compound + C(race)"),
    ("+ race FE + stint number  [HEADLINE]", "slope ~ compound + C(race) + C(stint)"),
]
say(f"{'specification':40s} {'SOFT-HARD':>22s} {'MEDIUM-HARD':>22s}")
for label, formula in specs:
    m = smf.ols(formula, t).fit(cov_type='cluster',
                                cov_kwds={'groups': race_codes(t)})
    cells = []
    for k in ('compound[T.SOFT]', 'compound[T.MEDIUM]'):
        cells.append(f"{m.params[k]:+.4f} (p={m.pvalues[k]:.3f})")
    say(f"{label:40s} {cells[0]:>22s} {cells[1]:>22s}")
    if 'HEADLINE' in label:
        head, ci = m, m.conf_int()

say()
say("headline estimate, 95% CI (race-clustered):")
for k, lbl in (('compound[T.SOFT]', 'SOFT - HARD'),
               ('compound[T.MEDIUM]', 'MEDIUM - HARD')):
    say(f"  {lbl:14s} {head.params[k]:+.4f} s/lap  "
        f"[{ci.loc[k, 0]:+.4f}, {ci.loc[k, 1]:+.4f}]  p={head.pvalues[k]:.3f}")

say()
say(f"median slope with and without the {FUEL_EFFECT} s/lap fuel correction:")
for c in ('SOFT', 'MEDIUM', 'HARD'):
    med = d.loc[d['compound'] == c, 'slope'].median()
    say(f"  {c:7s} corrected {med:+.3f}   raw {med - FUEL_EFFECT:+.3f}")

# ---------------------------------------------------------------- A3
u = pd.read_csv(HERE / "analysis3_undercuts.csv")
u = u[u['tyre_age_delta'].abs() <= OUT_OF_SEQ].dropna(subset=['pit_loss']).copy()
u['success'] = u['success'].astype(int)
lg = smf.logit("success ~ gap_before + tyre_age_delta + lag + pit_loss", u).fit(
    disp=0, cov_type='cluster', cov_kwds={'groups': race_codes(u)})
ci = lg.conf_int()

say()
say(f"=== A3 robustness: logistic regression, {len(u)} undercut attempts "
    f"(gap <= 3s), race-clustered SE ===")
say(f"{'predictor':16s} {'odds ratio':>10s} {'95% CI':>16s} {'p':>8s}   per unit")
units = {'gap_before': '+1 s gap', 'tyre_age_delta': '+1 lap older',
         'lag': '+1 lap later', 'pit_loss': '+1 s in pits'}
for k in units:
    say(f"{k:16s} {np.exp(lg.params[k]):>10.2f} "
        f"{f'[{np.exp(ci.loc[k, 0]):.2f}, {np.exp(ci.loc[k, 1]):.2f}]':>16s} "
        f"{lg.pvalues[k]:>8.4f}   {units[k]}")

say()
say("predicted success by gap (other predictors at their median):")
base = u[['tyre_age_delta', 'lag', 'pit_loss']].median().to_dict()
for g in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    p = lg.predict(pd.DataFrame([{**base, 'gap_before': g}])).iloc[0]
    say(f"  {g:.1f}s  {p:.0%}")

# ---------------------------------------------------------------- A5
# analysis5_power.py tests the POOLED soft-vs-hard difference, which A2 shows
# is inflated by track mix. Same resampling, but with the within-race
# estimator: detected = SOFT coefficient positive and p < ALPHA in a
# race + stint fixed-effects regression.
RACE_COUNTS = [2, 3, 5, 8, 12, 16, 20, 30, 40, 59]
TRIALS, ALPHA = 200, 0.05
ROWS_PER_RACE, MB_PER_RACE = 709_820, 215.6
rng = np.random.default_rng(0)
races = t['race'].unique()

say()
say("=== A5 robustness: detection power, within-race estimator ===")
say(f"SOFT vs HARD, race + stint fixed effects, HC1 SE, alpha={ALPHA}, "
    f"{TRIALS} trials per point")
say(f"{'races':>6} {'stints':>8} {'telemetry rows':>16} {'detected':>10}")
power = []
for n in RACE_COUNTS:
    hits, sizes = 0, []
    for _ in range(TRIALS if n < len(races) else 1):
        sub = t[t['race'].isin(rng.choice(races, size=n, replace=False))]
        sizes.append(len(sub))
        if (sub['compound'] == 'SOFT').sum() < 3 or (sub['compound'] == 'HARD').sum() < 3:
            continue
        try:
            m = smf.ols("slope ~ compound + C(race) + C(stint)", sub).fit(cov_type='HC1')
            k = 'compound[T.SOFT]'
            hits += int(m.params[k] > 0 and m.pvalues[k] < ALPHA)
        except Exception:
            pass
    rate = 100 * hits / (TRIALS if n < len(races) else 1)
    power.append({'races': n, 'stints': int(np.median(sizes)),
                  'telemetry_rows': n * ROWS_PER_RACE,
                  'telemetry_gb': round(n * MB_PER_RACE / 1000, 2),
                  'detection_rate_pct': round(rate, 1)})
    say(f"{n:>6} {power[-1]['stints']:>8} {n * ROWS_PER_RACE:>16,} {rate:>9.0f}%")

power = pd.DataFrame(power)
power.to_csv(HERE / "analysis5_power_robust.csv", index=False)
say()
for target in (50, 80):
    hit = power[power['detection_rate_pct'] >= target]
    if len(hit):
        r = hit.iloc[0]
        say(f"{target}% power needs >= {int(r['races'])} races "
            f"({int(r['telemetry_rows']):,} telemetry rows, {r['telemetry_gb']:.1f} GB)")
    else:
        say(f"{target}% power not reached with {max(RACE_COUNTS)} races")

RESULTS.write_text("\n".join(lines), encoding='utf-8')
print(f"\nwrote {RESULTS.name} and analysis5_power_robust.csv")
