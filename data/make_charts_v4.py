"""make_charts_v4.py - the three poster-v4 charts, plus the diagram fix.

Reads only saved CSVs in this folder (no race loading), runs in seconds.

  chart4_tyre_within_race.png  Extra wear vs HARD: pooled across circuits
                               vs within the same race (robustness.py spec).
  chart5_power_robust.png      Detection power vs races: within-race test
                               (analysis5_power_robust.csv) against the
                               pooled test it replaces (analysis5_power.csv).
  chart6_undercut_gap.png      Undercut success vs gap: logistic model with
                               a 95% band, plus observed 1-s bins with
                               Wilson intervals.
  ../diagram/architecture_v4.png
                               The draw.io export with its footer line
                               removed. That line said "152 GB", a unit slip
                               (decimal MB divided by 1024); the correct
                               figure, 155 GB, is on the poster itself.

Every number drawn is also written to charts_v4_values.txt.

Figures are built at their exact print size (no tight bbox), so a 9 pt
label prints at 9 pt when the PNG is placed 123 mm wide on the A3 poster.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from PIL import Image
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

MM = 1 / 25.4
W_MM = 123.0                       # panel inner width on the poster
RED = '#E10600'
RED_BAND = '#F7C9C7'
GREY = '#8A9099'
INK = '#16181D'
MUTED = '#6B7076'
GRID = '#E3E5E8'
OUT_OF_SEQ = 4

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': INK, 'ytick.color': INK,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'savefig.transparent': True,
})

log = []


def note(msg=""):
    print(msg)
    log.append(msg)


def figure(h_mm, left, right, bottom, top):
    """Figure at exact print size; margins in mm."""
    fig = plt.figure(figsize=(W_MM * MM, h_mm * MM), dpi=300)
    ax = fig.add_axes([left / W_MM, bottom / h_mm,
                       1 - (left + right) / W_MM, 1 - (bottom + top) / h_mm])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return fig, ax


# ======================================================================
# chart 4 - tyre wear: pooled vs within-race
# ======================================================================
d = pd.read_csv(HERE / "analysis2_stint_slopes.csv")
d['compound'] = pd.Categorical(d['compound'], ['HARD', 'MEDIUM', 'SOFT'])
lo, hi = d['slope'].quantile([0.01, 0.99])
t = d[(d['slope'] >= lo) & (d['slope'] <= hi)].copy()
groups = t['race'].astype('category').cat.codes


def fit(formula):
    m = smf.ols(formula, t).fit(cov_type='cluster', cov_kwds={'groups': groups})
    ci = m.conf_int()
    return {c: (m.params[f'compound[T.{c}]'], ci.loc[f'compound[T.{c}]', 0],
                ci.loc[f'compound[T.{c}]', 1], m.pvalues[f'compound[T.{c}]'])
            for c in ('SOFT', 'MEDIUM')}


pooled = fit("slope ~ compound")
within = fit("slope ~ compound + C(race) + C(stint)")

note("=== chart 4: extra wear vs HARD (s/lap), race-clustered 95% CI ===")
note(f"{len(t)} stints after 1% trim")
for c in ('SOFT', 'MEDIUM'):
    for lbl, r in (('pooled', pooled[c]), ('within race', within[c])):
        note(f"  {c:6s} {lbl:12s} {r[0]:+.4f}  [{r[1]:+.4f}, {r[2]:+.4f}]  p={r[3]:.4f}")
note(f"  pooled / within, SOFT: {pooled['SOFT'][0] / within['SOFT'][0]:.2f}x")

fig, ax = figure(36, left=29, right=4.5, bottom=10.5, top=7.5)
rows = [('SOFT', 'Soft vs hard', 1.0), ('MEDIUM', 'Medium vs hard', 0.0)]
OFF = 0.19
for c, label, y in rows:
    for r, dy, filled in ((pooled[c], +OFF, False), (within[c], -OFF, True)):
        col = RED if filled else GREY
        ax.plot([r[1], r[2]], [y + dy] * 2, color=col, lw=2.0 if filled else 1.4,
                ls='-' if filled else (0, (3, 2)), solid_capstyle='butt', zorder=3)
        ax.plot(r[0], y + dy, 'o', ms=6 if filled else 5.5,
                mfc=col if filled else 'white', mec=col, mew=1.5, zorder=4)
        ax.text(r[2] + 0.0019, y + dy, f"{r[0]:+.3f}", va='center', ha='left',
                fontsize=8.5, color=INK if filled else MUTED,
                weight='bold' if filled else 'normal')
ax.set_yticks([y for _, _, y in rows])
ax.set_yticklabels([lbl for _, lbl, _ in rows], fontsize=9)
ax.tick_params(axis='y', length=0)
ax.set_ylim(-0.55, 1.55)
ax.set_xlim(0, 0.071)
ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
ax.set_xticklabels(['0', '0.01', '0.02', '0.03', '0.04', '0.05', '0.06', '0.07'])
ax.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
ax.set_axisbelow(True)
ax.spines['left'].set_visible(False)
ax.set_xlabel('Extra wear vs the hard tyre (s per lap), 95% CI', fontsize=8.5,
              labelpad=3)
h1, = ax.plot([], [], 'o-', color=RED, mfc=RED, mec=RED, ms=6, lw=2.0)
h2, = ax.plot([], [], 'o', color=GREY, mfc='white', mec=GREY, ms=5.5, mew=1.5,
              ls=(0, (3, 2)), lw=1.4)
fig.legend([h1, h2], ['within the same race (headline)', 'pooled across circuits'],
           loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
           fontsize=8, handlelength=2.2, columnspacing=1.6, borderaxespad=0.2)
fig.savefig(CHARTS / "chart4_tyre_within_race.png", dpi=300)
plt.close(fig)

# ======================================================================
# chart 5 - detection power: within-race vs pooled test
# ======================================================================
rob = pd.read_csv(HERE / "analysis5_power_robust.csv")
poo = pd.read_csv(HERE / "analysis5_power.csv")
note()
note("=== chart 5: detection power (% of trials, p<0.05) ===")
note("  within-race: " + ", ".join(f"{r}:{p:g}%" for r, p in zip(rob.races, rob.detection_rate_pct)))
note("  pooled:      " + ", ".join(f"{r}:{p:g}%" for r, p in zip(poo.races, poo.detection_rate_pct)))
r30 = rob[rob.races == 30].iloc[0]
note(f"  30 races = {int(r30.telemetry_rows):,} rows, {r30.telemetry_gb} GB raw")

fig, ax = figure(47, left=13, right=3, bottom=10.5, top=3)
ax.axhline(80, color=MUTED, ls=(0, (4, 3)), lw=0.9, zorder=1)
ax.text(59.5, 81.5, '80% power', ha='right', va='bottom', fontsize=8, color=MUTED)
ax.plot(poo.races, poo.detection_rate_pct, color=GREY, lw=1.4, ls=(0, (3, 2)),
        marker='o', ms=4, mfc='white', mec=GREY, mew=1.2, zorder=2,
        label='pooled test (inflated by track mix)')
ax.plot(rob.races, rob.detection_rate_pct, color=RED, lw=2.0, marker='o', ms=5,
        mfc=RED, mec='white', mew=0.8, zorder=3, label='within-race test')

p12 = poo[poo.races == 12].iloc[0].detection_rate_pct
ax.annotate('pooled:\n12 races', xy=(12, p12), xytext=(7.0, 92),
            fontsize=8, color=MUTED, ha='center', va='center', linespacing=1.1,
            arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
r2 = rob[rob.races == 2].iloc[0].detection_rate_pct
ax.annotate(f'2 races: {r2:.0f}%', xy=(2, r2), xytext=(6.5, 7),
            fontsize=8.5, color=INK, weight='bold', ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color=INK, lw=0.8))
ax.annotate(f'30 races ≈ 21 M rows: {r30.detection_rate_pct:.0f}%',
            xy=(30, r30.detection_rate_pct), xytext=(33, 60),
            fontsize=8.5, color=INK, weight='bold', ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color=INK, lw=0.8))
ax.set_xlim(0, 61)
ax.set_ylim(0, 104)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel('Races of data used', fontsize=8.5, labelpad=3)
ax.set_ylabel('Effect detected (%)', fontsize=8.5, labelpad=3)
ax.legend(loc='lower right', frameon=False, fontsize=8, handlelength=2.4,
          borderaxespad=0.3)
fig.savefig(CHARTS / "chart5_power_robust.png", dpi=300)
plt.close(fig)

# ======================================================================
# chart 6 - undercut success vs gap
# ======================================================================
u = pd.read_csv(HERE / "analysis3_undercuts.csv")
u = u[u['tyre_age_delta'].abs() <= OUT_OF_SEQ].dropna(subset=['pit_loss']).copy()
u['success'] = u['success'].astype(int)
ug = u['race'].astype('category').cat.codes
lg = smf.logit("success ~ gap_before + tyre_age_delta + lag + pit_loss", u).fit(
    disp=0, cov_type='cluster', cov_kwds={'groups': ug})

base = u[['tyre_age_delta', 'lag', 'pit_loss']].median()
gaps = np.linspace(0.05, 3.0, 120)
X = np.column_stack([np.ones_like(gaps), gaps,
                     np.full_like(gaps, base['tyre_age_delta']),
                     np.full_like(gaps, base['lag']),
                     np.full_like(gaps, base['pit_loss'])])
names = ['Intercept', 'gap_before', 'tyre_age_delta', 'lag', 'pit_loss']
beta = lg.params[names].values
cov = lg.cov_params().loc[names, names].values
eta = X @ beta
se = np.sqrt(np.einsum('ij,jk,ik->i', X, cov, X))
sig = lambda z: 1 / (1 + np.exp(-z))
p_hat, p_lo, p_hi = sig(eta), sig(eta - 1.96 * se), sig(eta + 1.96 * se)

bins = [(0, 1, 0.5), (1, 2, 1.5), (2, 3, 2.5)]
obs = []
for a, b, mid in bins:
    s = u[(u.gap_before > a) & (u.gap_before <= b)]
    k, n = int(s.success.sum()), len(s)
    l_, h_ = proportion_confint(k, n, method='wilson')
    obs.append((mid, k, n, k / n, l_, h_))

note()
note(f"=== chart 6: undercut success, logistic n={len(u)}, race-clustered SE ===")
note(f"  gap odds ratio per +1 s: {np.exp(lg.params['gap_before']):.2f}")
for g in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    x = np.array([1, g, base['tyre_age_delta'], base['lag'], base['pit_loss']])
    e, s_ = x @ beta, np.sqrt(x @ cov @ x)
    note(f"  model at {g:.1f} s: {sig(e):.0%}  [{sig(e - 1.96 * s_):.0%}, "
         f"{sig(e + 1.96 * s_):.0%}]")
for mid, k, n, p, l_, h_ in obs:
    note(f"  observed {mid - 0.5:.0f}-{mid + 0.5:.0f} s: {k}/{n} = {p:.0%}  Wilson [{l_:.0%}, {h_:.0%}]")

fig, ax = figure(49.6, left=13, right=3, bottom=10.5, top=3)
ax.fill_between(gaps, 100 * p_lo, 100 * p_hi, color=RED_BAND, lw=0, zorder=1)
ax.plot(gaps, 100 * p_hat, color=RED, lw=2.0, zorder=3,
        label=f'logistic model, n = {len(u)} (95% band)')
ax.axhline(50, color=MUTED, ls=(0, (4, 3)), lw=0.9, zorder=2)
ax.text(2.97, 51.5, 'coin flip', ha='right', va='bottom', fontsize=8, color=MUTED)
for mid, k, n, p, l_, h_ in obs:
    ax.errorbar(mid, 100 * p, yerr=[[100 * (p - l_)], [100 * (h_ - p)]],
                fmt='o', ms=5.5, color=INK, mfc=INK, mec='white', mew=0.8,
                elinewidth=1.2, capsize=3, capthick=1.2, zorder=4)
    # nudge the label away from the model curve so it never sits on the line
    dy = 7 if p > np.interp(mid, gaps, p_hat) else -7
    ax.text(mid + 0.09, 100 * p + dy, f"{p:.0%}", va='center', ha='left',
            fontsize=8.5, weight='bold', color=INK, zorder=5)
ax.errorbar([], [], yerr=[], fmt='o', ms=5.5, color=INK, mfc=INK, mec='white',
            elinewidth=1.2, capsize=3, label='observed, 1-s bins (95% CI)')
ax.set_xlim(0, 3.05)
ax.set_ylim(0, 100)
ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
ax.set_xticklabels(['0', '0.5', '1', '1.5', '2', '2.5', '3 s'])
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel('Gap to the car ahead before pitting', fontsize=8.5, labelpad=3)
ax.set_ylabel('Undercut success (%)', fontsize=8.5, labelpad=3)
ax.legend(loc='upper right', frameon=False, fontsize=8, handlelength=2.0,
          borderaxespad=0.3)
fig.savefig(CHARTS / "chart6_undercut_gap.png", dpi=300)
plt.close(fig)

# ======================================================================
# diagram - drop the footer line that carried "152 GB"
# ======================================================================
src = ROOT / "diagram" / "architecture.drawio.png"
if src.exists():
    im = Image.open(src).convert('RGBA')
    a = np.asarray(im)
    ink = (a[..., 3] > 20) & (a[..., :3].min(axis=2) < 235)
    rows_ink = np.where(ink.any(axis=1))[0]
    # content blocks separated by blank bands of 12+ px
    breaks = np.where(np.diff(rows_ink) > 12)[0]
    starts = np.r_[rows_ink[0], rows_ink[breaks + 1]]
    ends = np.r_[rows_ink[breaks], rows_ink[-1]]
    cut = ends[-2] + 14            # keep everything above the last block
    im.crop((0, 0, im.width, cut)).save(ROOT / "diagram" / "architecture_v4.png")
    note()
    note(f"=== diagram: removed footer rows {starts[-1]}-{ends[-1]}; "
         f"kept 0-{cut} of {im.height} px ===")

(CHARTS / "charts_v4_values.txt").write_text("\n".join(log), encoding='utf-8')
print("\nwrote chart4_tyre_within_race.png, chart5_power_robust.png, "
      "chart6_undercut_gap.png, charts_v4_values.txt, architecture_v4.png")
