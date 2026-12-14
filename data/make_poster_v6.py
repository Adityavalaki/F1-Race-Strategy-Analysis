"""make_poster_v4.py - the A3 poster, v4 (robustness update, 26 Sep 2026).

Output: ../final/poster_A3_v6.pdf  (vector text, exact 297 x 420 mm)
        ../final/poster_A3_v6.png  (300 DPI preview)

WHAT CHANGED FROM v3, AND WHY
  Tyre result   v3 showed pooled medians "all pairs p<0.0001". robustness.py
                shows pooling across circuits roughly doubles the soft effect
                (softs are run far more at some tracks). v4 leads with the
                within-race estimate (+0.020 / +0.017 s/lap) and shows the
                pooled one beside it as the cautionary comparison.
  Power curve   v3 said 80% power at 12 races (pooled test). The within-race
                test needs about 30 races, 21 M rows. Chart redrawn with both.
  Undercut      Promoted from Limitations to a finding: the gap decides it
                (72% within 1 s vs 31% at 2-3 s), tyre-age edge does not.
  Model         Same 4.99 laps, now compared against the strongest baseline
                (circuit history, 6.18): 19% better, 5/5 folds.
  Storage       155 GB raw (v3's "152 GB" was a unit slip), plus 63 GB with
                typed columns - reproduced from the FastF1 cache, 88.1 MB/race.
  Layout        Problem statement moved into the header; lessons and limits
                moved into a full-width closing strip.

Inputs (paths relative to the project root, one level up from this script):
  assets/gcet.jpg, assets/cvmu.jpg
  diagram/architecture_v4.png        (from make_charts_v4.py)
  charts/chart4_tyre_within_race.png
  charts/chart5_power_robust.png
  charts/chart6_undercut_gap.png
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "final"
OUT.mkdir(exist_ok=True)
A = {
    'gcet': ROOT / "assets" / "gcet.jpg",
    'cvmu': ROOT / "assets" / "cvmu.jpg",
    'arch': ROOT / "diagram" / "architecture_v4.png",
    'tyre': ROOT / "charts" / "chart4_tyre_within_race.png",
    'power': ROOT / "charts" / "chart5_power_robust.png",
    'under': ROOT / "charts" / "chart6_undercut_gap.png",
}

# ---- page geometry, mm -------------------------------------------------
W, H = 297.0, 420.0
MARGIN = 11.0
COL_W = 133.0
COL_L = MARGIN
COL_R = W - MARGIN - COL_W
PAD = 5.0
INNER = COL_W - 2 * PAD          # 123 mm: charts are drawn at exactly this width
GAP = 4.0
HEAD = 11.0                      # heading block height
BODY_SIZE = 10.3
WRAP = 62                        # characters per body line at 10.3 pt in INNER
KERB_TOP = 404.0

# ---- palette -------------------------------------------------------------
GRAPHITE = '#15171C'
PANEL = '#FFFFFF'
RED = '#E10600'
TINT = '#FDF0EF'
INK = '#16181D'
MUTED = '#6B7076'
FAINT = '#9AA0A8'
RULE = '#E3E5E8'
TRACE = '#262A32'
MONO = 'DejaVu Sans Mono'
SANS = 'DejaVu Sans'

fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
ax.add_patch(Rectangle((0, 0), W, H, facecolor=GRAPHITE, zorder=0))


def Y(top):
    return H - top


def rect(x, top, w, h, **kw):
    ax.add_patch(Rectangle((x, Y(top + h)), w, h, **kw))


def panel(x, top, w, h, face=PANEL, z=2):
    ax.add_patch(FancyBboxPatch((x, Y(top + h)), w, h,
                                boxstyle='round,pad=0,rounding_size=2.2',
                                facecolor=face, edgecolor='none', zorder=z))


def text(x, top, s, size=BODY_SIZE, color=INK, weight='normal', ha='left',
         va='top', style='normal', z=6, spacing=1.45, family=SANS):
    ax.text(x, Y(top), s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, style=style, zorder=z, linespacing=spacing,
            family=family)


def wrap(s, width):
    return "\n".join(textwrap.fill(p, width) for p in s.split("\n"))


def th(s, width, size, spacing=1.45):
    return (wrap(s, width).count("\n") + 1) * size * spacing * 0.3528


def para(x, top, s, width=WRAP, size=BODY_SIZE, color=INK, spacing=1.45,
         weight='normal', style='normal'):
    text(x, top, wrap(s, width), size=size, color=color, spacing=spacing,
         weight=weight, style=style)
    return th(s, width, size, spacing)


def kerb(top, h=2.4, block=3.0):
    for i in range(int(W / block) + 1):
        rect(i * block, top, min(block, W - i * block), h,
             facecolor=RED if i % 2 == 0 else '#F2F2F2', edgecolor='none',
             zorder=5)


def heading(x, top, num, label, width=INNER):
    rect(x, top - 0.3, 2.6, 5.8, facecolor=RED, edgecolor='none', zorder=6)
    text(x + 5.0, top, num, size=11.5, weight='bold', color=RED, family=MONO)
    text(x + 13.5, top, label, size=11.5, weight='bold', color=INK)
    ax.plot([x, x + width], [Y(top + 8.2), Y(top + 8.2)],
            color=RULE, linewidth=0.8, zorder=6)


def img_h(key, w):
    im = mpimg.imread(str(A[key]))
    return w * im.shape[0] / im.shape[1]


def place(key, x, top, w, z=6):
    im = mpimg.imread(str(A[key]))
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=(x, x + w, Y(top + h), Y(top)), zorder=z,
              interpolation='antialiased')
    return h


class Stack:
    """Lays panels down a column, measuring as it goes."""

    def __init__(self, x):
        self.x, self.y = x, None

    def start(self, y):
        self.y = y

    def panel(self, num, label, parts):
        # parts: list of ('text', s) | ('callout', s) | ('img', key, width)
        #        | ('gap', mm) | ('custom', height_mm, draw_fn)
        h = PAD + HEAD
        for p in parts:
            h += {'text': lambda p: th(p[1], WRAP, BODY_SIZE),
                  'callout': lambda p: th(p[1], WRAP - 5, BODY_SIZE) + 6.0,
                  'img': lambda p: img_h(p[1], p[2]),
                  'gap': lambda p: p[1],
                  'custom': lambda p: p[1]}[p[0]](p)
        h += PAD
        panel(self.x, self.y, COL_W, h)
        heading(self.x + PAD, self.y + PAD, num, label)
        yy = self.y + PAD + HEAD
        for p in parts:
            if p[0] == 'text':
                yy += para(self.x + PAD, yy, p[1])
            elif p[0] == 'callout':
                ch = th(p[1], WRAP - 5, BODY_SIZE) + 6.0
                panel(self.x + PAD, yy, INNER, ch, face=TINT, z=5)
                rect(self.x + PAD, yy, 2.0, ch, facecolor=RED, edgecolor='none',
                     zorder=6)
                para(self.x + PAD + 6.0, yy + 3.0, p[1], width=WRAP - 5,
                     color=RED, weight='bold')
                yy += ch
            elif p[0] == 'img':
                yy += place(p[1], self.x + PAD + (INNER - p[2]) / 2, yy, p[2])
            elif p[0] == 'gap':
                yy += p[1]
            elif p[0] == 'custom':
                p[2](self.x + PAD, yy)
                yy += p[1]
        self.y += h + GAP
        return h


# =======================================================================
# HEADER
# =======================================================================
xs = np.linspace(0, W, 1400)
sig = np.sin(xs / 7.0) * np.sin(xs / 23.0) + 0.45 * np.sin(xs / 3.1)
ax.plot(xs, Y(54.0) + sig * 9.0, color=TRACE, linewidth=1.2, zorder=1)
ax.plot(xs, Y(63.5) + np.abs(sig) * 5.0, color=TRACE, linewidth=0.9, zorder=1)

LOGO = 21.0
panel(MARGIN, 4.0, LOGO + 5.0, LOGO + 5.0, z=3)
ax.imshow(mpimg.imread(str(A['gcet'])),
          extent=(MARGIN + 2.5, MARGIN + 2.5 + LOGO, Y(6.5 + LOGO), Y(6.5)), zorder=4)
cv = mpimg.imread(str(A['cvmu']))
cvw = LOGO * cv.shape[1] / cv.shape[0]
panel(W - MARGIN - cvw - 5.0, 4.0, cvw + 5.0, LOGO + 5.0, z=3)
ax.imshow(cv, extent=(W - MARGIN - cvw - 2.5, W - MARGIN - 2.5,
                      Y(6.5 + LOGO), Y(6.5)), zorder=4)

text(W / 2, 8.0, "G H PATEL COLLEGE OF ENGINEERING & TECHNOLOGY",
     size=11.0, weight='bold', color=PANEL, ha='center')
text(W / 2, 14.0, "Department of Information Technology  ·  CVM University",
     size=9.0, color=FAINT, ha='center')
text(W / 2, 19.2, "Big Data Analytics  ·  Poster Evaluation  ·  Semester 7",
     size=8.5, color=FAINT, ha='center')

kerb(32.0)

text(MARGIN, 39.0, "BIG DATA ANALYTICS FOR REAL-TIME",
     size=25.0, weight='bold', color=PANEL)
text(MARGIN, 50.5, "PIT STOP STRATEGY IN FORMULA 1",
     size=25.0, weight='bold', color=PANEL)
rect(MARGIN, 63.0, 46.0, 0.9, facecolor=RED, edgecolor='none', zorder=6)
DEK = ("A pit call takes about three seconds and rests on effects smaller than "
       "lap-to-lap noise. How much data does it take to see them, and does the "
       "way you compare matter?")
dek_h = para(MARGIN, 66.0, DEK, width=92, size=11.5, color='#C3C8CF',
             spacing=1.4, style='italic')
text(W - MARGIN, 66.3, "AdiValaki  ·  202047803  ·  B.Tech IT",
     size=9.5, color=FAINT, ha='right', family=MONO)
BODY = 66.0 + dek_h + 5.5

# =======================================================================
# LEFT COLUMN - why this needs Big Data, and what was built
# =======================================================================
left = Stack(COL_L)
left.start(BODY)

ROWS = [("SCOPE", "ROWS", "RAW", "TYPED"),
        ("1 race", "709,820", "0.22 GB", "0.09 GB"),
        ("1 season", "51,107,040", "15.5 GB", "6.3 GB"),
        ("10 seasons", "511,070,400", "155 GB", "63 GB")]
RH = 6.2


def hero_and_table(x, top):
    rect(x, top, INNER, 24.0, facecolor=GRAPHITE, edgecolor='none', zorder=5)
    rect(x, top, 2.2, 24.0, facecolor=RED, edgecolor='none', zorder=6)
    text(x + 7.0, top + 4.2, "511,070,400", size=28, weight='bold',
         color=PANEL, family=MONO)
    text(x + 7.0, top + 16.4,
         "telemetry rows, ten seasons  ·  155 GB raw  ·  63 GB typed",
         size=8.6, color=FAINT)
    yy = top + 24.0 + 4.0
    for i, (a, b, c, d) in enumerate(ROWS):
        head = i == 0
        if head:
            rect(x, yy, INNER, RH, facecolor='#F1F2F4', edgecolor='none', zorder=5)
        fam = SANS if head else MONO
        sz = 8.6 if head else 9.2
        wt = 'bold' if head else 'normal'
        text(x + 2.5, yy + 1.8, a, size=sz, weight=wt,
             color=INK if head else MUTED)
        for val, xr in ((b, 66.0), (c, 94.0), (d, INNER - 2.5)):
            text(x + xr, yy + 1.8, val, size=sz, ha='right', weight=wt,
                 color=INK, family=fam)
        ax.plot([x, x + INNER], [Y(yy + RH), Y(yy + RH)],
                color=RULE, linewidth=0.7, zorder=6)
        yy += RH


left.panel("01", "WHY THIS IS BIG DATA", [
    ('text', "One race: 709,820 telemetry rows, 18 channels, 7.75 Hz per car "
             "(two ~4 Hz feeds merged). Typing the text columns cuts it from "
             "216 MB to 88 MB in memory."),
    ('gap', 3.5),
    ('custom', 24.0 + 4.0 + len(ROWS) * RH, hero_and_table),
])

AW = 102.0
left.panel("02", "PIPELINE", [
    ('text', "Telemetry, timing, weather and race-control streams are ingested "
             "through Kafka, landed as partitioned Parquet and processed in "
             "Spark. Lap records are append-only and never updated, so a column "
             "store fits: typed columns alone are 2.45× smaller."),
    ('gap', 3.0),
    ('img', 'arch', AW),
])

left.panel("03", "PIT WINDOWS ARE PREDICTABLE", [
    ('text', "A random forest over 33,561 green-flag laps predicts laps-to-pit "
             "within 4.99 ± 0.42 laps on races it never saw: 19% better than "
             "the strongest heuristic (the circuit's own history, 6.18) in 5 "
             "of 5 folds. A random split would have claimed 3.90."),
])
left_end = left.y - GAP

# =======================================================================
# RIGHT COLUMN - what the data shows
# =======================================================================
right = Stack(COL_R)
right.start(BODY)

right.panel("04", "TYRE WEAR IS REAL, BUT SMALL", [
    ('text', "Within the same race, softs and mediums lose about 0.02 s per lap "
             "more than hards (p ≤ 0.002). Pooled across circuits the soft "
             "effect looks twice as big, because softs are run far more at some "
             "tracks. Softs and mediums cannot be told apart."),
    ('gap', 2.5),
    ('img', 'tyre', INNER),
])

right.panel("05", "THE SIGNAL NEEDS SCALE", [
    ('callout', "Seeing that tyre effect reliably (80% power) takes about 30 "
                "races: 21 million telemetry rows, 6.5 GB. A two-race study "
                "catches it 14% of the time."),
    ('gap', 3.0),
    ('img', 'power', INNER),
])

right.panel("06", "THE UNDERCUT IS ABOUT THE GAP", [
    ('text', "Overall, pitting first wins 54% of the time (95% CI 45–63%): a "
             "coin flip. From within 1 s it wins 72%; from 2–3 s back, 31% "
             "(p = 2.8 × 10⁻⁶). A tyre-age edge of up to 4 laps makes no "
             "difference (p = 0.88)."),
    ('gap', 2.5),
    ('img', 'under', INNER),
])
right_end = right.y - GAP

# =======================================================================
# CLOSING ROW - conclusion (left) and future work (right), equal heights
# =======================================================================
CONCLUSION = ("• Softs and mediums wear ~0.02 s/lap more than hards\n"
              "• Seeing that reliably takes ~30 races (21 M rows)\n"
              "• Pooling doubled the effect; random splits flatter by 22%")
FUTURE = ("• Undercut from within 1 s: 72% success vs 31% at 2–3 s\n"
          "• A tyre-age edge of up to 4 laps did not change the odds\n"
          "• Pit-window model errs by ~5 laps on average (unseen races)")
sy = max(left_end, right_end) + GAP
ch_, fh_ = th(CONCLUSION, WRAP, BODY_SIZE), th(FUTURE, WRAP, BODY_SIZE)
cl = Stack(COL_L); cl.start(sy)
cl.panel("07", "KEY TAKEAWAYS", [('text', CONCLUSION), ('gap', max(0, fh_ - ch_))])
cr = Stack(COL_R); cr.start(sy)
cr.panel("08", "FOR THE PIT WALL", [('text', FUTURE), ('gap', max(0, ch_ - fh_))])
strip_end = cl.y - GAP
print(f"closing row {sy:.1f}-{strip_end:.1f} | kerb {KERB_TOP}", "!! OVERLAP" if strip_end > KERB_TOP - 2 else "ok")

# =======================================================================
# FOOTER
# =======================================================================
kerb(KERB_TOP)
refs = ("Sources  [1] FastF1 v3.8.3  ·  [2] Formula 1 official timing feed, "
        "2022–2024  ·  [3] Pedregosa et al., scikit-learn, JMLR 2011  ·  "
        "[4] Seabold & Perktold, statsmodels, SciPy 2010  ·  [5] Zaharia et al., "
        "Apache Spark, CACM 2016  ·  [6] Kreps et al., Kafka, NetDB 2011.   "
        "Storage assumes 3 race-equivalents per weekend, 24 weekends a season. "
        "Every figure reproduces from analysis1–5 and robustness.py outputs.")
para(MARGIN, KERB_TOP + 4.2, refs, width=158, size=7.0, color=FAINT, spacing=1.45)

fig.savefig(OUT / "poster_A3_v6.pdf", format='pdf')
fig.savefig(OUT / "poster_A3_v6.png", dpi=300)
plt.close(fig)
print("wrote final/poster_A3_v6.pdf and final/poster_A3_v6.png")
