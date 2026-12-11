"""Blind-time figure from the final test (tuning_test/test.csv): (a) outcome vs blind time, all 5 controllers;
(b) blind-time distribution, baseline vs V1.  python3 blind_fig.py <test.csv> <out stem>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


if sys.argv[1:] in (["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)
if len(sys.argv) != 3:
    sys.exit(__doc__)
T = pd.read_csv(sys.argv[1])
T["bump"] = ((T.ball_before_trigger > 0) | (T.ball_other > 0)).astype(int)
G = T[T.blind.notna()].copy()
G["bin"] = pd.cut(G.blind, [0, .4, .6, .8, 1.0, 1.3, 10])
B = G.groupby("bin", observed=True).agg(n=("ok", "size"), ok=("ok", "sum"), bump=("bump", "sum"), x=("blind", "median"))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

for col, c, lab in (("ok", BLUE, "success"), ("bump", ORANGE, "ball bumped before grasp")):
    p = B[col] / B.n
    lo, hi = wilson(B[col].values, B.n.values)
    a.fill_between(B.x, lo, hi, color=c, alpha=0.15, lw=0)
    a.plot(B.x, p, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    a.annotate(lab, (B.x.iloc[0], p.iloc[0]), xytext=(0, 10 if col == "ok" else -16), textcoords="offset points",
               ha="left", color=INK, fontsize=8.5)
a.axvline(1.0, color=INK2, ls="--", lw=1)
a.text(1.03, 0.97, r"predicted $T_{b,\max}\approx$ 1 s", color=INK2, fontsize=7.5, va="top")
a.set(xlim=(0, 1.75), ylim=(0, 1), xlabel="blind time before the grasp $T_b$ [s] (bin median)", ylabel="fraction of runs")
a.set_title("(a) outcome vs blind time, 5 controllers", loc="left", fontsize=9, color=INK)

for name, c, lab in (("baseline", INK2, "baseline"), ("V1", VIOLET, "V1 (visibility cost)")):
    v = np.sort(G[G.candidate.str.startswith(name)].blind.values)
    y = np.arange(1, len(v) + 1) / len(v)
    a2 = b.step(v, y, where="post", color=c, lw=2)
    m = np.median(v)
    b.plot([m, m], [0, 0.5], color=c, lw=1, ls=":")
    b.annotate(f"{lab}\nmedian {m:.2f} s", (m, 0.5), xytext=(40 if name == "baseline" else -6, -45 if name == "baseline" else 24),
               textcoords="offset points", ha="left" if name == "baseline" else "right", color=INK, fontsize=8)
b.axvline(1.0, color=INK2, ls="--", lw=1)
b.set(xlim=(0, 1.75), ylim=(0, 1.01), xlabel="blind time before the grasp $T_b$ [s]", ylabel="cumulative fraction of runs")
b.set_title("(b) blind time, baseline vs V1", loc="left", fontsize=9, color=INK)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

fig.savefig(sys.argv[2] + ".png", dpi=300)
fig.savefig(sys.argv[2] + ".pdf", metadata={"CreationDate": None})          # no date in the PDF: the same bytes on every run
print(B.assign(p_ok=B.ok / B.n, p_bump=B.bump / B.n).round(2))
