"""Blind-time rule figure from rule/rule.csv: (a) estimate error at the grasp trigger vs blind time, CV vs IMM;
dashed: fitted median error, bar at delta: blind-time limit with its 95% CI (rule_model.py, as rule/summary.txt);
(b) clean grasp at the first attempt (ok and no retry) vs that error: e_trig is the error at the first trigger, and a
success after a retry comes from a later trigger.  python3 rule_fig.py <rule.csv> <out stem>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rule_model as RM

if sys.argv[1:] in (["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)
if len(sys.argv) != 3:
    sys.exit(__doc__)
D = pd.read_csv(sys.argv[1])
G = D[(D.config != "oracle") & D.blind.notna() & D.e_trig.notna()].copy()
G["kf"] = G.config.str.split().str[1]
G["ok1"] = ((G.ok == 1) & (G.retries == 0)).astype(int)        # clean grasp at the first attempt
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
for kf, c, lab, xy, ha in (("CV", ORANGE, "constant-velocity KF", (0.95, 27), "left"), ("IMM", BLUE, "IMM (CV + CTRA)", (1.05, 4), "left")):
    g = G[G.kf == kf]
    s = g.groupby(pd.cut(g.blind, [0.2, .4, .6, .8, 1.0, 1.2, 1.5]), observed=True).e_trig
    q = s.quantile([.25, .5, .75]).unstack() * 1e3
    x = g.groupby(pd.cut(g.blind, [0.2, .4, .6, .8, 1.0, 1.2, 1.5]), observed=True).blind.median()
    a.fill_between(x, q[0.25], q[0.75], color=c, alpha=0.15, lw=0)
    a.plot(x, q[0.5], color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    a.text(*xy, lab, ha=ha, color=INK, fontsize=8.5)
    r = D[D.config.str.endswith(kf)]                                  # the runs of rule_model.limit (as rule/summary.txt)
    T = np.linspace(0.2, 1.5, 131)
    a.plot(T, RM.median_curve(RM.growth(r), T), color=c, lw=1, ls="--")
    t, lo, hi = RM.limit(r, 10.0)
    a.errorbar(t, 10, xerr=[[t - lo], [hi - t]], fmt="D", color=c, ms=5, mec="white", mew=0.8, capsize=3, lw=1.2, zorder=5)
    a.text(lo - 0.01 if kf == "CV" else hi + 0.01, 8.6, f"{t:.2f} s", ha="right" if kf == "CV" else "left", va="center",
           color=INK, fontsize=7.5)
    print(f"{kf}: limit {t:.2f} s, 95% CI {lo:.2f}-{hi:.2f}")
a.axhline(10, color=INK2, ls="--", lw=1)
a.text(0.66, 10.6, r"$\delta$ = 10 mm", color=INK2, fontsize=7.5)
a.set(xlim=(0.2, 1.5), ylim=(0, 40), xlabel="blind time before the grasp $T_b$ [s] (bin median)", ylabel="estimate error at the trigger [mm]")
a.set_title("(a) error grows with blind time", loc="left", fontsize=9, color=INK)
e = G.e_trig * 1e3
bins = [0, 2.5, 5, 7.5, 10, 15, 20, 30, 1e3]
s = G.groupby(pd.cut(e, bins), observed=True)
x = s.e_trig.median() * 1e3
p, n = s.ok1.mean(), s.ok1.size()
b.plot(x, p, color=INK, lw=2, marker="o", ms=5, mec="white", mew=1.2)
b.axvline(10, color=INK2, ls="--", lw=1)
b.set(xscale="log", xlim=(1, 120), ylim=(0, 1), xlabel="estimate error at the trigger [mm] (bin median)",
      ylabel="clean grasp, first attempt")
b.set_title("(b) success vs error, 4 camera configurations", loc="left", fontsize=9, color=INK)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
fig.savefig(sys.argv[2] + ".png", dpi=300)
fig.savefig(sys.argv[2] + ".pdf", metadata={"CreationDate": None})          # no date in the PDF: the same bytes on every run
print(pd.DataFrame(dict(x=x, ok_first_attempt=p, n=n)).round(3))
