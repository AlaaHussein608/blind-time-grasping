"""Controlled blind-time sweep figure: (a) success vs blind time, see-through camera blinded below TCP height h, CV vs IMM,
with the real camera (natural occlusion, same seeds) and the oracle; (b) estimate error at the trigger vs blind time:
medians per blinding height h, the fitted median error (dashed) and the blind-time limit with its 95% CI (bar at delta,
rule_model.py, as results/paper_numbers.txt).  python3 sweep_fig.py <sweep.csv> <rule.csv> <out stem>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rule_model as RM


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


if sys.argv[1:] in (["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)
if len(sys.argv) != 4:
    sys.exit(__doc__)
S = pd.read_csv(sys.argv[1])
R = pd.read_csv(sys.argv[2])
R = R[R.seed.isin(S.seed.unique())]
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
cross = {}
for kf, c, lab in (("cv", ORANGE, "CV filter"), ("imm", BLUE, "IMM filter")):
    g = S[S.kf == kf].groupby("h").agg(T=("blind", "median"), ok=("ok", "sum"), n=("ok", "size"), e=("e_trig", "median")).sort_values("T")
    lo, hi = wilson(g.ok.values, g.n.values)
    a.fill_between(g["T"], lo, hi, color=c, alpha=0.15, lw=0)
    a.plot(g["T"], g.ok / g.n, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    e = g.e.values * 1e3
    b.plot(g["T"], e, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    r = S[S.kf == kf]
    T = np.linspace(0, 1.35, 136)
    b.plot(T, RM.median_curve(RM.growth(r), T), color=c, lw=1, ls="--")
    t, lo, hi = cross[kf] = RM.limit(r, 10.0)
    b.errorbar(t, 10, xerr=[[t - lo], [hi - t]], fmt="D", color=c, ms=5, mec="white", mew=0.8, capsize=3, lw=1.2, zorder=5)
    b.text(t + 0.02, 8.3, f"{t:.2f} s", color=INK, fontsize=7.5, ha="left" if kf == "cv" else "center")
    for cfg, mk in ((f"baseline {kf.upper()}", "s"), (f"V1 {kf.upper()}", "D")):
        r = R[R.config == cfg]
        a.plot(r.blind.median(), r.ok.mean(), mk, ms=6, mfc="white", mec=c, mew=1.6)
a.text(0.12, 0.50, "CV filter", color=INK, fontsize=8.5)
a.text(0.12, 0.90, "IMM filter", color=INK, fontsize=8.5)
orc = R[R.config == "oracle"].ok.mean()
a.axhline(orc, color=INK2, ls=":", lw=1)
a.text(1.33, orc + 0.015, "oracle", color=INK2, fontsize=7.5, ha="right")
a.plot([], [], "s", mfc="white", mec=INK2, label="real camera, baseline")
a.plot([], [], "D", mfc="white", mec=INK2, label="real camera, V1")
a.legend(loc="lower left", frameon=False, fontsize=7.5)
a.set(xlim=(0, 1.35), ylim=(0, 1), xlabel="blind time before the grasp $T_b$ [s] (median)", ylabel="success (ok)")
a.set_title("(a) success vs set blind time", loc="left", fontsize=9, color=INK)
b.axhline(10, color=INK2, ls="--", lw=1)
b.text(0.62, 15.5, "CV filter", color=INK, fontsize=8.5, ha="right")
b.text(0.66, 2.0, "IMM filter", color=INK, fontsize=8.5)
b.text(0.02, 10.6, r"$\delta$ = 10 mm", color=INK2, fontsize=7.5)
b.set(xlim=(0, 1.35), ylim=(0, 26), xlabel="blind time before the grasp $T_b$ [s] (median)", ylabel="estimate error at the trigger [mm] (median)")
b.set_title("(b) error vs set blind time", loc="left", fontsize=9, color=INK)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
fig.savefig(sys.argv[3] + ".png", dpi=300)
fig.savefig(sys.argv[3] + ".pdf", metadata={"CreationDate": None})          # no date in the PDF: the same bytes on every run
print({k: tuple(round(float(x), 2) for x in v) for k, v in cross.items()})          # limit, 95% CI [s]
