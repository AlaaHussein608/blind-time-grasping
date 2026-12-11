"""Paper figures from the result CSVs. Run from code/: python3 paper_figs.py ../results ../figures
  fig_motions   clean grasps per ball motion: baseline, V1, near never-blind, oracle (final.csv)
  fig_ablation  visibility cost x filter (ablation.csv, REOBSERVE on)
  fig_delta     success vs estimate error at the trigger, 80 vs 70 mm opening (sweep.csv, delta.csv)
  fig_effect    V1 - baseline per motion and acceleration group, paper and fresh cases (final.csv, fresh.csv; the rows come
                from paper_numbers.effect_rows)"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.argv[1:] in (["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)
if len(sys.argv) != 3:
    sys.exit(__doc__)
src, out = sys.argv[1], sys.argv[2]
INK, INK2, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=300)
    fig.savefig(f"{out}/{name}.pdf", metadata={"CreationDate": None})          # no date in the PDF: the same bytes on every run
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- fig_motions
F = pd.read_csv(f"{src}/final/final.csv")
mot = {"constant speed": lambda c: c.str.match(r"line_s\d"), "varying speed": lambda c: c.str.startswith("line_svarying"),
       "rolling friction": lambda c: c.str.startswith("free"), "turntable": lambda c: c.str.startswith("turn")}
meth = [("baseline", GREY, "baseline (DBPF-style)"), ("V1", BLUE, "V1 (visibility cost)"),
        ("never-blind", "#b9b9b9", "near never-blind camera"), ("oracle", "#d9d9d9", "oracle (true state)")]
fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
w = 0.2
for j, (m, c, lab) in enumerate(meth):
    for i, (name, sel) in enumerate(mot.items()):
        g = F[(F.method == m) & sel(F.case)]
        k, n = int(g.ok.sum()), len(g)
        lo, hi = wilson(k, n)
        x = i + (j - 1.5) * w
        ax.bar(x, k / n, w * 0.9, color=c, label=lab if i == 0 else None, edgecolor="white", lw=0.5)
        ax.plot([x, x], [lo, hi], color=INK2, lw=0.8)
ax.set_xticks(range(4), [f"{k}\n({int(mot[k](F[F.method == 'baseline'].case).sum())} runs)" for k in mot])
ax.set(ylim=(0, 1.05), ylabel="clean grasps (ok)")
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
style(ax)
save(fig, "fig_motions")

# ---------------------------------------------------------------- fig_ablation
A = pd.read_csv(f"{src}/ablation/ablation.csv")
fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
for v, c, lab in (("-", GREY, "without visibility cost"), ("V", BLUE, "with visibility cost")):
    ys = [A[A.config == f"{v} {f} R"].ok.mean() for f in ("-", "I")]
    ax.plot([0, 1], ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    ax.text(-0.06, ys[0] + (-0.012 if v == "V" else 0.012), f"{100 * ys[0]:.0f}%", ha="right", va="center", color=INK, fontsize=8)
    ax.text(1.06, ys[1], f"{100 * ys[1]:.0f}%", ha="left", va="center", color=INK, fontsize=8)
    ax.text(1.0, ys[1] + (0.03 if v == "V" else -0.075), lab, ha="right", color=INK, fontsize=8)
ax.set_xticks([0, 1], ["CV filter", "IMM filter"])
ax.set(xlim=(-0.35, 1.35), ylim=(0.3, 0.75), ylabel="clean grasps (ok), 185 runs each")
style(ax)
save(fig, "fig_ablation")

# ---------------------------------------------------------------- fig_delta
S, Dl = pd.read_csv(f"{src}/sweep/sweep.csv"), pd.read_csv(f"{src}/delta/delta.csv")
S = S[S.h.isin(Dl.h.unique()) & S.seed.isin(Dl.seed.unique())]
bins = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20]
fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
for X, c, lab, d in ((S, GREY, "80 mm opening", 10), (Dl, BLUE, "70 mm opening", 5)):
    g = X.groupby(pd.cut(X.e_trig * 1e3, bins), observed=True).ok
    x = [(i.left + i.right) / 2 for i in g.mean().index]
    lo, hi = wilson(g.sum().values, g.size().values)
    ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax.plot(x, g.mean().values, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    ax.axvline(d, color=c, ls="--", lw=1)
    ax.text(d + 0.3, 0.06 if d == 5 else 0.14, rf"$\delta$ = {d} mm", color=INK, fontsize=7.5)
ax.text(12.5, 0.62, "80 mm", color=INK, fontsize=8)
ax.text(2.2, 0.58, "70 mm", color=INK, fontsize=8)
ax.set(xlim=(0, 18), ylim=(0, 1), xlabel="estimate error at the trigger [mm] (bin centre)", ylabel="clean grasps (ok)")
style(ax)
save(fig, "fig_delta")

# ---------------------------------------------------------------- fig_effect
import paper_numbers as PN                               # noqa: E402  the rows, as in results/paper_numbers.txt
LABEL = {"accelerating, pooled": "accelerating, pooled (a > 0.025 m/s$^2$)", "turntable": "turntable (a > 0.025 m/s$^2$)",
         "rolling friction, a > 0.025": "rolling friction (a > 0.025 m/s$^2$)",
         "rolling friction, 0 < a <= 0.025": "rolling friction (0 < a $\\leq$ 0.025 m/s$^2$)",
         "varying speed, |a| <= 0.031": "varying speed (|a| $\\leq$ 0.031 m/s$^2$)", "constant speed": "constant speed (a = 0)",
         "static ball": "static ball (a = 0)"}
COLOR = {"acc": BLUE, "low": ORANGE, "zero": GREY}
rows = [(f"{LABEL[r['group']]}, {r['set']}, {r['n']} cases", r["mean"], r["lo"], r["hi"], COLOR[r["kind"]]) for r in PN.effect_rows(src)]
n_fresh = sum(r[0].split(", ")[-2] == "fresh" for r in rows)
fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(rows) + 0.9), constrained_layout=True)
for i, (name, m, lo, hi, c) in enumerate(rows[::-1]):
    ax.plot([100 * lo, 100 * hi], [i, i], color=c, lw=2)
    ax.plot(100 * m, i, "o", color=c, ms=7 if "pooled" in name else 5.5, mec="white", mew=1.2)
    ax.text(max(100 * hi, 0) + 1.5, i, f"{100 * m:+.1f} pts", va="center", color=INK, fontsize=7.5)
ax.axhline(n_fresh - 0.5, color=INK2, lw=0.6, ls=":")                  # fresh cases below, paper cases above
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7.5)
ax.set(xlim=(-55, 100), xlabel="V1 minus baseline, clean grasps [percentage points]\ncase-level 95% bootstrap CI")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig_effect")
print("done")
