"""Every number in the paper outline, recomputed from the result data in results/ (no simulation), each with its source.

  python3 paper_numbers.py ../results       writes ../results/paper_numbers.txt (about 5 min: bootstraps and model fits)

The sections follow the outline: setup, results 7.1-7.7, limitations, timing (Section 3.1), protocol; the last section
lists the outline numbers that have no source in the package. Conventions:
  ok             clean grasp: grasped and lifted with no unwanted contact up to the lift; lifted = column success
  first attempt  ok and no retry; e_trig is the estimate error at the first grasp trigger
  case level     V1 minus baseline of each case's mean ok over its seeds; 95% CI: percentile bootstrap over the cases,
                 20,000 resamples, generator seed 0 for every comparison (as fresh.py)
  McNemar        exact, two-sided, on runs paired by case and seed; Wilson 95% intervals for proportions
  Wilcoxon       signed-rank test of the case-level differences (scipy, default method). Most differences are 0, so
                 the p-value depends on the treatment of zeros: zsplit (zeros share the ranks) and pratt are given,
                 and wilcox (zeros dropped, scipy's default and the source of the p-values in the outline) for reference
paper_figs.py takes the rows of Fig. 6 from effect_rows() here, so the figure and this file agree.
After these, the Phase 2 sections check the new runs against results/PREREGISTRATION_phase2.md (analysis definitions in
results/PHASE2_LOG.md) and end with a table of every primary check; they come last so that the lines above keep their
numbers. The robustness section after them gives logistic GEE odds ratios next to the case bootstrap of the main
comparisons, and Holm-adjusted p-values of the Phase 2 primary checks. The Phase 3 section comes last: the VMC-like
baseline checked against results/PREREGISTRATION_phase3.md. Two exploratory analyses of the Phase 3 test runs, not
preregistered, follow it. Then an addendum (fresh-set rates) and the values plotted in the paper figures that no earlier
section prints; paper_figs.py plots them from the same functions (fig3_rates, fig4_bins, sweep_at_exp1, vmc_effect_rows).
The Phase 4 sections follow (results/PREREGISTRATION_phase4.md), then the exploratory oracle - VMC-like comparison, and
last the values of Fig. 3 as redrawn with the Phase 4 runs (fig3_p4_rates); paper_figs.py plots Fig. 3 from it.
"""
import os
import re
import sys
import inspect
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import rule_model as RM
import test_grasp as TG

A_RULE = 2 * RM.DELTA_MM * 1e-3 / 0.9 ** 2        # rule threshold 2 delta / T_b^2, delta 10 mm, T_b 0.9 s [m/s^2]
LAB = [f"_s{c[0]}_x{c[1]}_y{c[2]}_n{c[3][0]},{c[3][1]}" for c in TG.L]
MOTIONS = (("constant speed", r"line_s\d"), ("varying speed", "line_svarying"), ("rolling friction", "free"), ("turntable", "turn"))
E_BINS = [0, 2.5, 5, 7.5, 10, 15, 20, 30, np.inf]   # estimate error at the trigger [mm]
T_BINS = [0, 0.4, 0.6, 0.8, 1.0, 1.2, np.inf]       # blind time [s]
FIG2_BINS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]     # blind-time bins of Fig. 2a (rule_fig.py)
DELTA_BINS = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20]     # error bins of delta.py and Fig. 4
EFFECT_GROUPS = (("accelerating, pooled", ("rolling", "turntable"), "acc"),
                 ("turntable", ("turntable",), "acc"),
                 ("rolling friction, a > 0.025", ("rolling",), "acc"),
                 ("rolling friction, 0 < a <= 0.025", ("rolling low",), "low"),
                 ("varying speed, |a| <= 0.031", ("varying",), "low"),
                 ("constant speed", ("constant",), "zero"),
                 ("static ball", ("static",), "zero"))


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


def mcnemar(D, key, a, b, val="ok"):
    """Exact two-sided McNemar of b against a on runs paired by case and seed: (fixed, broke, p)."""
    P = D.pivot_table(index=["case", "seed"], columns=key, values=val)[[a, b]].dropna()
    n01, n10 = int(((P[b] == 1) & (P[a] == 0)).sum()), int(((P[a] == 1) & (P[b] == 0)).sum())
    return n01, n10, (min(1.0, 2 * stats.binom.cdf(min(n01, n10), n01 + n10, 0.5)) if n01 + n10 else 1.0)


def case_diff(D, key, a, b, val="ok"):
    """Per case: mean of b minus mean of a over the case's seeds."""
    if D.empty:
        return np.array([])
    C = D.pivot_table(index="case", columns=key, values=val, aggfunc="mean")[[a, b]].dropna()
    return (C[b] - C[a]).values


def boot_draws(d, n=20000):
    """Bootstrap means of d (generator seed 0), the draws behind boot_ci."""
    rng = np.random.default_rng(0)
    return np.array([rng.choice(d, len(d)).mean() for _ in range(n)])


def boot_ci(d, n=20000):
    return np.percentile(boot_draws(d, n), [2.5, 97.5])


def wilcoxon(d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {z: (float(stats.wilcoxon(d, zero_method=z).pvalue) if np.any(d != 0) else 1.0) for z in ("zsplit", "pratt", "wilcox")}


def effect(D, key="method", a="baseline", b="V1"):
    """Case-level effect of b over a: text with mean, bootstrap CI, counts and Wilcoxon p-values."""
    d = case_diff(D, key, a, b)
    if not len(d):
        return "no cases"
    lo, hi = boot_ci(d)
    p = wilcoxon(d)
    return (f"{100 * d.mean():+5.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}], {len(d)} cases ({int((d > 0).sum())} better, "
            f"{int((d < 0).sum())} worse); Wilcoxon p: zsplit {p['zsplit']:.2g}, pratt {p['pratt']:.2g}, wilcox {p['wilcox']:.2g}")


def counts(g, val="ok"):
    k, n = int(g[val].sum()), len(g)
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, CI {100 * lo:.0f}-{100 * hi:.0f}%)"


def head(title):
    return f"\n{'=' * 118}\n{title}\n{'=' * 118}"


# ---------------------------------------------------------------- motion groups (Fig. 6, fresh.py)
def paper_accel(case, seed):
    """Acceleration [m/s^2] of a paper-case run: rolling friction 5/7 mu_r g with mu_r drawn from the seed as in
    tune_vis.run_one, turntable v^2 / r; 0 for a ball at rest and for the kinematic balls."""
    if case.startswith("free") and "_s0.0_" not in case:
        return 5 / 7 * np.random.default_rng([seed, LAB.index(case[4:]), 0]).uniform(0.002, 0.02) * 9.81
    if case.startswith("turn"):
        m = re.match(r"turn_c.*_r([\d.]+)_s([\d.]+)_", case)
        return float(m[2]) ** 2 / float(m[1])
    return 0.0


def groups(X):
    """Motion group of each run (columns case, a): static (speed 0), varying (sine speed, |a| <= 0.031 m/s^2), constant,
    turntable, rolling (a > A_RULE), rolling low (0 < a <= A_RULE)."""
    g = np.select([X.case.str.contains(r"_s0\.0_"), X.case.str.startswith("line_svarying"), X.case.str.startswith("line"),
                   X.case.str.startswith("turn"), X.a > A_RULE], ["static", "varying", "constant", "turntable", "rolling"], "rolling low")
    return pd.Series(g, index=X.index)


def grouped(final, fresh):
    """Baseline and V1 runs of final.csv and fresh.csv with the acceleration a and the motion group g."""
    F = final[final.method.isin(["baseline", "V1"])].copy()
    F["a"] = [paper_accel(c, s) for c, s in zip(F.case, F.seed)]
    Fr = fresh.assign(a=fresh.a.where(~fresh.case.str.contains(r"_s0\.0_"), 0.0))   # column a predates the static-ball fix
    return F.assign(g=groups(F)), Fr.assign(g=groups(Fr))


def effect_rows(src):
    """Fig. 6 rows: V1 - baseline per motion group, paper cases (final.csv) then fresh cases (fresh.csv)."""
    F, Fr = grouped(pd.read_csv(f"{src}/final/final.csv"), pd.read_csv(f"{src}/fresh/fresh.csv"))
    rows = []
    for setname, X in (("paper", F), ("fresh", Fr)):
        for name, gs, kind in EFFECT_GROUPS:
            d = case_diff(X[X.g.isin(gs)], "method", "baseline", "V1")
            if len(d):
                lo, hi = boot_ci(d)
                rows.append(dict(group=name, set=setname, kind=kind, n=len(d), mean=d.mean(), lo=lo, hi=hi, p=wilcoxon(d)))
    return rows


# ---------------------------------------------------------------- blind-time rule helpers
def prep(D):
    """Runs with a grasp trigger: error e [mm], first-attempt success ok1, filter kf (CV / IMM)."""
    D = D[D.e_trig.notna()].copy()
    D["e"], D["ok1"] = 1e3 * D.e_trig, RM.first_attempt(D)
    if "kf" in D:
        D["kf"] = D.kf.str.upper()
    elif "config" in D:
        D["kf"] = D.config.str.split().str[-1]
    return D


def bin_crossing(T, e, d, edges):
    """Blind time at which the bin medians of e reach d, linear between bins (the estimator of the outline)."""
    df = pd.DataFrame({"T": T, "e": e})
    m = df.groupby(pd.cut(df["T"], edges), observed=True).median()
    over = np.flatnonzero(m.e.values > d)
    if not len(over) or over[0] == 0:
        return np.nan
    i = over[0]
    return float(np.interp(d, m.e.values[i - 1:i + 1], m["T"].values[i - 1:i + 1]))


def cell_crossing(D, d):
    """sweep.py / delta.py: medians per blind height h (sorted by blind time), linear crossing of d [mm]."""
    m = D.groupby("h").agg(T=("blind", "median"), e=("e", "median")).sort_values("T")
    over = np.flatnonzero(m.e.values > d)
    return float(np.interp(d, m.e.values[over[0] - 1:over[0] + 1], m["T"].values[over[0] - 1:over[0] + 1])) if len(over) and over[0] else np.nan


def ok_crossing(D, level, val="ok"):
    """delta.py: error [mm] at which success falls through level (linear between the centres of DELTA_BINS)."""
    b = D.groupby(pd.cut(D.e, DELTA_BINS), observed=True)[val].mean()
    x = [(i.left + i.right) / 2 for i in b.index]
    k = int(np.argmax(b.values < level))
    return float(np.interp(level, [b.values[k], b.values[k - 1]], [x[k], x[k - 1]])) if k > 0 else np.nan


def limit_lines(G, label, deltas=(10.0, 5.0), n_boot=2000):
    out = []
    for kf in ("CV", "IMM"):
        g = G[G.kf == kf]
        f = RM.growth(g)
        b = RM.case_boot(g, lambda X: [RM.t_limit(RM.growth(X), d) for d in deltas], n=n_boot)
        lim = "   ".join(f"T({d:g} mm) {RM.t_limit(f, d):.2f} s [{np.percentile(b[:, j], 2.5):.2f}, {np.percentile(b[:, j], 97.5):.2f}]"
                           for j, d in enumerate(deltas))
        out.append(f"  {label:22s} {kf:3s}  e_p0 {f['e0']:.1f} mm, sigma_v {f['v']:4.1f} mm/s, sigma_a {f['a']:4.1f} mm/s^2, "
                   f"sd(log e) {f['s']:.2f}, {f['n']} runs   {lim}")
    return out


def calib_lines(X, d, models, extra=()):
    """Observed vs predicted first-attempt success per error bin; scores of every model."""
    P = {f: RM.p_success(X.e, d, m, f) for f, m in models.items()}
    P.update(extra)
    out = [f"    {name:26s} Brier {s['brier']:.4f}  log-lik/run {s['ll']:+.4f}  AUC {s['auc']:.3f}  mean predicted {s['pred']:.3f} "
           f"(observed {s['obs']:.3f})" for name, s in ((n, RM.scores(p, X.ok1)) for n, p in P.items())]
    b = pd.cut(X.e, E_BINS)
    t = pd.DataFrame({"n": X.groupby(b, observed=True).size(), "observed": X.groupby(b, observed=True).ok1.mean(),
                      **{n: pd.Series(p, index=X.index).groupby(b, observed=True).mean() for n, p in P.items()}})
    out.append("    by error at the trigger [mm]:  " + "  ".join(f"{i.left:g}-{i.right:g}" for i in t.index))
    for c in t.columns:
        out.append(f"      {c:24s} " + "  ".join(f"{v:>{len(f'{i.left:g}-{i.right:g}')}{'d' if c == 'n' else '.2f'}}"
                                                  for i, v in zip(t.index, t[c].values.astype(int) if c == "n" else t[c].values)))
    return out


def tb_lines(X, p, const=False):
    """Observed vs predicted first-attempt success per blind-time bin; const: also the Brier score of a constant guess at
    the observed rate (the test set's own first-attempt rate)."""
    b = pd.cut(X.blind, T_BINS)
    t = pd.DataFrame({"n": X.groupby(b, observed=True).size(), "obs": X.groupby(b, observed=True).ok1.mean(),
                      "pred": pd.Series(p, index=X.index).groupby(b, observed=True).mean()})
    s = RM.scores(p, X.ok1)
    c = f";  constant guess at the observed rate: Brier {np.mean((X.ok1.mean() - X.ok1) ** 2):.4f}" if const else ""
    return [f"    Brier {s['brier']:.4f}  AUC {s['auc']:.3f}  mean predicted {s['pred']:.3f} (observed {s['obs']:.3f}){c}",
            "    by blind time [s], observed vs predicted: " + "   ".join(f"{i.left:g}-{i.right:g}: {r.obs:.2f} vs {r.pred:.2f} (n {int(r.n)})" for i, r in t.iterrows())]


def no_ik(D, key):
    e = D.error.fillna("").str.contains("no IK goal")
    per = e.groupby(D[key].astype(str) if not isinstance(key, list) else D[key].astype(str).agg(" h ".join, axis=1)).mean()
    return f"{int(e.sum())}/{len(D)} = {e.mean():.2%} (largest per {key if isinstance(key, str) else '/'.join(key)}: {per.max():.2%}, '{per.idxmax()}')"


# ---------------------------------------------------------------- the sections
def setup():
    import tune_vis as TV                      # loads the model (sets the working directory to code/)
    import core as C
    import vision as V
    import run_grasp as RG
    import mppi
    k = inspect.signature(mppi.MPPI.__init__).parameters
    t_ref = C.T_CTRL * np.ceil(C.T_SELECT / C.T_CTRL - 1e-9)
    H = TV.HAND
    return [head("Setup (constants in the code; outline Sections 3, 3.1, 3.2, 5)"),
            f"  camera: {V.FPS} Hz, latency {1e3 * V.LATENCY:.0f} ms, frame loss {V.DROP:.0%} long-run in bursts of mean {V.BURST} frames, "
            f"centroid noise {V.JITTER_PX} px, frame accepted if the ball has >= {V.MIN_AREA:.0%} of its expected pixels, {V.CAM_H:g} m high",
            f"  filters: measurement noise {1e3 * V.SIGMA:.1f} mm, IMM switch probability {V.P_SW}, a filter is used once its velocity std "
            f"< {V.V_STD} m/s; calibration error only with run_grasp.py --calib-seed (never in tune_vis.run_one)",
            f"  timing: physics {1e3 * C.DT_PHYS:g} ms, control period {1e3 * C.T_CTRL:g} ms ({1 / C.T_CTRL:.0f} Hz), MPPI K {k['K'].default}, "
            f"H {k['H'].default}; target refresh T_SELECT {1e3 * C.T_SELECT:.1f} ms, on 20 ms ticks every {1e3 * t_ref:.0f} ms "
            f"({1 / t_ref:.0f} Hz, not 30 Hz)",
            f"  V1: line-of-sight weight {H['w_vis']:g} (run_grasp.W_VIS {RG.W_VIS:g}), margin {H['m_vis']} m, height gate "
            f"{H['h_in']}-{H['h_in'] + H['dh']:.2f} m",
            f"  grasp: trigger within {100 * RG.TRIG_POS:g} cm and {RG.TRIG_VEL} m/s, close {RG.T_CLOSE} s, confirmed if the width is within "
            f"{1e3 * RG.W_TOL:g} mm of the ball diameter, out of reach beyond {RG.R_REACH} m, lift {RG.LIFT_H} m; with REOBSERVE off a "
            f"missed grasp still retries (straight to TRACK, run_grasp.REOBS)",
            f"  balls: diameter {2e3 * C.R_BALL:.0f} mm; varying speed {C.V0} + {C.A_SPEED} sin(2 pi t / {C.T_SPEED:g} s) m/s, peak |a| "
            f"{2 * np.pi * C.A_SPEED / C.T_SPEED:.3f} m/s^2; rolling mu_r 0.002-0.02 (deceleration {5 / 7 * 0.002 * 9.81:.3f}-"
            f"{5 / 7 * 0.02 * 9.81:.3f} m/s^2), drawn from the seed for the paper cases, fixed per case for the fresh cases",
            "  finger tolerance delta = (opening - ball diameter) / 2: 80 mm -> 10 mm, 70 mm (delta.py) -> 5 mm; the controller's "
            "finger model stays at 40 mm per finger in the delta test",
            f"  rule threshold 2 delta / T_b^2 (delta 10 mm, T_b 0.9 s): {A_RULE:.4f} m/s^2"]


# ---------------------------------------------------------------- Phase 2 (results/PREREGISTRATION_phase2.md)
CHECKS, IK_REDO = [], []                            # primary checks and the comparisons redone without 'no IK goal' units
PTS, RATE = (lambda v: f"{100 * v:+.1f}"), (lambda v: f"{v:.3f}")


def p_median(m, g, d, par):
    """First-attempt success at median errors m [mm], averaged over the log-normal spread of g (as RM.p_success_tb)."""
    x, w = RM._GH
    w = w / w.sum()
    return np.array([np.sum(w * RM.p_success(mi * np.exp(g["s"] * x), d, par)) for mi in np.atleast_1d(m)])


def runs(X, g, d, par, bias=None):
    """Runs X with ok1, the trigger flag t, the flag ik ('no IK goal') and, for triggered runs, the frozen rule's prediction
    p from the blind time (growth g, tolerance d [mm]); bias [mm] per run is added in quadrature to the median error."""
    X = X.assign(ok1=RM.first_attempt(X), t=X.blind.notna() & X.e_trig.notna(), p=np.nan,
                 ik=X.error.fillna("").str.contains("no IK goal"))
    m = RM.median_curve(g, X.blind[X.t].values)
    X.loc[X.t, "p"] = p_median(m if bias is None else np.sqrt(m ** 2 + bias[X.t.values] ** 2), g, d, par)
    return X


def rate(X, col="ok1", draws=False):
    """Rate pooled over the runs X, with its 95% percentile-bootstrap CI over the cases (RM.case_boot: 2000, seed 0);
    draws: also the bootstrap draws."""
    b = RM.case_boot(X[["case", col]], lambda Y: Y[col].mean())
    return (X[col].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)) + ((b,) if draws else ())


def unit(X):
    return X.case + "|" + X.seed.astype(str) + ("|" + X.h.astype(str) if "h" in X else "")


def outcome(X):
    """Outcome class of each run (columns of runs()): no IK goal, ok, bump (ball touched before the trigger or by a
    non-finger link), other contact (self or ground), timeout (no trigger), miss."""
    return pd.Series(np.select([X.ik, X.ok == 1, (X.ball_before_trigger > 0) | (X.ball_other > 0), (X.self > 0) | (X.ground > 0),
                                X.t_grasp.isna()], ["no IK goal", "ok", "bump", "other contact", "timeout"], "miss"), index=X.index)


def contrast(arms, w, col, trig, drop=()):
    """Per case: the sum over the arms of w times the case's mean of col (over its triggered runs if trig), for the cases
    with such runs in every arm; units in drop are left out of every arm. Returns the values and the cases left out."""
    keep = lambda X: X[~unit(X).isin(drop) & (X.t | (not trig))]
    M = pd.concat({k: keep(X).groupby("case")[col].mean() for k, X in arms.items()}, axis=1)
    n = max(X.case.nunique() for X in arms.values())
    M = M.dropna()
    return sum(w[k] * M[k] for k in w), n - len(M)


def judge(kind, pred, est, lo, hi):
    """Met as preregistered: value inside the CI; zero: CI contains 0; > 0: CI above 0; <= 0: CI not entirely above 0;
    brier: the rule's Brier score below the constant guess (est = difference)."""
    return {"value": lambda: lo <= pred <= hi, "zero": lambda: lo <= 0 <= hi, ">0": lambda: lo > 0, "<=0": lambda: lo <= 0,
            "brier": lambda: est < 0}[kind]()


def record(cid, what, kind, pred, pre, est, lo, hi, fmt=PTS, met=None, boot=None):
    """Register a primary check (boot: the bootstrap draws behind its CI); returns its verdict, with whether the pre-run
    number lies inside the CI."""
    met = judge(kind, pred, est, lo, hi) if met is None else met
    pre_in = None if pre is None or np.isnan(lo) else bool(lo <= pre <= hi)
    CHECKS.append(dict(id=cid, what=what, kind=kind, pred=pred, pre=pre, est=est, lo=lo, hi=hi, met=bool(met), pre_in=pre_in, fmt=fmt,
                       boot=boot))
    return f"[{cid}] " + ("met" if met else "NOT MET") + ("" if pre_in is None else f"; pre-run {fmt(pre)} {'inside' if pre_in else 'outside'} the CI")


def compare(L, name, arms, w, cid=None, kind="value", pre=None, col="ok1", trig=True, what=None):
    """A paired comparison: the per-case contrast w of the arms, its mean, CI (boot_ci) and Wilcoxon p; on triggered runs
    also the conditional prediction (the same contrast of p). Then the 'no IK goal' runs per arm and, if two arms differ by
    more than 2, the comparison again without every unit in which an arm had one. cid: a primary check; kind None: no
    prediction, reported only."""
    def est(drop=()):
        d, nd = contrast(arms, w, col, trig, drop)
        b = boot_draws(d.values)
        return (d, nd, *np.percentile(b, [2.5, 97.5]), contrast(arms, w, "p", True, drop)[0].mean() if trig else None, b)
    d, nd, lo, hi, pred, b = est()
    p = wilcoxon(d.values)
    v = (record(cid, what or name, kind, pred, pre, d.mean(), lo, hi, boot=b) if cid else "reported (secondary)" if kind is None else
         ("met" if judge(kind, pred, d.mean(), lo, hi) else "not met") + " (secondary)")
    L.append(f"  {name}: {PTS(d.mean())} pts [{PTS(lo)}, {PTS(hi)}] (width {100 * (hi - lo):.1f}), {len(d)} cases"
             + (f" ({nd} left out: no {'triggered ' if trig else ''}run in every arm)" if nd else "")
             + f"; Wilcoxon p zsplit {p['zsplit']:.2g}, pratt {p['pratt']:.2g}, wilcox {p['wilcox']:.2g}"
             + ("" if pred is None else f"; conditional prediction {PTS(pred)}") + f": {v}")
    k = {a: int(X.ik.sum()) for a, X in arms.items()}
    s = "      no IK goal per arm: " + ", ".join(f"{a} {n}" for a, n in k.items())
    if max(k.values()) - min(k.values()) > 2:
        drop = pd.concat([unit(X[X.ik]) for X in arms.values()]).unique()
        d2, _, lo2, hi2, pred2, _ = est(drop)
        v2 = "reported" if kind is None else "met" if judge(kind, pred2, d2.mean(), lo2, hi2) else "not met"
        s += (f"; they differ by more than 2, so again without the {len(drop)} units with one: {PTS(d2.mean())} [{PTS(lo2)}, "
              f"{PTS(hi2)}], {len(d2)} cases" + ("" if pred2 is None else f", conditional prediction {PTS(pred2)}") + f": {v2}")
        IK_REDO.append(f"{cid or 'secondary'} {what or name.strip()}: {v.split(';')[0].split('] ')[-1]} -> without them {v2}")
    L.append(s)


def phase2(src, par, gr, gs):
    """The Phase 2 sections: every preregistered check of the new runs, then the table of the primary checks."""
    import vision as V
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    CHECKS.clear()
    IK_REDO.clear()
    L = [head("Phase 2: new runs checked against results/PREREGISTRATION_phase2.md (analysis definitions: results/PHASE2_LOG.md)")]
    say = L.append
    say(f"  frozen rule: model C p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, delta_perp {par['delta_perp']:.3f} mm; growth (e0 mm, "
        "v mm/s, a mm/s^2, s): " + "; ".join(f"{n} {kf} {g[kf]['e0']:.2f}, {g[kf]['v']:.2f}, {g[kf]['a']:.2f}, {g[kf]['s']:.2f}"
                                             for n, g in (("natural", gr), ("sweep", gs)) for kf in ("CV", "IMM")))
    say("  met: the conditional prediction (the frozen rule on the new runs' blind times) lies inside the 95% CI; zero: the CI contains 0;")
    say("  > 0: the CI lies above 0; <= 0: the CI does not lie entirely above 0; Brier: below a constant guess at the observed rate.")
    say("  pre-run: the number in the preregistration (reported, not judged). Rates: case bootstrap, 2000 resamples; differences: paired")
    say("  per case, boot_ci (20,000), Wilcoxon zsplit / pratt / wilcox. A 'no IK goal' run records no trigger: it is outside every")
    say("  first-attempt rate of triggered runs and a failure in every rate of all runs.")

    # ------------------------------------------------------------ Exp. 1
    say(head("Phase 2, Exp. 1: finger tolerance, finger model matched (delta_matched/delta_matched.csv). 85 mm: a simulated hand widened "
             "beyond the Franka Hand's 80 mm; only the tolerance changes"))
    DM, Dl = rd("delta_matched/delta_matched.csv"), rd("delta/delta.csv")
    pre_a = {("CV", 70): .35, ("CV", 75): .47, ("CV", 85): .61, ("IMM", 70): .54, ("IMM", 75): .70, ("IMM", 85): .84}
    pre_c = {("CV", 70): .33, ("CV", 75): .49, ("CV", 85): .71, ("IMM", 70): .74, ("IMM", 75): .95, ("IMM", 85): 1.28}
    sec = []
    for kf in ("CV", "IMM"):
        for o in (70, 75, 85):
            d = (o - 60) / 2
            X = runs(DM[(DM.opening == o) & (DM.kf == kf.lower())], gs[kf], d, par)
            T = X[X.t]
            say(f"  {kf} {o} mm (delta {d:g} mm): {len(T)} of {len(X)} runs triggered ({int(X.ik.sum())} 'no IK goal'), median blind "
                f"{T.blind.median():.2f} s")
            e, lo, hi, b = rate(T, draws=True)
            say(f"    a. first attempt (triggered) {e:.3f} [{lo:.3f}, {hi:.3f}] (width {hi - lo:.3f}); conditional prediction {T.p.mean():.3f}: "
                + record(f"1a {kf} {o}", f"Exp. 1a {kf} {o} mm: first attempt (triggered)", "value", T.p.mean(), pre_a[kf, o], e, lo, hi, RATE,
                         boot=b))
            br = lambda Y: np.mean((Y.p - Y.ok1) ** 2) - np.mean((Y.ok1.mean() - Y.ok1) ** 2)
            b = RM.case_boot(T[["case", "p", "ok1"]], br)
            e, lo, hi = br(T), np.percentile(b, 2.5), np.percentile(b, 97.5)
            say(f"    b. Brier {np.mean((T.p - T.ok1) ** 2):.4f} vs constant guess {np.mean((T.ok1.mean() - T.ok1) ** 2):.4f}: difference {e:+.4f} "
                f"[{lo:+.4f}, {hi:+.4f}] (width {hi - lo:.4f}); AUC {RM.scores(T.p, T.ok1)['auc']:.3f}: "
                + record(f"1b {kf} {o}", f"Exp. 1b {kf} {o} mm: Brier, rule - constant guess", "brier", None, None, e, lo, hi, lambda v: f"{v:+.4f}",
                         boot=b))
            Xe = X[X.e_trig.notna()]                                             # RM.limit, keeping its draws
            b = RM.case_boot(Xe, lambda Y: RM.t_limit(RM.growth(Y), d))
            t, lo, hi = RM.t_limit(RM.growth(Xe), d), np.percentile(b, 2.5), np.percentile(b, 97.5)
            say(f"    c. blind-time limit (median error reaches {d:g} mm), new runs {t:.2f} s [{lo:.2f}, {hi:.2f}] (width {hi - lo:.2f}); sweep "
                f"growth {RM.t_limit(gs[kf], d):.2f} s: " + record(f"1c {kf} {o}", f"Exp. 1c {kf} {o} mm: blind-time limit [s]", "value",
                                                                  RM.t_limit(gs[kf], d), pre_c[kf, o], t, lo, hi, lambda v: f"{v:.2f}",
                                                                  boot=b))
            out = []
            for i, Y in T.groupby(pd.cut(T.blind, T_BINS), observed=True):
                e, lo, hi = rate(Y)
                sec.append(lo <= Y.p.mean() <= hi)
                out.append(f"{i.left:g}-{i.right:g}: {e:.2f} [{lo:.2f}, {hi:.2f}] vs {Y.p.mean():.2f}{'' if sec[-1] else ' not met'} (n {len(Y)})")
            say("    per blind-time bin (secondary), observed [CI] vs conditional prediction: " + "   ".join(out))
    say(f"  per-bin checks (secondary): {sum(sec)} of {len(sec)} met")
    say("  d (secondary). 70 mm, finger model matched minus unmatched (delta/delta.csv), paired per case over h and seeds; the rule predicts 0:")
    for kf in ("CV", "IMM"):
        A = {"matched": runs(DM[(DM.opening == 70) & (DM.kf == kf.lower())], gs[kf], 5.0, par), "unmatched": runs(Dl[Dl.kf == kf.lower()], gs[kf], 5.0, par)}
        for col, lab in (("ok1", "first attempt, all runs"), ("ok", "ok, all runs")):
            compare(L, f"  {kf}, {lab}", A, {"matched": 1, "unmatched": -1}, kind="zero", col=col, trig=False)

    # ------------------------------------------------------------ Exp. 2
    say(head("Phase 2, Exp. 2: mechanism 2x2. F: filter of the estimate the controller uses; M: motion model of the MPPI target "
             "(mechanism/mechanism.csv; the F = M cells are rule/rule.csv V1 CV and V1 IMM)"))
    Mc, rule = rd("mechanism/mechanism.csv"), rd("rule/rule.csv")
    cells = {"F CV, M CV": rule[rule.config == "V1 CV"], "F CV, M IMM": Mc[Mc.cell == "F CV, M IMM"],
             "F IMM, M CV": Mc[Mc.cell == "F IMM, M CV"], "F IMM, M IMM": rule[rule.config == "V1 IMM"]}
    A = {k: runs(X, gr[k.split(",")[0][2:]], 10.0, par) for k, X in cells.items()}
    pre = {"F CV, M IMM": .51, "F IMM, M CV": .76}
    for k, X in A.items():
        T = X[X.t]
        e, lo, hi, b = rate(T, draws=True)
        v = record(f"2.{1 + list(pre).index(k)}", f"Exp. 2 {k}: first attempt (triggered)", "value", T.p.mean(), pre[k], e, lo, hi, RATE,
                   boot=b) if k in pre else "fit data"
        say(f"  {k:12s}  first attempt (triggered) {e:.3f} [{lo:.3f}, {hi:.3f}] (width {hi - lo:.3f}), {len(T)} of {len(X)} runs; "
            f"conditional prediction {T.p.mean():.3f}: {v}")
        say(f"                first attempt (all runs) {X.ok1.mean():.3f}, ok {X.ok.mean():.3f}; median blind {T.blind.median():.2f} s; at the start "
            f"of the blind phase median e_p0 {1e3 * T.e_p0.median():.1f} mm, e_v0 {1e3 * T.e_v0.median():.1f} mm/s; 'no IK goal' {int(X.ik.sum())}")
    ev = {k: (1e3 * X[X.t].e_p0.median(), 1e3 * X[X.t].e_v0.median()) for k, X in A.items()}
    say("  F changes the estimate at the start of the blind phase, not only the forecast during it: median e_p0 and e_v0 " + ";  ".join(
        f"{k} {p:.1f} mm, {v:.1f} mm/s" for k, (p, v) in ev.items()))
    h = 0.5
    compare(L, "main effect of F (IMM - CV, mean over M), first attempt (triggered)", A,
            {"F IMM, M CV": h, "F IMM, M IMM": h, "F CV, M CV": -h, "F CV, M IMM": -h}, cid="2.3", pre=.257, what="Exp. 2 main effect of F")
    compare(L, "main effect of M (IMM - CV, mean over F), first attempt (triggered)", A,
            {"F CV, M IMM": h, "F IMM, M IMM": h, "F CV, M CV": -h, "F IMM, M CV": -h}, cid="2.4", pre=0.0, what="Exp. 2 main effect of M")
    compare(L, "interaction (M effect with F IMM minus with F CV), first attempt (triggered)", A,
            {"F IMM, M IMM": 1, "F IMM, M CV": -1, "F CV, M IMM": -1, "F CV, M CV": 1}, cid="2.5", pre=0.0, what="Exp. 2 interaction F x M")

    # ------------------------------------------------------------ Exp. 3
    say(head("Phase 2, Exp. 3: accelerations near the threshold, and static balls (near_threshold/near_threshold.csv, IMM, seeds 3-5)"))
    N = runs(rd("near_threshold/near_threshold.csv"), gr["IMM"], 10.0, par)
    mov = N.group.isin(["turntable", "rolling"])
    G = {"static": N.group == "static", f"0.005 <= a <= {A_RULE:.4f}": mov & (N.a <= A_RULE), f"{A_RULE:.4f} < a <= 0.06": mov & (N.a > A_RULE)}
    W, arm = {"V1": 1, "baseline": -1}, (lambda X: {"V1": X[X.method == "V1"], "baseline": X[X.method == "baseline"]})
    for i, (name, kind, pre) in enumerate(zip(G, ("<=0", "<=0", ">0"), (.130, .231, .153))):
        X = N[G[name]]
        say(f"  {name}: {X.case.nunique()} cases ({', '.join(f'{g} {n}' for g, n in X.drop_duplicates('case').group.value_counts().items())}); "
            f"median blind baseline {X[(X.method == 'baseline') & X.t].blind.median():.2f} s, V1 {X[(X.method == 'V1') & X.t].blind.median():.2f} s")
        compare(L, f"  threshold rule ({kind.replace('<=', '<= ').replace('>', '> ')}), V1 - baseline in ok (all runs)", arm(X), W,
                cid=f"3.{2 * i + 1}", kind=kind, col="ok", trig=False, what=f"Exp. 3 {name}: threshold rule, ok gain")
        compare(L, "  probabilistic rule, V1 - baseline in first attempt (triggered)", arm(X), W, cid=f"3.{2 * i + 2}", pre=pre,
                what=f"Exp. 3 {name}: probabilistic rule, gain")
        for g in (("turntable", "rolling") if i else ()):
            Y = X[X.group == g]
            compare(L, f"    {g} only, ok (all runs)", arm(Y), W, kind=kind, col="ok", trig=False)
            compare(L, f"    {g} only, first attempt (triggered)", arm(Y), W)
    S = N[N.group == "static"]
    S = S.assign(cls=outcome(S))
    c = S.groupby("method").cls.value_counts().unstack(fill_value=0).reindex(
        columns=["ok", "bump", "other contact", "timeout", "miss", "no IK goal"], fill_value=0)
    say("  static balls, outcome per method (60 runs each): " + ";  ".join(f"{m}: " + ", ".join(f"{k} {int(c.loc[m, k])}" for k in c.columns)
                                                                         for m in ("baseline", "V1")))
    same = (c.loc["V1", "bump"] > c.loc["baseline", "bump"] and c.miss.sum() == 0 and
            all(c.loc["V1", k] <= c.loc["baseline", k] for k in ("other contact", "timeout", "miss", "no IK goal")))
    say(f"  the existing runs' pattern (every extra V1 failure a bump, no miss; secondary): {'met' if same else 'not met'}")
    B = S[S.cls == "bump"]
    for m, g in B.groupby("method"):
        say(f"  static bumps, {m}: {len(g)} runs; ball touched before the trigger in {int((g.ball_before_trigger > 0).sum())}, by a non-finger "
            f"link in {int((g.ball_other > 0).sum())}; first robot-ball contact (controller state / robot body): "
            + ", ".join(f"{st} / {bd} {n}" for (st, bd), n in g.groupby(["touch_state", "touch_body"], dropna=False).size().items()))

    # ------------------------------------------------------------ Exp. 4
    say(head("Phase 2, Exp. 4: target refreshed every 20 ms tick (a: refresh/refresh.csv vs rule/rule.csv; b: refresh_delta/ vs Exp. 1, 70 mm IMM)"))
    nom = {m: runs(rule[rule.config == f"{m} IMM"], gr["IMM"], 10.0, par) for m in ("baseline", "V1")}
    Rf = rd("refresh/refresh.csv")
    ref = {m: runs(Rf[Rf.method == f"{m} IMM"], gr["IMM"], 10.0, par) for m in ("baseline", "V1")}
    for i, m in enumerate(("baseline", "V1")):
        A = {"refresh": ref[m], "nominal": nom[m]}
        say(f"  a. {m} IMM, refresh vs nominal: first attempt (triggered) {ref[m][ref[m].t].ok1.mean():.3f} vs {nom[m][nom[m].t].ok1.mean():.3f}; "
            f"median e_trig {1e3 * ref[m].e_trig.median():.1f} vs {1e3 * nom[m].e_trig.median():.1f} mm; median blind "
            f"{ref[m].blind.median():.2f} vs {nom[m].blind.median():.2f} s")
        compare(L, "    change, first attempt (triggered)", A, {"refresh": 1, "nominal": -1}, cid=f"4.{i + 1}", pre=0.0,
                what=f"Exp. 4a {m}: refresh - nominal")
        compare(L, "    change, first attempt (all runs)", A, {"refresh": 1, "nominal": -1}, kind="zero", col="ok1", trig=False)
        compare(L, "    change, ok (all runs)", A, {"refresh": 1, "nominal": -1}, kind="zero", col="ok", trig=False)
    compare(L, "  a. change of the V1 - baseline gain, first attempt (triggered)",
            {"V1 refresh": ref["V1"], "baseline refresh": ref["baseline"], "V1 nominal": nom["V1"], "baseline nominal": nom["baseline"]},
            {"V1 refresh": 1, "baseline refresh": -1, "V1 nominal": -1, "baseline nominal": 1}, cid="4.3", pre=0.0, what="Exp. 4a change of the gain")
    for m in ("baseline", "V1"):
        n01, n10, p = mcnemar(pd.concat([ref[m].assign(arm="refresh"), nom[m].assign(arm="nominal")]), "arm", "nominal", "refresh")
        o = pd.DataFrame({"refresh": outcome(ref[m]).value_counts(), "nominal": outcome(nom[m]).value_counts()}).fillna(0).astype(int)
        say(f"  a. exploratory (not preregistered), {m} IMM outcomes (runs), refresh vs nominal: " + ", ".join(
            f"{k} {o.refresh[k]} vs {o.nominal[k]}" for k in ("ok", "bump", "other contact", "timeout", "miss", "no IK goal") if k in o.index)
            + f"; ok fixed {n01}, broke {n10}, McNemar p = {p:.2g}")
    RD, E1 = (runs(X, gs["IMM"], 5.0, par) for X in (rd("refresh_delta/delta_matched.csv"), DM[(DM.opening == 70) & (DM.kf == "imm")]))
    say(f"  b. delta 5 mm (70 mm, IMM, finger model matched), refresh vs Exp. 1: first attempt (triggered) {RD[RD.t].ok1.mean():.3f} vs "
        f"{E1[E1.t].ok1.mean():.3f}; median e_trig {1e3 * RD.e_trig.median():.1f} vs {1e3 * E1.e_trig.median():.1f} mm")
    compare(L, "    change, first attempt (triggered)", {"refresh": RD, "Exp. 1": E1}, {"refresh": 1, "Exp. 1": -1}, cid="4.4", pre=0.0,
            what="Exp. 4b delta 5 mm: refresh - Exp. 1")

    # ------------------------------------------------------------ Exp. 5
    say(head("Phase 2, Exp. 5: sensitivity, one condition at a time (sensitivity/sensitivity.csv vs rule/rule.csv)"))
    say(f"  nominal (rule.csv, fit data): first attempt (triggered) baseline {nom['baseline'][nom['baseline'].t].ok1.mean():.3f}, V1 "
        f"{nom['V1'][nom['V1'].t].ok1.mean():.3f}; predicted {nom['baseline'].p.mean():.3f}, {nom['V1'].p.mean():.3f}")
    b05 = {s: 1e3 * np.sqrt(tx ** 2 + ty ** 2 + 0.25 * (yaw ** 2 + sc ** 2)) for s in range(3, 8)
           for tx, ty, yaw, sc in [V.draw_calib(np.random.default_rng(s))]}
    say("  calibration error (vision.draw_calib, run seed): RMS bias at r = 0.5 m " + ", ".join(f"seed {s} {b:.1f} mm" for s, b in b05.items()))
    Sn = rd("sensitivity/sensitivity.csv")
    pre = {"calib": (-.029, -.062, .120), "latency": (0.0, 0.0, .154), "fps15": (-.008, -.006, .155), "height2.5": (None, None, None)}
    for j, cond in enumerate(pre):
        A = {}
        for m in ("baseline", "V1"):
            X = Sn[(Sn.condition == cond) & (Sn.method == f"{m} IMM")]
            A[m] = runs(X, gr["IMM"], 10.0, par, X.seed.map(b05).values if cond == "calib" else None)
        say(f"  {cond}: first attempt (triggered) baseline {A['baseline'][A['baseline'].t].ok1.mean():.3f}, V1 {A['V1'][A['V1'].t].ok1.mean():.3f}; "
            f"ok {A['baseline'].ok.mean():.3f}, {A['V1'].ok.mean():.3f}; median blind {A['baseline'].blind.median():.2f}, {A['V1'].blind.median():.2f} s; "
            f"median e_trig {1e3 * A['baseline'].e_trig.median():.1f}, {1e3 * A['V1'].e_trig.median():.1f} mm")
        for i, m in enumerate(("baseline", "V1")):
            compare(L, f"    {m}: change vs nominal, first attempt (triggered)", {cond: A[m], "nominal": nom[m]}, {cond: 1, "nominal": -1},
                    cid=f"5.{3 * j + i + 1}", pre=pre[cond][i], what=f"Exp. 5 {cond}, {m}: change vs nominal")
            compare(L, f"    {m}: change vs nominal, ok (all runs; no prediction)", {cond: A[m], "nominal": nom[m]}, {cond: 1, "nominal": -1},
                    kind=None, col="ok", trig=False)
        compare(L, "    gain V1 - baseline, first attempt (triggered)", A, W, cid=f"5.{3 * j + 3}", pre=pre[cond][2],
                what=f"Exp. 5 {cond}: gain V1 - baseline")
        compare(L, "    gain V1 - baseline, ok (all runs; secondary)", A, W, kind=">0", col="ok", trig=False)

    # ------------------------------------------------------------ Exp. 6
    say(head("Phase 2, Exp. 6: rerun of the 166 never-blind rows of final/final.csv from before the blind-time fix (neverblind_rerun/)"))
    final = rd("final/final.csv")
    nb = final[final.method == "never-blind"]
    old = nb[nb.blind < 0.04].set_index(["case", "seed"])
    new = rd("neverblind_rerun/neverblind_rerun.csv").set_index(["case", "seed"]).loc[old.index]
    cols = [k for k in new.columns if k not in ("blind", "e_p0", "e_v0", "wall_s")]
    eq = pd.DataFrame({k: (old[k] == new[k]) | (old[k].isna() & new[k].isna()) for k in cols})
    n_same = int(eq.all(axis=1).sum())
    say(f"  compared columns: {', '.join(cols)} ('placed' is not written by the current code)")
    say(f"  i. identical in every compared column: {n_same} of {len(new)} runs" + ("" if n_same == len(new) else "; differing runs per column: "
        + ", ".join(f"{k} {int((~eq[k]).sum())}" for k in cols if (~eq[k]).any())) + f"; ok {int(new.ok.sum())} of {len(new)} (was "
        f"{int(old.ok.sum())}): " + record("6.1", "Exp. 6 outcomes of the 166 reruns identical", "exact", None, None, n_same, np.nan, np.nan,
                                         lambda v: f"{v:.0f}", met=n_same == len(new)))
    say(f"  ii. new blind times: min {new.blind.min():.3f} s, median {new.blind.median():.3f} s, quartiles {new.blind.quantile(.25):.3f}-"
        f"{new.blind.quantile(.75):.3f} s (recorded before the fix: median {old.blind.median():.3f} s): "
        + record("6.2", "Exp. 6 every new blind time >= 0.040 s [s, min]", "exact", None, None, new.blind.min(), np.nan, np.nan,
                 lambda v: f"{v:.3f}", met=new.blind.min() >= 0.04 - 1e-9))
    B = pd.concat([nb[nb.blind >= 0.04][["case", "blind"]], new.reset_index()[["case", "blind"]]]).dropna()
    b = RM.case_boot(B, lambda Y: Y.blind.median())
    e, lo, hi = B.blind.median(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    say(f"  iii. median blind time of the {len(B)} triggered never-blind runs (the {int((nb.blind >= 0.04).sum())} rows with a recorded blind time "
        f">= 0.04 s + the reruns; the {int((nb.blind >= 0.04).sum())} alone: median {nb[nb.blind >= 0.04].blind.median():.3f} s): {e:.3f} s "
        f"[{lo:.3f}, {hi:.3f}] (width {hi - lo:.3f}), was {nb.blind.median():.3f} s as recorded: "
        + record("6.3", "Exp. 6 median blind time of the 355 runs [s]", "value", 0.13, 0.13, e, lo, hi, lambda v: f"{v:.3f}",
                 boot=b))

    # ------------------------------------------------------------ all primary checks
    say(head("Phase 2: every primary check (met / not met on the conditional prediction; the pre-run number is reported, not judged)"))
    kinds = {">0": "> 0", "<=0": "<= 0", "zero": "0", "brier": "< 0", "exact": "all"}
    say(f"  {'id':10s} {'check':58s} {'predicted':>9s} {'pre-run':>8s} {'observed':>9s} {'95% CI':>17s} {'width':>6s}  verdict")
    for c in CHECKS:
        f = c["fmt"]
        ci, wd = ("-", "-") if np.isnan(c["lo"]) else (f"[{f(c['lo'])}, {f(c['hi'])}]", f(c["hi"] - c["lo"]).lstrip("+"))
        pred = kinds.get(c["kind"]) or f(c["pred"])
        say(f"  {c['id']:10s} {c['what']:58s} {pred:>9s} {'-' if c['pre'] is None else f(c['pre']):>8s} {f(c['est']):>9s} {ci:>17s} {wd:>6s}  "
            + ("met" if c["met"] else "NOT MET") + ("" if c["pre_in"] is None else f", pre-run {'inside' if c['pre_in'] else 'outside'}"))
    n_pre = [c["pre_in"] for c in CHECKS if c["pre_in"] is not None]
    say(f"  {len(CHECKS)} primary checks: {sum(c['met'] for c in CHECKS)} met, {sum(not c['met'] for c in CHECKS)} not met; pre-run number inside "
        f"the CI in {sum(n_pre)} of {len(n_pre)}. Differences in points, rates and Brier as fractions, limits and blind times in s")
    say("  'no IK goal': comparisons with two arms more than 2 apart, redone without those units: " + ("; ".join(IK_REDO) or "none"))
    say("  'no IK goal' in the Phase 2 runs (as in Limitations above):")
    for name, D, key in (("delta_matched", DM, "opening"), ("mechanism", Mc, "cell"), ("near_threshold", N, "method"), ("refresh", Rf, "method"),
                         ("refresh_delta", RD, "h"), ("sensitivity", Sn, "condition"), ("neverblind_rerun", new, "method")):
        say(f"    {name:20s} {no_ik(D, key)}")
    return L


# ---------------------------------------------------------------- robustness (results/PHASE2_LOG.md, 'Robustness analysis')
def boot_p(b, null):
    """Two-sided bootstrap p-value of the value null from the draws b of a percentile CI (+1 correction)."""
    return min(1.0, 2 * min((np.sum(b <= null) + 1) / (len(b) + 1), (np.sum(b >= null) + 1) / (len(b) + 1)))


def gee(arms, codes, col, trig):
    """Logistic GEE of col on the codes of each arm (arm -> {term: code}): clusters = case, exchangeable working
    correlation, robust covariance, on the runs contrast() uses. Returns the arms with no success or no failure
    (separation: the odds ratio cannot be estimated) and, without them, {term: (odds ratio, lo, hi, p)}."""
    import statsmodels.api as sm
    keep = lambda X: X[X.t] if trig else X
    M = pd.concat({k: keep(X).groupby("case")[col].mean() for k, X in arms.items()}, axis=1).dropna()
    K = {k: keep(X)[keep(X).case.isin(M.index)] for k, X in arms.items()}
    sep = [f"{k} {int(Y[col].sum())}/{len(Y)}" for k, Y in K.items() if Y[col].min() == Y[col].max()]
    if sep:
        return sep, None
    D = pd.concat([Y.assign(**codes[k]) for k, Y in K.items()])
    terms = list(codes[next(iter(arms))])
    r = sm.GEE(D[col].astype(float), sm.add_constant(D[terms].astype(float)), groups=D.case.values, family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = r.conf_int()
    return sep, {t: (np.exp(r.params[t]), np.exp(ci.loc[t, 0]), np.exp(ci.loc[t, 1]), r.pvalues[t]) for t in terms}


def robustness(src, par, gr):
    """Logistic GEE odds ratios next to the case bootstrap of the main comparisons; Holm-adjusted p-values of the Phase 2
    primary checks (after phase2(), which fills CHECKS)."""
    import statsmodels
    from statsmodels.stats.multitest import multipletests
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    L = [head("Robustness: logistic GEE (clusters = case) next to the case bootstrap; Holm-adjusted p-values of the Phase 2 primary checks")]
    say = L.append
    say(f"  GEE: statsmodels {statsmodels.__version__}, logit link, clusters = case, exchangeable working correlation, robust (sandwich) "
        "covariance, Wald 95% CI,")
    say("  on the runs of the bootstrap comparison next to it. 2x2: +-1/2 codes, so a main effect is the odds ratio averaged over the other")
    say("  factor and the interaction is the ratio of the two simple odds ratios. Conclusion: the CI lies above 0 (odds ratio: 1), below it,")
    say("  or contains it (none). Bootstrap: paired per case, boot_ci (20,000). Definitions: results/PHASE2_LOG.md, 'Robustness analysis'.")
    say(f"  {'comparison':52s} {'bootstrap, pts [95% CI]':>23s} {'cases':>5s}  {'odds ratio [95% CI]':>19s} {'p':>7s}  conclusion")
    W, two, res = {"V1": 1, "baseline": -1}, {"V1": {"V1": 1}, "baseline": {"V1": 0}}, []

    def side(label, arms, w, codes, col="ok", trig=False, term="V1"):
        d = contrast(arms, w, col, trig)[0]
        lo, hi = boot_ci(d.values)
        sep, g = gee(arms, codes, col, trig)
        line = f"  {label:52s} {PTS(d.mean()):>6s} [{PTS(lo)}, {PTS(hi)}] {len(d):5d}  "
        if sep:
            res.append((label, "separation"))
            return say(line + f"not estimable: separation ({', '.join(sep)} ok)")
        o, olo, ohi, p = g[term]
        cb, cg = ("+" if a > c else "-" if b < c else "none" for a, b, c in ((lo, hi, 0), (olo, ohi, 1)))
        res.append((label, "same" if cb == cg else "differs"))
        say(line + f"{o:6.2f} [{olo:.2f}, {ohi:.2f}] {p:7.2g}  " + (f"same ({cb})" if cb == cg else f"DIFFERS: bootstrap {cb}, odds ratio {cg}"))

    F, Fr = grouped(rd("final/final.csv"), rd("fresh/fresh.csv"))
    arm = lambda X: {m: X[X.method == m].assign(t=True) for m in ("V1", "baseline")}
    side(f"paper (final.csv), V1 - baseline, all {F.case.nunique()} cases, ok", arm(F), W, two)
    for name, gs, _ in EFFECT_GROUPS:
        side(f"paper, {name}", arm(F[F.g.isin(gs)]), W, two)
    for name, gs, _ in (EFFECT_GROUPS[0], EFFECT_GROUPS[5], EFFECT_GROUPS[6]):
        side(f"fresh, {name}", arm(Fr[Fr.g.isin(gs)]), W, two)
    abl = rd("ablation/ablation.csv").assign(t=True)
    cf = {c: abl[abl.config == c] for c in ("- - R", "V - R", "- I R", "V I R")}
    side("ablation (REOBSERVE on), cost with CV: V - R vs - - R", {"V1": cf["V - R"], "baseline": cf["- - R"]}, W, two)
    side("ablation, cost with IMM: V I R vs - I R", {"V1": cf["V I R"], "baseline": cf["- I R"]}, W, two)
    side("ablation, interaction cost x IMM", cf, {"V I R": 1, "- I R": -1, "V - R": -1, "- - R": 1},
         {c: dict(V=v, I=i, VxI=v * i) for c, v, i in (("- - R", -.5, -.5), ("V - R", .5, -.5), ("- I R", -.5, .5), ("V I R", .5, .5))}, term="VxI")
    rule, Mc = rd("rule/rule.csv"), rd("mechanism/mechanism.csv")
    cells = {"F CV, M CV": rule[rule.config == "V1 CV"], "F CV, M IMM": Mc[Mc.cell == "F CV, M IMM"],
             "F IMM, M CV": Mc[Mc.cell == "F IMM, M CV"], "F IMM, M IMM": rule[rule.config == "V1 IMM"]}
    A = {k: runs(X, gr[k.split(",")[0][2:]], 10.0, par) for k, X in cells.items()}
    c2 = {k: dict(F=f, M=m, FxM=f * m) for k, f, m in (("F CV, M CV", -.5, -.5), ("F CV, M IMM", -.5, .5), ("F IMM, M CV", .5, -.5),
                                                       ("F IMM, M IMM", .5, .5))}
    for t, name, k in (("F", "main effect of F", 1), ("M", "main effect of M", 1), ("FxM", "interaction F x M", 4)):
        side(f"Exp. 2 {name}, first attempt (triggered)", A, {c: k * c2[c][t] for c in A}, c2, "ok1", True, t)
    N = runs(rd("near_threshold/near_threshold.csv"), gr["IMM"], 10.0, par)
    mov = N.group.isin(["turntable", "rolling"])
    for name, m in (("static", N.group == "static"), (f"0.005 <= a <= {A_RULE:.4f}", mov & (N.a <= A_RULE)),
                    (f"{A_RULE:.4f} < a <= 0.06", mov & (N.a > A_RULE))):
        X = N[m]
        side(f"Exp. 3 {name}, ok", {"V1": X[X.method == "V1"], "baseline": X[X.method == "baseline"]}, W, two)
        side(f"Exp. 3 {name}, first attempt (triggered)", {"V1": X[X.method == "V1"], "baseline": X[X.method == "baseline"]}, W, two,
             "ok1", True)
    n = {k: [label for label, x in res if x == k] for k in ("same", "differs", "separation")}
    say(f"  conclusions differ in {len(n['differs'])} of the {len(res) - len(n['separation'])} comparisons with an odds ratio"
        + (": " + "; ".join(n["differs"]) if n["differs"] else "") + f"; not estimable (separation): {'; '.join(n['separation']) or 'none'}")

    T = [c for c in CHECKS if c["boot"] is not None]
    for c in T:
        c["p"] = boot_p(c["boot"], c["pred"] if c["kind"] == "value" else 0.0)
    q = multipletests([c["p"] for c in T], method="holm")[1]
    say("")
    say(f"  Holm over the {len(T)} primary checks with a bootstrap CI ({', '.join(c['id'] for c in CHECKS if c['boot'] is None)}: exact, no test). p: two-sided "
        "bootstrap p from the draws of the check's CI,")
    say("  for the conditional prediction (value checks) or 0 (1b, 3.1, 3.3, 3.5). Verdict at family-wise 5%: a value check is not met if")
    say("  its Holm p < 0.05; 3.1 and 3.3 are not met, and 3.5 met, if the estimate is > 0 and the Holm p < 0.05; 1b keeps its rule.")
    say(f"  {'id':10s} {'check':58s} {'null':>7s} {'p':>8s} {'Holm p':>8s}  verdict -> at family-wise 5%")
    fw = {}
    for c, h in zip(T, q):
        k = c["kind"]
        fw[c["id"]] = (c["met"] if k == "brier" else h >= 0.05 if k == "value" else not (c["est"] > 0 and h < 0.05) if k == "<=0"
                       else c["est"] > 0 and h < 0.05)
        say(f"  {c['id']:10s} {c['what']:58s} {c['fmt'](c['pred']) if k == 'value' else '0':>7s} {c['p']:8.3g} {h:8.3g}  "
            f"{'met' if c['met'] else 'NOT MET'} -> {'met' if fw[c['id']] else 'NOT MET'}")
    nm = [c["id"] for c in T if not c["met"]]
    ch = [c["id"] for c in T if c["met"] != fw[c["id"]]]
    vc = [c for c in T if c["kind"] == "value"]
    say(f"  value checks with p < 0.05 exactly where the 95% CI excludes the prediction: {sum((c['p'] < 0.05) != c['met'] for c in vc)} of "
        f"{len(vc)}")
    say(f"  not met at family-wise 5%: {', '.join(i for i in fw if not fw[i]) or 'none'} ({sum(not fw[i] for i in nm)} of the {len(nm)} "
        f"not met); verdicts that change: {', '.join(ch) or 'none'}")
    return L


# ---------------------------------------------------------------- Phase 3 (results/PREREGISTRATION_phase3.md)
P3_GROUPS = {"accelerating, pooled": ("rolling", "turntable"), "turntable": ("turntable",), "rolling, a > 0.0247": ("rolling",),
             "constant speed": ("constant",), "static": ("static",), "rolling low": ("rolling low",),
             "all": ("static", "varying", "constant", "turntable", "rolling", "rolling low")}
P3_SHORT = {"accelerating, pooled": "accelerating", "rolling, a > 0.0247": "rolling a > 0.0247"}


def p3_runs(src, par, g):
    """The Phase 3 test runs per set and method, with the columns of runs() (growth g, delta 10 mm) and the group g of
    each run: VMC-like (vmc/vmc.csv); baseline and V1 of final.csv (the test's 37 paper cases x seeds 3-7) and fresh.csv
    (136 cases x seeds 3-4); the ungated cost (final.csv, method VMC-style) on the paper cases."""
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    V = rd("vmc/vmc.csv")
    final = rd("final/final.csv")
    F, Fr = grouped(final, rd("fresh/fresh.csv"))
    P, Q = V[V.set == "paper"].copy(), V[V.set == "fresh"].copy()
    P["a"] = [paper_accel(c, s) for c, s in zip(P.case, P.seed)]
    Q["a"] = Q.a.where(~Q.case.str.contains(r"_s0\.0_"), 0.0)
    Fv = final[(final.method == "VMC-style") & final.case.isin(P.case)].copy()
    Fv["a"] = [paper_accel(c, s) for c, s in zip(Fv.case, Fv.seed)]
    A = {"paper": {"VMC-like": P, "baseline": F[(F.method == "baseline") & F.case.isin(P.case)], "V1": F[(F.method == "V1") & F.case.isin(P.case)],
                   "ungated": Fv},
         "fresh": {"VMC-like": Q, "baseline": Fr[Fr.method == "baseline"], "V1": Fr[Fr.method == "V1"]}}
    return {s: {m: runs(X.assign(g=groups(X)), g, 10.0, par) for m, X in d.items()} for s, d in A.items()}


def phase3(src, par, gr):
    """The Phase 3 checks (results/PREREGISTRATION_phase3.md): the VMC-like baseline (vmc/vmc.csv) against the baseline and
    V1 runs of final.csv (the test's 37 paper cases x seeds 3-7) and fresh.csv (136 cases x seeds 3-4). Pre-run numbers
    from PREREGISTRATION_phase3_prerun.md; the selection from tuning_vmc/."""
    import json
    from statsmodels.stats.multitest import multipletests
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    CHECKS.clear()
    IK_REDO.clear()
    g = gr["IMM"]
    L = [head("Phase 3: the VMC-like baseline (vmc/vmc.csv) checked against results/PREREGISTRATION_phase3.md (log: results/PHASE3_LOG.md)")]
    say = L.append
    say(f"  frozen rule as in Phase 2: model C p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, delta_perp {par['delta_perp']:.3f} mm; "
        f"IMM natural-occlusion growth (e0 mm, v mm/s, a mm/s^2, s) {g['e0']:.2f}, {g['v']:.2f}, {g['a']:.2f}, {g['s']:.2f}; delta 10 mm")
    say("  A met: the conditional prediction (the frozen rule on the runs' blind times, paired per case) lies inside the 95% CI. B met: the")
    say("  95% CI lies above 0. C (TOST, margin +-10 pts): 'equivalent' if the 90% CI (percentiles 5 and 95 of the same 20,000 draws) lies")
    say("  inside (-10, +10); 'different' if not and the 95% CI excludes 0; else 'inconclusive'. Pre-run: PREREGISTRATION_phase3_prerun.md")
    say("  (reported, not judged). Paired per case, boot_ci (20,000), Wilcoxon zsplit / pratt / wilcox; paper: final.csv runs of the test's")
    say("  37 cases x seeds 3-7; fresh: fresh.csv, 136 cases x seeds 3-4; groups: paper_numbers.groups, per run.")

    # ------------------------------------------------------------ tuning and the winner
    T, S, best = rd("tuning_vmc/runs.csv"), rd("tuning_vmc/selection.csv"), json.load(open(f"{src}/tuning_vmc/best_params.json"))
    summ = open(f"{src}/tuning_vmc/summary.txt").read()
    rank = re.findall(r"^\d+\. trial (\d+):.*\n\s+search score [\d.]+\s+mean score ([\d.]+)", summ, re.M)
    imp = re.findall(r"^  (\w+)\s+([\d.]+)$", summ.split("parameter importance:")[1], re.M)
    V1f = pd.concat([rd(f"{d}/runs.csv").assign(study=d) for d in ("tuning_vis_night1", "tuning_vis")])
    n1 = V1f.groupby(["study", "trial"]).size()
    nv = T.groupby("trial").size()
    val = sum(len(rd(f"{d}/validation.csv")) for d in ("tuning_vis_night1", "tuning_vis"))
    say(head("Phase 3: tuning budget, the winner and the parameter importance (tuning_vmc/)"))
    say(f"  search, 104 tuning cases x seeds 0-1: VMC-like {len(nv)} trials ({int((nv == 208).sum())} complete, {int((nv == 104).sum())} pruned), "
        f"{len(T)} runs; V1's family (tuning_vis_night1/, tuning_vis/) {len(n1)} trials ({int((n1 == 208).sum())} complete, "
        f"{int((n1 == 104).sum())} pruned), {len(V1f)} runs")
    say(f"  selection: {S.trial.nunique()} candidates x {len(S) // S.trial.nunique()} runs (tuning cases x seeds 2-3) = {len(S)} runs; V1's family "
        f"validation: {val} runs on the paper cases")
    p = best["params"]
    r0 = next(i for i, (t, _) in enumerate(rank, 1) if t == "0")
    say(f"  winner: trial {best['trial']}, mean score per run {best['mean_score']:.4f} (second: trial {rank[1][0]}, {float(rank[1][1]):.4f}); "
        f"w {p['w_vis']:.4g} (alpha = w / 0.1^gamma = {best['alpha']:.4g}), gamma {p['vmc_gamma']:.3f}, zeta {p['zeta']:.3f} m/s,")
    say(f"    d_s {p['d_s']:.4f} m (VMC's published value 0.05 m; searched 0-0.10 m), d_i {best['d_i']:.3f} m (d_i - d_s {p['dd_i']:.3f} m)")
    say(f"  first trial (VMC's published d_s 0.05 m; w 1, gamma 3, zeta 1 m/s, d_i 0.30 m from VMC's project code): selection rank {r0} of "
        f"{len(rank)}, mean score {float(rank[r0 - 1][1]):.4f}")
    say("  parameter importance (optuna fANOVA over the 64 trials, tuning_vmc/summary.txt): " + ", ".join(f"{k} {float(v):.3f}" for k, v in imp))

    # ------------------------------------------------------------ the runs
    A = p3_runs(src, par, g)
    sub = lambda s, grp, ms: {m: A[s][m][A[s][m].g.isin(P3_GROUPS[grp])] for m in ms}
    short = lambda grp: P3_SHORT.get(grp, grp)
    per_arm = lambda Y: "per arm: triggered / runs, median blind [s], median e_trig [mm]: " + "; ".join(
        f"{m} {int(Z.t.sum())}/{len(Z)}, {Z[Z.t].blind.median():.2f}, {1e3 * Z[Z.t].e_trig.median():.1f}" for m, Z in Y.items())
    pre = {k: float(v) / 100 for k, v in re.findall(r"^\| (A\d+) \|[^|]*\|[^|]*\| ([+-]\d+\.\d) \|",
                                                   open(f"{src}/PREREGISTRATION_phase3_prerun.md").read(), re.M)}

    # ------------------------------------------------------------ A
    say(head("Phase 3, A: first attempt (ok1 of triggered runs), the frozen probabilistic rule; VMC-like - baseline (A1-A5), - V1 (A6-A10)"))
    cells = (("paper", "accelerating, pooled"), ("paper", "turntable"), ("paper", "rolling, a > 0.0247"), ("fresh", "accelerating, pooled"),
             ("fresh", "constant speed"))
    for i, (s, grp) in enumerate(cells):
        Y = sub(s, grp, ("VMC-like", "baseline", "V1"))
        say(f"  {s}, {grp}: {Y['VMC-like'].case.nunique()} cases; " + per_arm(Y))
        for j, other in ((i + 1, "baseline"), (i + 6, "V1")):
            compare(L, f"    A{j} VMC-like - {other}", sub(s, grp, ("VMC-like", other)), {"VMC-like": 1, other: -1}, cid=f"A{j}",
                    pre=pre.get(f"A{j}"), what=f"{s}, {short(grp)}: VMC-like - {other}, ok1")
    CHECKS.sort(key=lambda c: int(c["id"][1:]))

    # ------------------------------------------------------------ B
    say(head("Phase 3, B: clean grasps (ok, all runs), VMC-like - baseline > 0 (B1, B2); constant speed reported"))
    arms_b = {f"B{i}": (f"{s}, accelerating: VMC-like - baseline, ok", sub(s, "accelerating, pooled", ("VMC-like", "baseline")))
              for i, s in ((1, "paper"), (2, "fresh"))}
    for cid, (what, X) in arms_b.items():
        say(f"  {what.split(':')[0]}: ok " + ", ".join(f"{m} {counts(Z)}" for m, Z in X.items()))
        compare(L, f"    {cid}", X, {"VMC-like": 1, "baseline": -1}, cid=cid, kind=">0", col="ok", trig=False, what=what)
    X = sub("fresh", "constant speed", ("VMC-like", "baseline"))
    say("  fresh, constant speed: ok " + ", ".join(f"{m} {counts(Z)}" for m, Z in X.items()))
    compare(L, "    VMC-like - baseline (reported)", X, {"VMC-like": 1, "baseline": -1}, kind=None, col="ok", trig=False)

    # ------------------------------------------------------------ C
    say(head("Phase 3, C: VMC-like - V1 in clean grasps (ok, all runs), equivalence (TOST, margin +-10 pts): 90% CI for the label, 95% CI"))
    EQ, arms_c = [], {}

    def equiv(X, drop=()):
        d = contrast(X, {"VMC-like": 1, "V1": -1}, "ok", False, drop)[0]
        l90, h90, l95, h95 = np.percentile(boot_draws(d.values), [5, 95, 2.5, 97.5])
        lab = "equivalent" if -0.10 < l90 and h90 < 0.10 else "different" if l95 > 0 or h95 < 0 else "inconclusive"
        return d, l90, h90, l95, h95, lab

    for cid, s, grp in (("C1", "paper", "all"), ("C2", "fresh", "all"), ("C3", "paper", "accelerating, pooled"), ("C4", "paper", "turntable"),
                        ("C5", "paper", "rolling, a > 0.0247"), ("C6", "paper", "static"), ("C7", "fresh", "accelerating, pooled"),
                        ("C8", "fresh", "constant speed"), ("C9", "fresh", "static")):
        X = sub(s, grp, ("VMC-like", "V1"))
        what = f"{s}, {short(grp)}: VMC-like - V1, ok"
        arms_c[cid] = (what, X)
        d, l90, h90, l95, h95, lab = equiv(X)
        note = " (the 95% CI also excludes 0)" if lab == "equivalent" and (l95 > 0 or h95 < 0) else ""
        say(f"  {cid} {s}, {grp}: {PTS(d.mean())} pts; 90% CI [{PTS(l90)}, {PTS(h90)}], 95% CI [{PTS(l95)}, {PTS(h95)}], {len(d)} cases; ok "
            + ", ".join(f"{m} {int(Z.ok.sum())}/{len(Z)}" for m, Z in X.items()) + f": {lab}{note}")
        k = {m: int(Z.ik.sum()) for m, Z in X.items()}
        line = "      no IK goal per arm: " + ", ".join(f"{m} {n}" for m, n in k.items())
        if max(k.values()) - min(k.values()) > 2:
            drop = pd.concat([unit(Z[Z.ik]) for Z in X.values()]).unique()
            d2, a90, b90, a95, b95, lab2 = equiv(X, drop)
            line += (f"; they differ by more than 2, so again without the {len(drop)} units with one: {PTS(d2.mean())}; 90% CI [{PTS(a90)}, "
                     f"{PTS(b90)}], 95% CI [{PTS(a95)}, {PTS(b95)}]: {lab2}")
            IK_REDO.append(f"{cid} {what}: {lab} -> without them {lab2}")
        say(line)
        EQ.append(dict(id=cid, what=what, est=d.mean(), l90=l90, h90=h90, l95=l95, h95=h95, label=lab + note))

    # ------------------------------------------------------------ static balls
    say(head("Phase 3, static balls (descriptive): outcome per method, classes as in Phase 2 Exp. 3; first contact of the VMC-like bumps"))
    cls = ["ok", "bump", "other contact", "timeout", "miss", "no IK goal"]
    for s in ("paper", "fresh"):
        Y = sub(s, "static", ("baseline", "V1", "VMC-like"))
        say(f"  {s}, {Y['VMC-like'].case.nunique()} cases, {len(Y['VMC-like'])} runs per method: " + ";  ".join(
            f"{m}: " + ", ".join(f"{k} {int((outcome(Z) == k).sum())}" for k in cls) for m, Z in Y.items()))
        for m, Z in Y.items():
            B = Z[outcome(Z) == "bump"]
            say(f"    {m} bumps {len(B)}: ball touched before the trigger in {int((B.ball_before_trigger > 0).sum())}, by a non-finger link in "
                f"{int((B.ball_other > 0).sum())}; first robot-ball contact (controller state / robot body): "
                + (", ".join(f"{st} / {bd} {n}" for (st, bd), n in B.groupby(["touch_state", "touch_body"]).size().items())
                   if "touch_state" in B else "not logged in final.csv / fresh.csv"))

    # ------------------------------------------------------------ reported
    say(head("Phase 3, reported (not judged): the rule on static balls; the other rows of EFFECT_GROUPS"))
    for s, grp in (("paper", "static"), ("fresh", "static"), ("paper", "rolling low"), ("fresh", "turntable"), ("fresh", "rolling, a > 0.0247"),
                   ("fresh", "rolling low")):
        Y = sub(s, grp, ("VMC-like", "baseline", "V1"))
        say(f"  {s}, {grp}: {Y['VMC-like'].case.nunique()} cases; " + per_arm(Y))
        for other in ("baseline", "V1"):
            X = sub(s, grp, ("VMC-like", other))
            compare(L, f"    VMC-like - {other}, first attempt (triggered)", X, {"VMC-like": 1, other: -1}, kind=None)
            if grp != "static":
                compare(L, f"    VMC-like - {other}, ok (all runs)", X, {"VMC-like": 1, other: -1}, kind=None, col="ok", trig=False)

    say(head("Phase 3, reported (not judged): VMC-like against the ungated line-of-sight cost (final.csv, method VMC-style), paper cases"))
    for grp in ("all", "accelerating, pooled"):
        X = sub("paper", grp, ("VMC-like", "ungated"))
        say(f"  {grp}: ok " + ", ".join(f"{m} {counts(Z)}" for m, Z in X.items()))
        compare(L, "    VMC-like - ungated, ok (all runs)", X, {"VMC-like": 1, "ungated": -1}, kind=None, col="ok", trig=False)
        say("    triggered runs: " + ", ".join(f"{m} {int(Z.t.sum())}/{len(Z)}" for m, Z in X.items()) + " (the ungated cost never triggers: no "
            "first-attempt comparison)")

    say(head("Phase 3, reported: logistic GEE odds ratios of VMC-like (clusters = case) for B and C, next to the case bootstrap"))
    say("  GEE as in the robustness section (logit, clusters = case, exchangeable, robust covariance, Wald 95% CI), on the runs of the")
    say("  bootstrap comparison; conclusion: the CI lies above 0 (odds ratio: 1), below it, or contains it (none).")
    say(f"  {'id':4s} {'comparison':46s} {'bootstrap, pts [95% CI]':>23s} {'cases':>5s}  {'odds ratio [95% CI]':>19s} {'p':>7s}  conclusion")
    for cid, (what, X) in {**arms_b, **arms_c}.items():
        other = next(m for m in X if m != "VMC-like")
        d = contrast(X, {"VMC-like": 1, other: -1}, "ok", False)[0]
        lo, hi = boot_ci(d.values)
        sep, r = gee(X, {"VMC-like": {"VMC-like": 1}, other: {"VMC-like": 0}}, "ok", False)
        line = f"  {cid:4s} {what:46s} {PTS(d.mean()):>6s} [{PTS(lo)}, {PTS(hi)}] {len(d):5d}  "
        if sep:
            say(line + f"not estimable: separation ({', '.join(sep)} ok)")
            continue
        o, olo, ohi, pv = r["VMC-like"]
        cb, cg = ("+" if a > c else "-" if b < c else "none" for a, b, c in ((lo, hi, 0), (olo, ohi, 1)))
        say(line + f"{o:6.2f} [{olo:.2f}, {ohi:.2f}] {pv:7.2g}  " + (f"same ({cb})" if cb == cg else f"DIFFERS: bootstrap {cb}, odds ratio {cg}"))

    say(head("Phase 3, reported: Holm-adjusted p over the 12 checks of A and B"))
    for c in CHECKS:
        c["p"] = boot_p(c["boot"], c["pred"] if c["kind"] == "value" else 0.0)
    q = multipletests([c["p"] for c in CHECKS], method="holm")[1]
    say("  p: two-sided bootstrap p from the draws of the check's CI, for the conditional prediction (A) or 0 (B). At family-wise 5%: an A")
    say("  check is not met if its Holm p < 0.05; a B check is met if the estimate is > 0 and its Holm p < 0.05.")
    say(f"  {'id':4s} {'check':52s} {'null':>7s} {'p':>8s} {'Holm p':>8s}  verdict -> at family-wise 5%")
    fw = {}
    for c, h in zip(CHECKS, q):
        fw[c["id"]] = h >= 0.05 if c["kind"] == "value" else c["est"] > 0 and h < 0.05
        say(f"  {c['id']:4s} {c['what']:52s} {PTS(c['pred']) if c['kind'] == 'value' else '0':>7s} {c['p']:8.3g} {h:8.3g}  "
            f"{'met' if c['met'] else 'NOT MET'} -> {'met' if fw[c['id']] else 'NOT MET'}")
    ch = [c["id"] for c in CHECKS if c["met"] != fw[c["id"]]]
    say(f"  verdicts that change at family-wise 5%: {', '.join(ch) or 'none'}")

    # ------------------------------------------------------------ every check
    say(head("Phase 3: every check (A: met / not met on the conditional prediction, pre-run reported; B: 95% CI above 0; C: equivalence)"))
    say(f"  {'id':4s} {'check':52s} {'predicted':>9s} {'pre-run':>8s} {'observed':>9s} {'95% CI':>17s} {'width':>6s}  verdict")
    for c in CHECKS:
        pred = "> 0" if c["kind"] == ">0" else PTS(c["pred"])
        pr = "-" if c["pre"] is None else PTS(c["pre"])
        ci, wd = f"[{PTS(c['lo'])}, {PTS(c['hi'])}]", PTS(c["hi"] - c["lo"]).lstrip("+")
        say(f"  {c['id']:4s} {c['what']:52s} {pred:>9s} {pr:>8s} {PTS(c['est']):>9s} {ci:>17s} {wd:>6s}  " + ("met" if c["met"] else "NOT MET")
            + ("" if c["pre_in"] is None else f", pre-run {'inside' if c['pre_in'] else 'outside'}"))
    say(f"  {'id':4s} {'check':52s} {'observed':>9s} {'90% CI (label)':>17s} {'95% CI':>17s}  label (margin +-10 pts)")
    for e in EQ:
        c90, c95 = (f"[{PTS(e['l' + k])}, {PTS(e['h' + k])}]" for k in ("90", "95"))
        say(f"  {e['id']:4s} {e['what']:52s} {PTS(e['est']):>9s} {c90:>17s} {c95:>17s}  {e['label']}")
    n_pre = [c["pre_in"] for c in CHECKS if c["pre_in"] is not None]
    na = [c for c in CHECKS if c["kind"] == "value"]
    say(f"  A: {sum(c['met'] for c in na)} of {len(na)} met; B: {sum(c['met'] for c in CHECKS if c['kind'] == '>0')} of 2 met; pre-run number inside "
        f"the CI in {sum(n_pre)} of {len(n_pre)}; C: " + ", ".join(f"{k} {sum(e['label'].startswith(k) for e in EQ)}"
                                                                    for k in ("equivalent", "different", "inconclusive")))
    say("  'no IK goal': comparisons with two arms more than 2 apart, redone without those units: " + ("; ".join(IK_REDO) or "none"))
    say("  'no IK goal' in the Phase 3 test: " + "; ".join(f"{s} {m} {int(Z.ik.sum())}/{len(Z)}" for s, d in A.items() for m, Z in d.items()))
    return L


# ---------------------------------------------------------------- Phase 3, exploratory (not preregistered)
def phase3_explore(src, par, gr):
    """Two exploratory analyses of the Phase 3 test runs, not preregistered (asked for after the Phase 3 report, 2026-12-12):
    1. first-attempt success given the measured error at the trigger, frozen model C; 2. the estimate at the start of the
    blind phase per method, accelerating balls, to see why VMC-like triggers with a smaller error than V1."""
    A = p3_runs(src, par, gr["IMM"])
    L = [head("Exploratory (not preregistered), Phase 3, 1: first attempt given the measured error at the trigger (conditional)")]
    say = L.append
    say(f"  Frozen model C (p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, delta_perp {par['delta_perp']:.3f} mm), delta 10 mm, on each "
        "method's triggered test runs (all motions).")
    say("  Constant guess: the method's own observed first-attempt rate in that set. Brier difference: model C minus the constant guess,")
    say("  95% CI from RM.case_boot (2000, seed 0). In sample: the paper baseline and V1 runs equal rule.csv's 'baseline IMM' and 'V1 IMM'")
    say("  runs (185 of 185 each), which are in model C's fit data. Fresh baseline and V1: the runs of test 2 above, split by method.")
    br = lambda Y: np.mean((Y.p - Y.ok1) ** 2) - np.mean((Y.ok1.mean() - Y.ok1) ** 2)
    for s in ("paper", "fresh"):
        for m in ("VMC-like", "V1", "baseline"):
            T = A[s][m][A[s][m].t].copy()
            T["e"] = 1e3 * T.e_trig
            T["p"] = RM.p_success(T.e, 10.0, par, "C")
            b = RM.case_boot(T[["case", "p", "ok1"]], br)
            say(f"  {s}, {m} ({'in sample' if s == 'paper' and m != 'VMC-like' else 'out of sample'}): {len(T)} triggered runs, {T.case.nunique()} "
                f"cases; Brier model C {np.mean((T.p - T.ok1) ** 2):.4f} vs constant guess {np.mean((T.ok1.mean() - T.ok1) ** 2):.4f}: difference "
                f"{br(T):+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")
            L += calib_lines(T, 10.0, {"C": par})

    L.append(head("Exploratory (not preregistered), Phase 3, 2: the estimate at the start of the blind phase, accelerating balls"))
    say("  Triggered runs of the accelerating groups (paper_numbers.groups, per run). e_p0, e_v0: position and velocity error of the")
    say("  estimate at the start of the blind phase; e_trig - e_p0: the change of the error norm during it. Per method: median over the")
    say("  runs, 95% CI from RM.case_boot (2000, seed 0). Paired: per case, the median over its runs per method, then the median over")
    say("  the cases of VMC-like - V1, 95% CI from 20,000 bootstrap draws of the cases (seed 0). TCP speed and ball distance at the start")
    say("  of the blind phase are not logged in vmc.csv, final.csv or fresh.csv, so they are not reported (they would need new runs).")
    cols = {"e_p0 [mm]": lambda Y: 1e3 * Y.e_p0, "e_v0 [mm/s]": lambda Y: 1e3 * Y.e_v0, "blind time [s]": lambda Y: Y.blind,
            "e_trig [mm]": lambda Y: 1e3 * Y.e_trig, "e_trig - e_p0 [mm]": lambda Y: 1e3 * (Y.e_trig - Y.e_p0)}
    for s in ("paper", "fresh"):
        Y = {m: A[s][m][A[s][m].t & A[s][m].g.isin(P3_GROUPS["accelerating, pooled"])] for m in ("VMC-like", "V1", "baseline")}
        say(f"  {s}, accelerating, triggered runs (cases): " + ", ".join(f"{m} {len(Z)} ({Z.case.nunique()})" for m, Z in Y.items()))
        say(f"    {'median [95% CI]':20s}" + "".join(f"{m:>24s}" for m in Y) + f"{'VMC-like - V1, paired':>34s}")
        for name, f in cols.items():
            cell = []
            for Z in Y.values():
                v = pd.DataFrame({"case": Z.case, "v": f(Z)})
                b = RM.case_boot(v, lambda W: W.v.median())
                cell.append(f"{v.v.median():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]")
            c = pd.concat({m: f(Y[m]).groupby(Y[m].case).median() for m in ("VMC-like", "V1")}, axis=1).dropna()
            d = (c["VMC-like"] - c["V1"]).values
            bd = np.median(d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))], axis=1)
            cell.append(f"{np.median(d):+.2f} [{np.percentile(bd, 2.5):+.2f}, {np.percentile(bd, 97.5):+.2f}], {len(d)} cases")
            say(f"    {name:20s}" + "".join(f"{x:>24s}" for x in cell[:3]) + f"{cell[3]:>34s}")
    return L


def addendum(src):
    """Added after the final check (2026-12-12): clean grasps of all three methods on the fresh set, as rates. Lines 1-896
    of paper_numbers.txt come before this section and are unchanged."""
    fresh, vmc = pd.read_csv(f"{src}/fresh/fresh.csv"), pd.read_csv(f"{src}/vmc/vmc.csv")
    L = [head("Addendum (final check, 2026-12-12): clean grasps on the fresh set, all runs (fresh/fresh.csv; VMC-like: vmc/vmc.csv)")]
    for m, g in (("baseline", fresh[fresh.method == "baseline"]), ("V1", fresh[fresh.method == "V1"]),
                 ("VMC-like", vmc[vmc.set == "fresh"])):
        L.append(f"  {m:26s} ok {counts(g)}   lifted {int(g.success.sum())}   {g.case.nunique()} cases x seeds "
                 f"{'-'.join(str(s) for s in sorted(g.seed.unique()))}")
    return L


# ---------------------------------------------------------------- values plotted in the paper figures (paper_figs.py)
FIG3_ARMS = (("baseline", "baseline"), ("V1", "V1"), ("VMC-like", None), ("ungated", "VMC-style"), ("never-blind", "never-blind"),
             ("oracle", "oracle"))


def fig3_rates(src):
    """Fig. 3: clean grasps per motion and arm, all runs, with the Wilson 95% CI: final.csv per method; VMC-like is the paper
    set of vmc.csv (rolling-friction and turntable cases only). {(motion, arm): (ok, runs, lo, hi)}."""
    final, vmc = pd.read_csv(f"{src}/final/final.csv"), pd.read_csv(f"{src}/vmc/vmc.csv")
    out = {}
    for name, pat in MOTIONS:
        for arm, m in FIG3_ARMS:
            X = vmc[vmc.set == "paper"] if m is None else final[final.method == m]
            g = X[X.case.str.match(pat)]
            if len(g):
                out[name, arm] = (int(g.ok.sum()), len(g)) + wilson(int(g.ok.sum()), len(g))
    return out


def fig4_bins(src):
    """Fig. 4, the runs of Fig. 2b above (rule.csv, 4 camera configurations, runs with a trigger): (a) per filter and
    blind-time bin of FIG2_BINS: runs, median blind time [s], quartiles of e_trig [mm]; (b) per error bin of E_BINS, both
    filters: runs, median e_trig [mm] (the x position) and first-attempt rate."""
    rule = pd.read_csv(f"{src}/rule/rule.csv")
    R = prep(rule[rule.config != "oracle"])
    a = {}
    for kf in ("CV", "IMM"):
        s = R[R.kf == kf].groupby(pd.cut(R[R.kf == kf].blind, FIG2_BINS), observed=True)
        q = s.e.quantile([.25, .5, .75]).unstack()
        a[kf] = pd.DataFrame({"n": s.size(), "t": s.blind.median(), "q25": q[0.25], "q50": q[0.5], "q75": q[0.75]})
    s = R.groupby(pd.cut(R.e, E_BINS), observed=True)
    return a, pd.DataFrame({"n": s.size(), "e": s.e.median(), "ok1": s.ok1.mean()})


def sweep_at_exp1(src):
    """Fig. 5a at delta 10 mm: the 80 mm sweep (sweep.csv) at the heights and seeds of Phase 2 Exp. 1 (delta_matched.csv),
    the design of each Exp. 1 opening."""
    DM, S = pd.read_csv(f"{src}/delta_matched/delta_matched.csv"), pd.read_csv(f"{src}/sweep/sweep.csv")
    return S[S.h.isin(DM.h.unique()) & S.seed.isin(DM.seed.unique())]


def vmc_effect_rows(A):
    """Fig. 7: VMC-like - baseline in clean grasps (ok, all runs) per EFFECT_GROUPS row, paper then fresh cases, as
    effect_rows for V1; A: p3_runs (the baseline runs of each set next to VMC-like)."""
    rows = []
    for s in ("paper", "fresh"):
        for name, grp, kind in EFFECT_GROUPS:
            X = {m: A[s][m][A[s][m].g.isin(grp)] for m in ("baseline", "VMC-like")}
            d = case_diff(pd.concat(X.values()), "method", "baseline", "VMC-like")
            if len(d):
                lo, hi = boot_ci(d)
                rows.append(dict(group=name, set=s, kind=kind, n=len(d), mean=d.mean(), lo=lo, hi=hi,
                                 ok={m: (int(x.ok.sum()), len(x)) for m, x in X.items()}))
    return rows


def figure_values(src, par, gr, gs):
    """Added 2026-12-16: the values plotted in figures/paper_fig3, 4, 5 and 7 that the sections above do not print, from the
    functions paper_figs.py plots them with. Lines 1-903 of paper_numbers.txt come before this section and are unchanged."""
    import vision as VI
    L = [head("Figure values (added 2026-12-16): plotted in figures/paper_fig1-8 (paper_figs.py) and not printed above")]
    say = L.append
    say(f"  Fig. 1 plots no result: one simulated run, rendered; overhead camera image {VI.W} x {VI.ROWS} px, vertical field of "
        f"view {VI.FOVY:g} deg (vision.py)")
    say("  Fig. 3: clean grasps per motion, all runs, with the 95% Wilson CI (final/final.csv per method; VMC-like: vmc/vmc.csv,")
    say("  paper set, which has only the rolling-friction and turntable cases)")
    R3 = fig3_rates(src)
    for name, _ in MOTIONS:
        for arm, _ in FIG3_ARMS:
            if (name, arm) in R3:
                k, n, lo, hi = R3[name, arm]
                say(f"    {name:17s} {arm:12s} {k:3d}/{n:3d}  {100 * k / n:5.1f}%  [{100 * lo:4.1f}, {100 * hi:5.1f}]")
            else:
                say(f"    {name:17s} {arm:12s} not run")
    A, B = fig4_bins(src)
    say("  Fig. 4a: estimate error at the trigger by blind-time bin (the runs of Fig. 2b above), per filter: runs, median blind time,")
    say("  e_trig quartiles (the band is 25-75%)")
    say("    filter  T_b bin      runs  median T_b [s]  e_trig 25% / median / 75% [mm]")
    for kf in ("CV", "IMM"):
        for i, r in A[kf].iterrows():
            say(f"    {kf:6s}  {f'{i.left:g}-{i.right:g} s':11s} {int(r.n):5d}  {r.t:14.2f}  {r.q25:9.1f} / {r.q50:5.1f} / {r.q75:5.1f}")
    say("  Fig. 4b: by error at the trigger, both filters: runs, median e_trig (the x position), first attempt (as Fig. 2b above)")
    say("    e_trig bin    runs  median e_trig [mm]  first attempt")
    for i, r in B.iterrows():
        say(f"    {f'{i.left:g}-{i.right:g} mm':12s} {int(r.n):5d}  {r.e:18.1f}  {r.ok1:13.2f}")
    S = sweep_at_exp1(src)
    say(f"  Fig. 5a, delta 10 mm: the 80 mm sweep (sweep/sweep.csv) at the heights and seeds of Exp. 1 (h "
        f"{', '.join(f'{h:g}' for h in sorted(S.h.unique()))} m; seeds {', '.join(str(s) for s in sorted(S.seed.unique()))}; "
        f"{S.case.nunique()} cases), part of model C's")
    say("  fit data; frozen rule's prediction as for Exp. 1 (sweep growth)")
    for kf in ("CV", "IMM"):
        X = S[S.kf == kf.lower()]
        T = runs(X, gs[kf], 10.0, par)
        T = T[T.t]
        e, lo, hi = rate(T)
        say(f"    {kf:3s}  first attempt (triggered) {e:.3f} [{lo:.3f}, {hi:.3f}] (width {hi - lo:.3f}), {len(T)} of {len(X)} runs "
            f"triggered; conditional prediction {T.p.mean():.3f}")
    say("  Fig. 7: VMC-like - baseline in clean grasps (ok, all runs): mean of the per-case differences [pts], 95% bootstrap CI over")
    say("  the cases (20,000 draws, seed 0), as the V1 rows of the two 7.6 sections; the Phase 3 test runs (paper: 37 cases x seeds")
    say("  3-7, fresh: 136 cases x seeds 3-4); VMC-like did not run on the paper constant- and varying-speed cases. Groups are per")
    say("  run: a paper rolling case's acceleration depends on the seed, so the 5 paper cases of 0 < a <= 0.025 are one seed each of")
    say("  5 rolling cases also counted in a > 0.025 (paper: 9 turntable + 23 rolling + 5 static = 37 cases)")
    say("    set    group                               mean   95% CI            cases  ok VMC-like  ok baseline")
    for r in vmc_effect_rows(p3_runs(src, par, gr["IMM"])):
        (kv, nv), (kb, nb) = r["ok"]["VMC-like"], r["ok"]["baseline"]
        say(f"    {r['set']:6s} {r['group']:33s} {100 * r['mean']:+6.1f}  [{100 * r['lo']:+6.1f}, {100 * r['hi']:+6.1f}] {r['n']:5d}  "
            f"{kv:4d}/{nv:<4d}     {kb:4d}/{nb:<4d}")
    return L


# ---------------------------------------------------------------- Phase 4 (results/PREREGISTRATION_phase4.md)
P4_GROUPS = {"accelerating, pooled": ("rolling", "turntable"), "constant speed": ("constant",), "static": ("static",),
             "varying speed": ("varying",), "turntable": ("turntable",), "rolling, a > 0.0247": ("rolling",),
             "rolling low": ("rolling low",), "all": ("static", "varying", "constant", "turntable", "rolling", "rolling low")}
P4_METHODS = ("baseline", "V1", "VMC-like", "never-blind", "oracle")


def p4_runs(src, par, g):
    """The runs of every method on the final set (74 cases x seeds 3-7) and the fresh set (136 cases x seeds 3-4), with the
    columns of runs() (growth g, delta 10 mm) and the group g of each run (groups(), per run):
      final: baseline, V1, never-blind and oracle of final.csv, where the 166 never-blind rows from before the blind-time fix
             take blind, e_p0 and e_v0 from neverblind_rerun.csv (Phase 2 Exp. 6); VMC-like: the paper cases of vmc.csv and
             the kinematic cases of phase4.csv (set final-line);
      fresh: baseline and V1 of fresh.csv, VMC-like of vmc.csv, never-blind and oracle of phase4.csv.
    Also returns the number of never-blind rows that took the rerun's blind times."""
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    final, fresh, V, N = rd("final/final.csv"), rd("fresh/fresh.csv"), rd("vmc/vmc.csv"), rd("phase4/phase4.csv")
    nb = rd("neverblind_rerun/neverblind_rerun.csv").set_index(["case", "seed"])
    old = (final.method == "never-blind") & (final.blind < 0.04)
    for c in ("blind", "e_p0", "e_v0"):
        final.loc[old, c] = nb.loc[pd.MultiIndex.from_frame(final.loc[old, ["case", "seed"]]), c].values
    A = {"final": {m: final[final.method == m] for m in ("baseline", "V1", "never-blind", "oracle")},
         "fresh": {m: fresh[fresh.method == m] for m in ("baseline", "V1")}}
    A["final"]["VMC-like"] = pd.concat([V[V.set == "paper"], N[N.set == "final-line"]])
    A["fresh"]["VMC-like"] = V[V.set == "fresh"]
    for m in ("never-blind", "oracle"):
        A["fresh"][m] = N[(N.set == "fresh") & (N.method == m)]
    out = {s: {} for s in A}
    for s, d in A.items():
        for m in P4_METHODS:
            X = d[m].copy()
            X["a"] = ([paper_accel(c, sd) for c, sd in zip(X.case, X.seed)] if s == "final"
                      else X.a.where(~X.case.str.contains(r"_s0\.0_"), 0.0))      # fresh.csv's column a predates the static fix
            out[s][m] = runs(X.assign(g=groups(X)), g, 10.0, par)
    return out, int(old.sum())


def p4_value(L, name, arms, w, cid, pred, what):
    """A Phase 4 B check: clean grasps (ok, all runs), the per-case contrast w of the arms; met if the preregistered value
    pred lies inside the 95% CI (boot_ci). Then the 'no IK goal' rule of compare()."""
    def est(drop=()):
        d, nd = contrast(arms, w, "ok", False, drop)
        b = boot_draws(d.values)
        return (d, nd, *np.percentile(b, [2.5, 97.5]), b)
    d, nd, lo, hi, b = est()
    p = wilcoxon(d.values)
    v = record(cid, what, "value", pred, None, d.mean(), lo, hi, boot=b)
    L.append(f"  {name}: {PTS(d.mean())} pts [{PTS(lo)}, {PTS(hi)}] (width {100 * (hi - lo):.1f}), {len(d)} cases"
             + (f" ({nd} left out: no run in every arm)" if nd else "")
             + f"; Wilcoxon p zsplit {p['zsplit']:.2g}, pratt {p['pratt']:.2g}, wilcox {p['wilcox']:.2g}; predicted {PTS(pred)}: {v}")
    k = {a: int(X.ik.sum()) for a, X in arms.items()}
    s = "      no IK goal per arm: " + ", ".join(f"{a} {n}" for a, n in k.items())
    if max(k.values()) - min(k.values()) > 2:
        drop = pd.concat([unit(X[X.ik]) for X in arms.values()]).unique()
        d2, _, lo2, hi2, _ = est(drop)
        v2 = "met" if lo2 <= pred <= hi2 else "not met"
        s += (f"; they differ by more than 2, so again without the {len(drop)} units with one: {PTS(d2.mean())} [{PTS(lo2)}, "
              f"{PTS(hi2)}], {len(d2)} cases: {v2}")
        IK_REDO.append(f"{cid} {what}: {v.split(';')[0].split('] ')[-1]} -> without them {v2}")
    L.append(s)


def p4_equiv(X, b, a, drop=()):
    """b - a in clean grasps per case; 90% CI (percentiles 5 and 95 of the boot_ci draws), 95% CI and the TOST label of
    Phase 3 C (margin +-10 pts)."""
    d = contrast(X, {b: 1, a: -1}, "ok", False, drop)[0]
    l90, h90, l95, h95 = np.percentile(boot_draws(d.values), [5, 95, 2.5, 97.5])
    lab = "equivalent" if -0.10 < l90 and h90 < 0.10 else "different" if l95 > 0 or h95 < 0 else "inconclusive"
    return d, l90, h90, l95, h95, lab


def phase4(src, par, gr):
    """The Phase 4 checks (results/PREREGISTRATION_phase4.md): VMC-like on the kinematic cases of the final set and the
    never-blind camera and the oracle on the fresh set (phase4/phase4.csv), against the existing runs (p4_runs)."""
    from statsmodels.stats.multitest import multipletests
    CHECKS.clear()
    IK_REDO.clear()
    g = gr["IMM"]
    A, n_old = p4_runs(src, par, g)
    sub = lambda s, grp, ms, f=lambda Z: Z: {m: f(A[s][m][A[s][m].g.isin(P4_GROUPS[grp])]) for m in ms}
    short = lambda grp: P3_SHORT.get(grp, grp)
    per_arm = lambda Y: "per arm: triggered / runs, median blind [s], median e_trig [mm]: " + "; ".join(
        f"{m} {int(Z.t.sum())}/{len(Z)}, {Z[Z.t].blind.median():.2f}, {1e3 * Z[Z.t].e_trig.median():.1f}" for m, Z in Y.items())
    oks = lambda Y: ", ".join(f"{m} {counts(Z)}" for m, Z in Y.items())
    ncases = lambda X, w, col, trig: len(contrast(X, w, col, trig)[0])
    prereg = open(f"{src}/PREREGISTRATION_phase4.md").read().replace("−", "-")
    table = lambda k: {c: float(v) / 100 for c, v in re.findall(rf"^\| ({k}\d) \|[^|]*\|[^|]*\| ([+-]\d+\.\d) \|", prereg, re.M)}
    pre, pred = table("A"), table("B")
    assert len(pre) == 4 and len(pred) == 8, "PREREGISTRATION_phase4.md: the tables of A and B were not read"

    L = [head("Phase 4: the runs that complete the design (phase4/phase4.csv), checked against results/PREREGISTRATION_phase4.md "
              "(log: results/PHASE4_LOG.md)")]
    say = L.append
    say(f"  frozen rule as in Phases 2 and 3: model C p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, delta_perp {par['delta_perp']:.3f} mm; "
        f"IMM natural-occlusion growth (e0 mm, v mm/s, a mm/s^2, s) {g['e0']:.2f}, {g['v']:.2f}, {g['a']:.2f}, {g['s']:.2f}; delta 10 mm")
    say("  A met: the conditional prediction (the frozen rule on the runs' blind times, paired per case) lies inside the 95% CI; pre-run")
    say("  numbers (PREREGISTRATION_phase4.md section 3 A) reported, not judged. B met: the preregistered value (section 3 B, the same")
    say("  contrast on the other case set) lies inside the 95% CI. C1 met: the 90% CI (percentiles 5 and 95 of the same 20,000 draws) lies")
    say("  inside (-10, +10) pts (TOST); label as in Phase 3 C. A comparison that keeps fewer than 10 cases is descriptive, not judged.")
    say("  Paired per case, boot_ci (20,000, seed 0), Wilcoxon zsplit / pratt / wilcox; groups: paper_numbers.groups, per run.")
    say(f"  final set, 74 cases x seeds 3-7: final.csv (baseline, V1, never-blind, oracle; the {n_old} never-blind rows from before the blind-time")
    say("  fix take blind, e_p0 and e_v0 from neverblind_rerun.csv); VMC-like: vmc.csv (37 paper cases) + phase4.csv (37 kinematic cases).")
    say("  fresh set, 136 cases x seeds 3-4: fresh.csv (baseline, V1), vmc.csv (VMC-like), phase4.csv (never-blind, oracle).")

    # ------------------------------------------------------------ the runs
    say(head("Phase 4: the runs (phase4/phase4.csv) and the identity check (identity_check_phase4/)"))
    N = pd.read_csv(f"{src}/phase4/phase4.csv")
    for (s, m), X in N.groupby(["set", "method"], sort=False):
        say(f"  {s:10s} {m:12s} {X.case.nunique()} cases x seeds {sorted(int(v) for v in X.seed.unique())}: ok {counts(X)}, lifted "
            f"{int(X.success.sum())}, no IK goal {int(X.error.fillna('').str.contains('no IK goal').sum())}")
    for f in ("comparison.txt", "phase4_rows.txt"):
        say(f"  identity check, identity_check_phase4/{f}: " + open(f"{src}/identity_check_phase4/{f}").read().strip().splitlines()[-1])

    # ------------------------------------------------------------ A
    say(head("Phase 4, A: first attempt (ok1 of triggered runs), the frozen probabilistic rule (A1-A4)"))
    for cid, s, grp, b, a in (("A1", "final", "constant speed", "VMC-like", "baseline"), ("A2", "final", "constant speed", "VMC-like", "V1"),
                              ("A3", "fresh", "accelerating, pooled", "never-blind", "baseline"),
                              ("A4", "fresh", "constant speed", "never-blind", "baseline")):
        X = sub(s, grp, (b, a))
        say(f"  {cid} {s}, {grp}: {X[b].case.nunique()} cases; " + per_arm(X))
        judged = ncases(X, {b: 1, a: -1}, "ok1", True) >= 10
        compare(L, f"    {cid} {b} - {a}", X, {b: 1, a: -1}, cid=cid if judged else None, kind="value" if judged else None, pre=pre[cid],
                what=f"{s}, {short(grp)}: {b} - {a}, ok1")
        if not judged:
            say("      fewer than 10 cases: descriptive, not judged")

    # ------------------------------------------------------------ B
    say(head("Phase 4, B: clean grasps (ok, all runs); predicted: the same contrast on the other case set (B1-B8)"))
    arms_b = {}
    for cid, s, grp, b, a, o in (("B1", "final", "constant speed", "VMC-like", "baseline", "fresh"),
                                 ("B2", "final", "constant speed", "VMC-like", "V1", "fresh"),
                                 ("B3", "fresh", "accelerating, pooled", "never-blind", "baseline", "final"),
                                 ("B4", "fresh", "constant speed", "never-blind", "baseline", "final"),
                                 ("B5", "fresh", "static", "never-blind", "baseline", "final"),
                                 ("B6", "fresh", "accelerating, pooled", "oracle", "never-blind", "final"),
                                 ("B7", "fresh", "constant speed", "oracle", "never-blind", "final"),
                                 ("B8", "fresh", "accelerating, pooled", "never-blind", "VMC-like", "final")):
        X = sub(s, grp, (b, a))
        what = f"{s}, {short(grp)}: {b} - {a}, ok"
        arms_b[cid] = (what, X, b, a)
        ds = contrast(sub(o, grp, (b, a)), {b: 1, a: -1}, "ok", False)[0]
        los, his = boot_ci(ds.values)
        say(f"  {cid} {s}, {grp}: ok {oks(X)}; predicted {PTS(pred[cid])} (preregistered; recomputed now from the {o} set: "
            f"{PTS(ds.mean())} [{PTS(los)}, {PTS(his)}], {len(ds)} cases)")
        if ncases(X, {b: 1, a: -1}, "ok", False) >= 10:
            p4_value(L, f"    {cid} {b} - {a}", X, {b: 1, a: -1}, cid, pred[cid], what)
        else:
            compare(L, f"    {cid} {b} - {a}", X, {b: 1, a: -1}, kind=None, col="ok", trig=False)
            say("      fewer than 10 cases: descriptive, not judged")

    # ------------------------------------------------------------ C
    say(head("Phase 4, C1: oracle - never-blind in clean grasps (ok, all runs), fresh set, all cases: equivalence (TOST, margin +-10 pts)"))
    EQ = []
    X = sub("fresh", "all", ("oracle", "never-blind"))
    d, l90, h90, l95, h95, lab = p4_equiv(X, "oracle", "never-blind")
    say(f"  C1 fresh, all: {PTS(d.mean())} pts; 90% CI [{PTS(l90)}, {PTS(h90)}], 95% CI [{PTS(l95)}, {PTS(h95)}] (width {100 * (h95 - l95):.1f}), "
        f"{len(d)} cases; ok {oks(X)}; predicted: equivalent (final set +3.0 [-1.4, +7.6], 74 cases): {lab}, "
        + ("met" if lab == "equivalent" else "NOT MET"))
    k = {m: int(Z.ik.sum()) for m, Z in X.items()}
    line = "      no IK goal per arm: " + ", ".join(f"{m} {n}" for m, n in k.items())
    if max(k.values()) - min(k.values()) > 2:
        drop = pd.concat([unit(Z[Z.ik]) for Z in X.values()]).unique()
        lab2 = p4_equiv(X, "oracle", "never-blind", drop)[-1]
        line += f"; they differ by more than 2, so again without the {len(drop)} units with one: {lab2}"
        IK_REDO.append(f"C1: {lab} -> without them {lab2}")
    say(line)
    EQ.append(dict(id="C1", what="fresh, all: oracle - never-blind, ok", est=d.mean(), l90=l90, h90=h90, l95=l95, h95=h95, label=lab,
                   met=lab == "equivalent"))

    # ------------------------------------------------------------ D, final set
    say(head("Phase 4, reported (not judged), final set: VMC-like on the kinematic cases, all 74 cases, static balls"))
    line_only = lambda Z: Z[Z.case.str.startswith("line")]
    for grp, f, note in (("varying speed", lambda Z: Z, "9 cases: descriptive"), ("static", line_only, "the 5 kinematic static cases: descriptive")):
        Y = sub("final", grp, ("VMC-like", "baseline", "V1"), f)
        say(f"  final, {grp} ({note}): ok {oks(Y)}; " + per_arm(Y))
        for other in ("baseline", "V1"):
            X = {m: Y[m] for m in ("VMC-like", other)}
            compare(L, f"    VMC-like - {other}, first attempt (triggered)", X, {"VMC-like": 1, other: -1}, kind=None)
            compare(L, f"    VMC-like - {other}, ok (all runs)", X, {"VMC-like": 1, other: -1}, kind=None, col="ok", trig=False)
    for grp in ("all", "static"):
        Y = sub("final", grp, P4_METHODS)
        say(f"  final, {grp} ({Y['VMC-like'].case.nunique()} cases; half of VMC-like's runs from Phase 3): ok {oks(Y)}")
        for b, a in (("VMC-like", "baseline"), ("VMC-like", "V1"), ("never-blind", "VMC-like")):
            compare(L, f"    {b} - {a}, ok (all runs)", {m: Y[m] for m in (b, a)}, {b: 1, a: -1}, kind=None, col="ok", trig=False)
    say("  TOST labels (margin +-10 pts), VMC-like - V1, ok, as Phase 3 C:")
    for grp in ("constant speed", "all"):
        d, l90, h90, l95, h95, lab = p4_equiv(sub("final", grp, ("VMC-like", "V1")), "VMC-like", "V1")
        say(f"    final, {grp}: {PTS(d.mean())} pts; 90% CI [{PTS(l90)}, {PTS(h90)}], 95% CI [{PTS(l95)}, {PTS(h95)}], {len(d)} cases: {lab}")
    say("  clean grasps per method and motion (Fig. 3, Table 1 grouping: final.py motions; constant speed and rolling friction each")
    say("  include 5 static balls), Wilson 95% CI; the ungated cost is unchanged (final.csv, 0 of 370):")
    for m in P4_METHODS:
        Z = A["final"][m]
        say(f"    {m:12s} all {counts(Z)};  " + ";  ".join(f"{name} {int(Z[Z.case.str.match(p)].ok.sum())}/{int(Z.case.str.match(p).sum())}"
                                                       for name, p in MOTIONS))
    cls = ["ok", "bump", "other contact", "timeout", "miss", "no IK goal"]

    def classes(s, grp, f=lambda Z: Z):
        Y = sub(s, grp, P4_METHODS, f)
        say(f"  {s}, {grp}, {Y['baseline'].case.nunique()} cases, runs per method {len(Y['baseline'])}: outcome classes as in Phase 2 Exp. 3")
        for m, Z in Y.items():
            B = Z[outcome(Z) == "bump"]
            first = (", ".join(f"{st} / {bd} {n}" for (st, bd), n in B.groupby(["touch_state", "touch_body"]).size().items())
                     if "touch_state" in B and B.touch_state.notna().any() else "not logged" if "touch_state" not in B else "none")
            say(f"    {m:12s} " + ", ".join(f"{c} {int((outcome(Z) == c).sum())}" for c in cls) + f"; first contact of the bumps: {first}")
    classes("final", "constant speed")
    classes("final", "static")

    # ------------------------------------------------------------ D, fresh set
    say(head("Phase 4, reported (not judged), fresh set: the never-blind camera and the oracle"))
    Y = sub("fresh", "all", P4_METHODS)
    say(f"  fresh, all {Y['baseline'].case.nunique()} cases: ok {oks(Y)}")
    gap = {}
    for b, a in (("never-blind", "baseline"), ("oracle", "baseline")):
        X = {m: Y[m] for m in (b, a)}
        gap[b] = contrast(X, {b: 1, a: -1}, "ok", False)[0].mean()
        compare(L, f"    {b} - {a}, ok (all runs)", X, {b: 1, a: -1}, kind=None, col="ok", trig=False)
    fin = {b: contrast(sub("final", "all", (b, "baseline")), {b: 1, "baseline": -1}, "ok", False)[0].mean() for b in ("never-blind", "oracle")}
    say(f"  share of the baseline-oracle gap the never-blind camera recovers: fresh {PTS(gap['never-blind'])} of {PTS(gap['oracle'])} pts "
        f"({gap['never-blind'] / gap['oracle']:.2f}); final {PTS(fin['never-blind'])} of {PTS(fin['oracle'])} pts ({fin['never-blind'] / fin['oracle']:.2f})")
    for grp in ("all", "accelerating, pooled"):
        for other in ("V1", "VMC-like"):
            X = sub("fresh", grp, ("never-blind", other))
            compare(L, f"    {grp}: never-blind - {other}, first attempt (triggered)", X, {"never-blind": 1, other: -1}, kind=None)
            compare(L, f"    {grp}: never-blind - {other}, ok (all runs)", X, {"never-blind": 1, other: -1}, kind=None, col="ok", trig=False)
    compare(L, "    static: oracle - never-blind, ok (all runs)", sub("fresh", "static", ("oracle", "never-blind")),
            {"oracle": 1, "never-blind": -1}, kind=None, col="ok", trig=False)
    for grp in ("turntable", "rolling, a > 0.0247", "rolling low"):
        Y = sub("fresh", grp, P4_METHODS)
        n = Y["baseline"].case.nunique()
        say(f"  fresh, {grp}: {n} cases" + (" (descriptive)" if n < 10 else "") + f"; ok {oks(Y)}")
        for b, a in (("never-blind", "baseline"), ("oracle", "never-blind"), ("never-blind", "VMC-like")):
            compare(L, f"    {b} - {a}, ok (all runs)", {m: Y[m] for m in (b, a)}, {b: 1, a: -1}, kind=None, col="ok", trig=False)
    say("  clean grasps per method and group, Wilson 95% CI:")
    for m in P4_METHODS:
        say(f"    {m:12s} " + ";  ".join(f"{grp} {counts(sub('fresh', grp, (m,))[m])}"
                                       for grp in ("accelerating, pooled", "constant speed", "static", "rolling low")))
    classes("fresh", "static")

    # ------------------------------------------------------------ D, both sets
    say(head("Phase 4, reported: median blind time and e_trig per arm and group; 'no IK goal' runs per arm"))
    for s, grps in (("final", ("accelerating, pooled", "constant speed", "varying speed", "static", "all")),
                    ("fresh", ("accelerating, pooled", "constant speed", "static", "all"))):
        for grp in grps:
            say(f"  {s}, {grp}: " + per_arm(sub(s, grp, P4_METHODS)) + " (the oracle records no blind time)")
        say(f"  {s}, no IK goal per arm: " + ", ".join(f"{m} {int(Z.ik.sum())}/{len(Z)}" for m, Z in A[s].items()))

    say(head("Phase 4, reported: logistic GEE odds ratios (clusters = case) for B and C1, next to the case bootstrap"))
    say("  GEE as in the robustness section (logit, clusters = case, exchangeable, robust covariance, Wald 95% CI), on the runs of the")
    say("  bootstrap comparison; conclusion: the CI lies above 0 (odds ratio: 1), below it, or contains it (none).")
    say(f"  {'id':4s} {'comparison':46s} {'bootstrap, pts [95% CI]':>23s} {'cases':>5s}  {'odds ratio [95% CI]':>19s} {'p':>7s}  conclusion")
    for cid, (what, X, b, a) in {**arms_b, "C1": ("fresh, all: oracle - never-blind, ok", sub("fresh", "all", ("oracle", "never-blind")),
                                                  "oracle", "never-blind")}.items():
        d = contrast(X, {b: 1, a: -1}, "ok", False)[0]
        lo, hi = boot_ci(d.values)
        sep, r = gee(X, {b: {"arm": 1}, a: {"arm": 0}}, "ok", False)
        line = f"  {cid:4s} {what:46s} {PTS(d.mean()):>6s} [{PTS(lo)}, {PTS(hi)}] {len(d):5d}  "
        if sep:
            say(line + f"not estimable: separation ({', '.join(sep)} ok)")
            continue
        o, olo, ohi, pv = r["arm"]
        cb, cg = ("+" if lo_ > c else "-" if hi_ < c else "none" for lo_, hi_, c in ((lo, hi, 0), (olo, ohi, 1)))
        say(line + f"{o:6.2f} [{olo:.2f}, {ohi:.2f}] {pv:7.2g}  " + (f"same ({cb})" if cb == cg else f"DIFFERS: bootstrap {cb}, odds ratio {cg}"))

    say(head("Phase 4, reported: Holm-adjusted p over the 12 checks of A and B"))
    for c in CHECKS:
        c["p"] = boot_p(c["boot"], c["pred"])
    q = multipletests([c["p"] for c in CHECKS], method="holm")[1]
    say("  p: two-sided bootstrap p from the draws of the check's CI, for its predicted value (A: the conditional prediction; B: the")
    say("  preregistered value). At family-wise 5% a check is not met if its Holm p < 0.05.")
    say(f"  {'id':4s} {'check':52s} {'null':>7s} {'p':>8s} {'Holm p':>8s}  verdict -> at family-wise 5%")
    fw = {}
    for c, h in zip(CHECKS, q):
        fw[c["id"]] = h >= 0.05
        say(f"  {c['id']:4s} {c['what']:52s} {PTS(c['pred']):>7s} {c['p']:8.3g} {h:8.3g}  {'met' if c['met'] else 'NOT MET'} -> "
            f"{'met' if fw[c['id']] else 'NOT MET'}")
    say(f"  verdicts that change at family-wise 5%: {', '.join(c['id'] for c in CHECKS if c['met'] != fw[c['id']]) or 'none'}")

    # ------------------------------------------------------------ every check
    say(head("Phase 4: every check (A: conditional prediction, pre-run reported; B: preregistered value; C1: equivalence)"))
    say(f"  {'id':4s} {'check':52s} {'predicted':>9s} {'pre-run':>8s} {'observed':>9s} {'95% CI':>17s} {'width':>6s}  verdict")
    for c in CHECKS:
        pr = "-" if c["pre"] is None else PTS(c["pre"])
        ci, wd = f"[{PTS(c['lo'])}, {PTS(c['hi'])}]", PTS(c["hi"] - c["lo"]).lstrip("+")
        say(f"  {c['id']:4s} {c['what']:52s} {PTS(c['pred']):>9s} {pr:>8s} {PTS(c['est']):>9s} {ci:>17s} {wd:>6s}  " + ("met" if c["met"] else "NOT MET")
            + ("" if c["pre_in"] is None else f", pre-run {'inside' if c['pre_in'] else 'outside'}"))
    say(f"  {'id':4s} {'check':52s} {'observed':>9s} {'90% CI':>17s} {'95% CI':>17s}  label (margin +-10 pts)")
    for e in EQ:
        c90, c95 = (f"[{PTS(e['l' + k])}, {PTS(e['h' + k])}]" for k in ("90", "95"))
        say(f"  {e['id']:4s} {e['what']:52s} {PTS(e['est']):>9s} {c90:>17s} {c95:>17s}  {e['label']}: " + ("met" if e["met"] else "NOT MET"))
    n_pre = [c["pre_in"] for c in CHECKS if c["pre_in"] is not None]
    say(f"  A: {sum(c['met'] for c in CHECKS if c['id'][0] == 'A')} of {sum(c['id'][0] == 'A' for c in CHECKS)} met; "
        f"B: {sum(c['met'] for c in CHECKS if c['id'][0] == 'B')} of {sum(c['id'][0] == 'B' for c in CHECKS)} met; pre-run number inside the CI "
        f"in {sum(n_pre)} of {len(n_pre)}; C1: {EQ[0]['label']}, " + ("met" if EQ[0]["met"] else "not met"))
    say("  'no IK goal': comparisons with two arms more than 2 apart, redone without those units: " + ("; ".join(IK_REDO) or "none"))
    return L


def phase4_explore(src, par, gr):
    """Exploratory, not preregistered (asked for after the Phase 4 runs, 2026-12-18): oracle - VMC-like on the fresh set,
    clean grasps, paired per case as the B checks."""
    A, _ = p4_runs(src, par, gr["IMM"])
    L = [head("Exploratory (not preregistered; asked for after the Phase 4 runs, 2026-12-18): oracle - VMC-like, fresh set, clean grasps")]
    L.append("  ok, all runs, paired per case (boot_ci 20,000, seed 0; Wilcoxon), as the B checks of Phase 4; no prediction and no verdict.")
    for grp in ("all", "accelerating, pooled", "constant speed", "static"):
        X = {m: A["fresh"][m][A["fresh"][m].g.isin(P4_GROUPS[grp])] for m in ("oracle", "VMC-like")}
        L.append(f"  fresh, {grp}: ok " + ", ".join(f"{m} {counts(Z)}" for m, Z in X.items()))
        compare(L, f"    oracle - VMC-like, ok (all runs)", X, {"oracle": 1, "VMC-like": -1}, kind=None, col="ok", trig=False)
    return L


P4_FIG3_GROUPS = ("accelerating, pooled", "constant speed", "static", "rolling low")


def fig3_p4_rates(src):
    """Fig. 3 as redrawn after Phase 4 (2026-12-18): clean grasps (ok, all runs) with the Wilson 95% CI.
      (a) final set, per motion (MOTIONS) and arm (FIG3_ARMS), as fig3_rates, except that VMC-like is the paper cases of
          vmc.csv (Phase 3) and the kinematic cases of phase4.csv (set final-line), so that it has all four motions;
      (b) fresh set, per Phase 4 group (P4_GROUPS, per run, as phase4()) and arm (P4_METHODS): fresh.csv (baseline, V1),
          vmc.csv (VMC-like), phase4.csv (never-blind, oracle).
    Returns {(set, group, arm): (ok, runs, lo, hi)} and {(set, group): cases}."""
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    final, fresh, V, N = rd("final/final.csv"), rd("fresh/fresh.csv"), rd("vmc/vmc.csv"), rd("phase4/phase4.csv")
    rate = lambda g: (int(g.ok.sum()), len(g)) + wilson(int(g.ok.sum()), len(g))
    R, NC = {}, {}
    vmc_final = pd.concat([V[V.set == "paper"], N[N.set == "final-line"]])
    for name, pat in MOTIONS:
        for arm, m in FIG3_ARMS:
            X = vmc_final if m is None else final[final.method == m]
            R["final", name, arm] = rate(X[X.case.str.match(pat)])
        NC["final", name] = final[(final.method == "baseline") & final.case.str.match(pat)].case.nunique()
    F = {"baseline": fresh[fresh.method == "baseline"], "V1": fresh[fresh.method == "V1"], "VMC-like": V[V.set == "fresh"],
         "never-blind": N[(N.set == "fresh") & (N.method == "never-blind")], "oracle": N[(N.set == "fresh") & (N.method == "oracle")]}
    for arm in P4_METHODS:
        X = F[arm].assign(a=F[arm].a.where(~F[arm].case.str.contains(r"_s0\.0_"), 0.0))   # as p4_runs: column a predates the static fix
        X = X.assign(g=groups(X))
        for grp in P4_FIG3_GROUPS:
            Z = X[X.g.isin(P4_GROUPS[grp])]
            R["fresh", grp, arm] = rate(Z)
            if arm == "baseline":
                NC["fresh", grp] = Z.case.nunique()
    return R, NC


def figure_values_p4(src):
    """Added 2026-12-18, after the Phase 4 analysis: the values of Fig. 3 as redrawn with the Phase 4 runs (fig3_p4_rates).
    They replace the Fig. 3 lines of figure_values(); the lines before this section are unchanged."""
    R, NC = fig3_p4_rates(src)
    L = [head("Figure values after Phase 4 (added 2026-12-18): Fig. 3 redrawn with the Phase 4 runs (paper_figs.py, fig3_p4_rates)")]
    say = L.append
    say("  These values replace the Fig. 3 lines of 'Figure values (added 2026-12-16)' above. Clean grasps (ok, all runs), Wilson 95% CI.")
    say("  (a) final set, 74 cases x seeds 3-7, per motion (final.py motions: constant speed and rolling friction each include 5 static")
    say("  balls): final.csv per method; VMC-like: vmc.csv (rolling-friction and turntable cases, Phase 3) + phase4.csv (constant- and")
    say("  varying-speed cases, Phase 4)")
    row = lambda s, grp, arm: (lambda k, n, lo, hi: f"    {grp:20s} {arm:12s} {k:3d}/{n:3d}  {100 * k / n:5.1f}%  "
                                                     f"[{100 * lo:4.1f}, {100 * hi:5.1f}]")(*R[s, grp, arm])
    for name, _ in MOTIONS:
        say(f"    {name}: {NC['final', name]} cases, {R['final', name, 'baseline'][1]} runs")
        for arm, _ in FIG3_ARMS:
            say(row("final", name, arm))
    say("  (b) fresh set, 136 cases x seeds 3-4, per Phase 4 group (per run, as the Phase 4 checks): fresh.csv (baseline, V1), vmc.csv")
    say("  (VMC-like), phase4.csv (never-blind, oracle); the ungated cost did not run on the fresh set")
    for grp in P4_FIG3_GROUPS:
        say(f"    {grp}: {NC['fresh', grp]} cases, {R['fresh', grp, 'baseline'][1]} runs")
        for arm in P4_METHODS:
            say(row("fresh", grp, arm))
    return L


def main(src):
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    final, abl, fresh, rule, sweep, delta, test = (rd(f) for f in (
        "final/final.csv", "ablation/ablation.csv", "fresh/fresh.csv", "rule/rule.csv", "sweep/sweep.csv", "delta/delta.csv",
        "tuning_test/test.csv"))
    L = setup()
    say = L.append
    import final as FN                         # printed method labels (final.csv keeps its method values)

    # ------------------------------------------------------------ 7.1
    say(head("7.1 Where the grasps are lost (final/final.csv): Fig. 1, Table 1, contribution 1, abstract"))
    for m in ("baseline", "V1", "VMC-style", "never-blind", "oracle"):
        g = final[final.method == m]
        say(f"  {FN.label(m):26s} ok {counts(g)}   lifted {int(g.success.sum())}   per motion ok / lifted: " +
            "   ".join(f"{name} {int(g[g.case.str.match(p)].ok.sum())}/{int(g[g.case.str.match(p)].success.sum())} of "
                       f"{int(g.case.str.match(p).sum())}" for name, p in MOTIONS))
    say("  (constant speed and rolling friction each include 5 static balls: 25 of their 140 runs)")
    for a, b in (("baseline", "V1"), ("V1", "never-blind"), ("never-blind", "oracle"), ("baseline", "oracle")):
        n01, n10, p = mcnemar(final, "method", a, b)
        say(f"  McNemar {b} vs {a}: fixed {n01}, broke {n10}, p = {p:.2g}")
    ok = final.groupby("method").ok.sum()
    say(f"  grasps the baseline loses against the oracle: {int(ok['oracle'] - ok['baseline'])} of 370")
    for a, b in (("never-blind", "oracle"), ("baseline", "oracle"), ("baseline", "never-blind")):
        say(f"  case level, {b} - {a}: {effect(final, 'method', a, b)}")
    nb = final[(final.method == "never-blind") & final.blind.notna()]
    pre = nb.blind < 0.04 - 1e-9
    say(f"  never-blind camera, blind time at the trigger: median {nb.blind.median():.3f} s as recorded over {len(nb)} runs; {int(pre.sum())} "
        f"values ({pre.mean():.0%}) are below the 40 ms latency, i.e. predate the blind-time fix (README), which can only raise them:")
    say(f"    the median blind time is at least {nb.blind.median():.2f} s; the {int((~pre).sum())} values >= 40 ms have a median of "
        f"{nb.blind[~pre].median():.3f} s")

    # ------------------------------------------------------------ 7.6 (paper part) and limitations
    say(head("7.6 Comparison over four ball motions (final/final.csv), limitations (outline:98-99)"))
    F, Fr = grouped(final, fresh)
    say(f"  all cases, V1 - baseline: {effect(F)}")
    for name, p in MOTIONS:
        say(f"  {name:16s} (final.py grouping): {effect(F[F.case.str.match(p)])}")
    say(f"  friction + turntable (static balls included, as in the outline): {effect(F[F.case.str.match('free|turn')])}")
    say("  regrouped by acceleration (static balls apart; rolling split at the rule threshold):")
    rows = effect_rows(src)
    for r in rows:
        if r["set"] == "paper":
            say(f"    {r['group']:34s} {100 * r['mean']:+5.1f} pts [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}], {r['n']} cases; "
                f"Wilcoxon p zsplit {r['p']['zsplit']:.2g}, pratt {r['p']['pratt']:.2g}, wilcox {r['p']['wilcox']:.2g}")
    for name, p in (("constant speed, moving", r"line_s(?!0\.0_)\d"), ("constant speed, static", r"line_s0\.0_")):
        g = final[final.case.str.match(p)]
        b = {m: int(((x.ball_before_trigger > 0) | (x.ball_other > 0)).sum()) for m, x in g.groupby("method")}
        say(f"  {name}: bumped (ball touched before the trigger or by the arm) baseline {b['baseline']}, V1 {b['V1']} of "
            f"{len(g) // 5} runs")
    say(f"  lifted: V1 {int(final[final.method == 'V1'].success.sum())} vs baseline {int(final[final.method == 'baseline'].success.sum())}"
        f" of 370 (ok: {int(ok['V1'])} vs {int(ok['baseline'])})")

    # ------------------------------------------------------------ 7.2 and 7.3
    R = prep(rule[rule.config != "oracle"])
    S, Dl, Fx = prep(sweep), prep(delta), prep(fresh)
    say(head("7.2-7.3 Error growth and blind-time limits (rule/rule.csv natural occlusion, sweep/sweep.csv controlled)"))
    say("  one estimator (rule_model.growth): e_trig log-normal around e_p0 + sigma_v T_b + 1/2 sigma_a T_b^2, e_p0 the measured median")
    say("  start error, sigma_v and sigma_a >= 0 fitted on log e; limit: the median reaches delta; 95% CI: bootstrap over the cases")
    L += limit_lines(R, "natural occlusion")
    L += limit_lines(S, "controlled sweep")
    L += limit_lines(Dl, "delta test (70 mm)")
    say("  earlier estimators, for reference (the outline's numbers):")
    for kf in ("CV", "IMM"):
        say(f"    {kf:3s}  natural occlusion, medians in the blind-time bins of Fig. 2a: T(10 mm) "
            f"{bin_crossing(R[R.kf == kf].blind, R[R.kf == kf].e, 10, FIG2_BINS):.2f} s;  sweep, medians per height h (sweep.py): "
            f"T(10 mm) {cell_crossing(S[S.kf == kf], 10):.2f} s;  delta test per h (delta.py, P3): T(5 mm) {cell_crossing(Dl[Dl.kf == kf], 5):.2f} s")
    say("    rule.py before this revision: non-negative least squares on 0.1 s bin medians, 0.17 s (CV) and 0.81 s (IMM): its CV intercept")
    say("    (8.2 mm) was four times the measured start error e_p0 (2.1 mm); the estimator above fixes the intercept at e_p0")
    say("  success by error at the trigger, natural occlusion, 4 camera configurations (Fig. 2b):")
    b = pd.cut(R.e, E_BINS)
    t = R.groupby(b, observed=True).agg(n=("ok", "size"), ok=("ok", "mean"), ok1=("ok1", "mean"))
    say("    " + "   ".join(f"{i.left:g}-{i.right:g} mm: ok {r.ok:.2f}, first attempt {r.ok1:.2f} (n {int(r.n)})" for i, r in t.iterrows()))
    big = R[R.e > 30]
    say(f"    e_trig > 30 mm: {int(big.ok.sum())} of {len(big)} runs clean, {int((big.ok.astype(bool) & (big.retries > 0)).sum())} of them after "
        f"a retry; e_trig <= 10 mm: first attempt {R[R.e <= 10].ok1.mean():.2f}, ok {R[R.e <= 10].ok.mean():.2f}")

    # ------------------------------------------------------------ probabilistic rule
    say(head("Probabilistic rule (rule_model.py): error growth x first-attempt success given the error at the trigger; "
             "headline test: success from the blind time alone (tests 3, 4)"))
    fit = pd.concat([R, S])
    say(f"  fitted on the paper cases at delta = 10 mm: rule.csv (4 camera configurations) + sweep.csv, {len(fit)} runs with a trigger")
    models = {f: RM.fit_success(fit.e, fit.ok1, 10.0, f) for f in ("C", "A", "B")}
    for f, m in models.items():
        par = ", ".join(f"{k} {m[k]:.3f}" for k in RM.FORMS[f])
        say(f"    form {f}: {par};  nll {m['nll']:.1f}, AIC {m['aic']:.1f}")
    say("    C: two tolerances (closing axis delta, finger width delta_perp) and execution error sigma; A: closing axis only;")
    say(f"    B: probit in the error norm. B fits as well as C (AIC of B minus C: {models['B']['aic'] - models['C']['aic']:+.1f}) but its "
        f"execution error is negative ({models['B']['e_exec']:+.1f} mm): an effective tolerance")
    say(f"    of {10 - models['B']['e_exec']:.1f} mm rather than delta minus an execution error. C (rule_model.py) has physical parameters: "
        f"execution error {models['C']['sigma']:.1f} mm, finger-width tolerance {models['C']['delta_perp']:.1f} mm. All three are tested:")
    const = np.full(len(Dl), fit.ok1.mean())
    say("  test 1, out of sample, success given the measured error at the trigger (conditional): delta test, 70 mm opening "
        "(delta 5 mm), delta/delta.csv")
    L += calib_lines(Dl, 5.0, models, {"C ignoring the new delta": RM.p_success(Dl.e, 10.0, models["C"], "C"), "constant (fit mean)": const})
    say("  test 2, out of sample, success given the measured error at the trigger (conditional): fresh cases (delta 10 mm), "
        "fresh/fresh.csv")
    L += calib_lines(Fx, 10.0, models)
    say("  in sample (fit data), success given the measured error at the trigger (conditional)")
    L += calib_lines(fit, 10.0, models)
    say("  whole rule, blind time -> success: error growth of the paper cases (natural occlusion) x success model C")
    gr = {kf: RM.growth(R[R.kf == kf]) for kf in ("CV", "IMM")}
    for d in (10.0, 5.0):
        say(f"    predicted first-attempt success at delta {d:g} mm: " + ";  ".join(
            f"{kf} " + ", ".join(f"T_b {T:.1f} s {p:.2f}" for T, p in zip((0.3, 0.6, 0.9, 1.2), RM.p_success_tb([0.3, 0.6, 0.9, 1.2], gr[kf], d, models["C"])))
            for kf in ("CV", "IMM")))
    Xf = Fx[Fx.blind.notna()]
    say(f"  test 3, out of sample, headline test of the rule, success predicted from the blind time alone: fresh cases (IMM), "
        f"error growth of the paper cases, {len(Xf)} runs with a trigger")
    L += tb_lines(Xf, RM.p_success_tb(Xf.blind.values, gr["IMM"], 10.0, models["C"]), const=True)
    gs = {kf: RM.growth(S[S.kf == kf]) for kf in ("CV", "IMM")}
    for kf in ("CV", "IMM"):
        X = Dl[(Dl.kf == kf) & Dl.blind.notna()]
        say(f"  test 4, out of sample, headline test of the rule, success predicted from the blind time alone: delta test (delta "
            f"5 mm), {kf}, error growth of the 80 mm sweep, {len(X)} runs")
        L.extend(tb_lines(X, RM.p_success_tb(X.blind.values, gs[kf], 5.0, models["C"]), const=True))
    for kf in ("CV", "IMM"):
        X = R[(R.kf == kf) & R.blind.notna()]
        say(f"  in sample, success predicted from the blind time alone: natural occlusion, {kf}")
        L += tb_lines(X, RM.p_success_tb(X.blind.values, gr[kf], 10.0, models["C"]))
    say("  visibility x filter interaction (7.5, contribution 3) through the rule, rule.csv: each triggered run's first-attempt success")
    say("  predicted from its blind time (error growth of its filter x model C); clean = ok of all 185 runs, retries included")
    pr = {}
    for cfg, ab in (("baseline CV", "- - R"), ("V1 CV", "V - R"), ("baseline IMM", "- I R"), ("V1 IMM", "V I R")):
        A, X, kf = rule[rule.config == cfg], R[R.config == cfg], cfg.split()[-1]
        k = A.set_index(["case", "seed"]).ok
        same = int((k == abl[abl.config == ab].set_index(["case", "seed"]).ok.reindex(k.index)).sum())
        p = RM.p_success_tb(X.blind.values, gr[kf], 10.0, models["C"])
        pr[kf, cfg.split()[0]] = (X.ok1.mean(), p.mean(), A.ok.mean())
        say(f"    {cfg:12s} clean {int(A.ok.sum())}/{len(A)} ({int((A.ok.astype(bool) & (A.retries > 0)).sum())} after a retry); triggered "
            f"{len(X)}, first attempt observed {X.ok1.mean():.3f}, predicted {p.mean():.3f}; median blind {X.blind.median():.2f} s, fitted "
            f"median error there {RM.median_curve(gr[kf], X.blind.median()):.1f} mm; ok as ablation '{ab}' run for run: {same}/{len(A)}")
    for kf in ("CV", "IMM"):
        (o0, p0, c0), (o1, p1, c1) = pr[kf, "baseline"], pr[kf, "V1"]
        say(f"    {kf:3s} V1 - baseline: first attempt (triggered runs) observed {100 * (o1 - o0):+.1f} pts, predicted {100 * (p1 - p0):+.1f} pts;"
            f"  clean grasps (all runs) {100 * (c1 - c0):+.1f} pts")

    # ------------------------------------------------------------ 7.4
    say(head("7.4 Prediction test, 70 mm opening (delta/delta.csv vs sweep/sweep.csv at the same heights and seeds): contribution 2"))
    S80 = S[S.h.isin(delta.h.unique()) & S.seed.isin(delta.seed.unique())]
    say("  P1, error at which success (ok, all cells pooled) falls through a level, 80 mm -> 70 mm (delta.py: level 65%):")
    say("    " + "   ".join(f"{lv:.0%}: {ok_crossing(S80, lv):.2f} -> {ok_crossing(Dl, lv):.2f} mm" for lv in (0.5, 0.6, 0.65, 0.7, 0.75)))
    h80, h70 = (X.groupby(pd.cut(X.e, DELTA_BINS), observed=True).ok.mean().iloc[0] / 2 for X in (S80, Dl))
    say(f"    half of the success at 0-2.5 mm ({h80:.2f} and {h70:.2f}): {ok_crossing(S80, h80):.2f} -> {ok_crossing(Dl, h70):.2f} mm")
    say("    first attempt, 65%: " + f"{ok_crossing(S80, 0.65, 'ok1'):.2f} -> {ok_crossing(Dl, 0.65, 'ok1'):.2f} mm")
    say("  P2, success where the median error is below 5 mm, per height cell (ok of all runs, 70 mm vs 80 mm):")
    R80 = sweep[sweep.h.isin(delta.h.unique()) & sweep.seed.isin(delta.seed.unique())]
    for kf in ("cv", "imm"):
        cells = []
        for h in sorted(delta.h.unique()):
            a, b = delta[(delta.kf == kf) & (delta.h == h)], R80[(R80.kf == kf) & (R80.h == h)]
            if 1e3 * a.e_trig.median() < 5:
                cells.append(f"h {h:.2f}: {a.ok.mean():.0%} vs {b.ok.mean():.0%} (median error {1e3 * a.e_trig.median():.1f} mm)")
        say(f"    {kf.upper():3s} " + ("   ".join(cells) if cells else "no cell"))
    small = (Dl.e < 2.5, S80.e < 2.5)
    say(f"    all runs with e_trig < 2.5 mm: 70 mm ok {Dl[small[0]].ok.mean():.2f} (first attempt {Dl[small[0]].ok1.mean():.2f}, n "
        f"{int(small[0].sum())}) vs 80 mm ok {S80[small[1]].ok.mean():.2f} (first attempt {S80[small[1]].ok1.mean():.2f}, n {int(small[1].sum())})")
    say("  P3: see the limits above (T(5 mm)); IMM success at 70 mm per height: " + "   ".join(
        f"h {h:.2f}: blind {g.blind.median():.2f} s, ok {g.ok.mean():.0%}" for h, g in delta[delta.kf == "imm"].groupby("h")))

    # ------------------------------------------------------------ 7.5
    say(head("7.5 Ablation (ablation/ablation.csv): Table 2, Fig. 5, abstract, negative results"))
    cfgs = sorted(abl.config.unique())
    for c in cfgs:
        g = abl[abl.config == c]
        say(f"  {c}  ok {counts(g)}  lifted {int(g.success.sum())}  median blind {g.blind.median():.2f} s  mean retries "
            f"{g.retries.mean():.2f}  clean after a retry {int((g.ok.astype(bool) & (g.retries > 0)).sum())}")
    say("  abstract (REOBSERVE on): neither, cost only, IMM only, both = " +
        ", ".join(str(int(abl[abl.config == c].ok.sum())) for c in ("- - R", "V - R", "- I R", "V I R")) + " of 185")
    for j, name in enumerate(("V visibility cost", "I IMM filter", "R REOBSERVE")):
        n01 = n10 = 0
        on_ok = off_ok = on_l = off_l = 0
        for c in cfgs:
            f = c.split()
            if f[j] == "-":
                f[j] = "VIR"[j]
                on = " ".join(f)
                a, b, _ = mcnemar(abl, "config", c, on)
                n01, n10 = n01 + a, n10 + b
                on_ok, off_ok = on_ok + int(abl[abl.config == on].ok.sum()), off_ok + int(abl[abl.config == c].ok.sum())
                on_l, off_l = on_l + int(abl[abl.config == on].success.sum()), off_l + int(abl[abl.config == c].success.sum())
        p = min(1.0, 2 * stats.binom.cdf(min(n01, n10), n01 + n10, 0.5))
        say(f"  {name:18s} on vs off, 740 paired runs: ok {on_ok} vs {off_ok}, fixed {n01}, broke {n10}, McNemar p = {p:.2g};"
            f" lifted {on_l} vs {off_l}")
    say(f"  clean grasps after a retry: {int((abl.ok.astype(bool) & (abl.retries > 0)).sum())} runs (finger contact during a retry is"
        f" allowed); REOBSERVE off still retries (mean retries per run, R off: {abl[abl.config.str.endswith('-')].retries.mean():.2f})")
    say(f"  median blind time, baseline (- I R) {abl[abl.config == '- I R'].blind.median():.2f} s, V1 (V I R) "
        f"{abl[abl.config == 'V I R'].blind.median():.2f} s")

    # ------------------------------------------------------------ 7.6 fresh
    say(head("7.6 Fresh cases (fresh/fresh.csv): contribution 3, abstract, Fig. 6"))
    say("  as in the outline (column a of the CSV, static rolling balls counted as accelerating):")
    say(f"    P1 a > {A_RULE:.4f}: {effect(fresh[fresh.a > A_RULE])}")
    say(f"    P2 a = 0: {effect(fresh[fresh.a == 0])}")
    say("  corrected (a ball at rest has a = 0; fresh.py and fresh/summary.txt):")
    moving = ~Fr.case.str.contains(r"_s0\.0_")
    say(f"    all: {effect(Fr)}")
    say(f"    P1 moving, a > threshold: {effect(Fr[moving & (Fr.a > A_RULE)])}")
    say(f"    P2 a = 0 (constant speed and static): {effect(Fr[Fr.a == 0])}")
    say(f"    moving, 0 < a <= threshold: {effect(Fr[moving & (Fr.a > 0) & (Fr.a <= A_RULE)])}")
    for r in rows:
        if r["set"] == "fresh":
            say(f"    {r['group']:34s} {100 * r['mean']:+5.1f} pts [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}], {r['n']} cases; "
                f"Wilcoxon p zsplit {r['p']['zsplit']:.2g}, pratt {r['p']['pratt']:.2g}, wilcox {r['p']['wilcox']:.2g}")
    st = pd.concat([F[F.g == "static"], Fr[Fr.g == "static"]])
    say(f"  static balls, paper and fresh pooled: {effect(st)}")
    say(f"  McNemar, fresh, all runs: fixed {mcnemar(fresh, 'method', 'baseline', 'V1')[0]}, broke "
        f"{mcnemar(fresh, 'method', 'baseline', 'V1')[1]}, p = {mcnemar(fresh, 'method', 'baseline', 'V1')[2]:.2g}")
    a_mov = Fr[moving & ~Fr.case.str.startswith("line")].drop_duplicates("case").a
    say(f"  accelerations of the moving accelerating fresh cases: {a_mov.min():.3f}-{a_mov.max():.3f} m/s^2; cases with 0 < a <= "
        f"threshold: {int(((a_mov > 0) & (a_mov <= A_RULE)).sum())}; between 0.01 and 0.06 m/s^2: {int(((a_mov > 0.01) & (a_mov < 0.06)).sum())}")
    say(f"  median blind: baseline {fresh[fresh.method == 'baseline'].blind.median():.2f} s, V1 {fresh[fresh.method == 'V1'].blind.median():.2f} s")

    # ------------------------------------------------------------ 7.7
    say(head("7.7 Fairness and alternatives (tuning_*/, tuning_test/test.csv, final.csv): Table 3, negative results"))
    nb_w, nb_l = (pd.read_csv(f"{src}/{f}/runs.csv") for f in ("tuning_base", "tuning_base_local"))
    say(f"  baseline retune with the camera in the loop: {nb_w.trial.nunique()} trials wide search + {nb_l.trial.nunique()} local = "
        f"{nb_w.trial.nunique() + nb_l.trial.nunique()} trials on {nb_l.case.nunique()} tuning cases x search seeds "
        f"{sorted(int(x) for x in nb_l.seed.unique())}; validation: {pd.read_csv(f'{src}/tuning_base_local/validation.csv').candidate.nunique()} "
        f"candidates on the 37 paper cases x seeds 0-2; winner: the current weights")
    v1, v2 = (pd.read_csv(f"{src}/{f}/runs.csv") for f in ("tuning_vis_night1", "tuning_vis"))
    say(f"  visibility-term tuning (P): night 1 {v1.trial.nunique()} trials, night 2 {v2.trial.nunique()} trials, search seeds "
        f"{sorted(int(x) for x in v2.seed.unique())}, validation seeds 0-2 on the 37 paper cases")
    names = {"baseline (DBPF)": "baseline", "V1 (collision spheres, no selector term)": "V1"}
    T = test.assign(candidate=test.candidate.replace(names))
    for c in T.candidate.unique():
        say(f"  final test {c:26s} ok {counts(T[T.candidate == c])}" + ("" if c in ("baseline", "V1") else
            "   vs V1: fixed {}, broke {}, p = {:.2g}".format(*mcnemar(T, "candidate", "V1", c))))
    say(f"  {FN.label('VMC-style')}: ok {counts(final[final.method == 'VMC-style'])}, no grasp in "
        f"{int(final[final.method == 'VMC-style'].t_grasp.isna().sum())} runs")

    # ------------------------------------------------------------ limitations
    say(head("Limitations: 'no IK goal' when planning the lift (outline:103)"))
    for name, D, key in (("final", final, "method"), ("ablation", abl, "config"), ("rule", rule, "config"), ("sweep", sweep, ["kf", "h"]),
                         ("delta", delta, ["kf", "h"]), ("fresh", fresh, "method"), ("tuning_test", test, "candidate"),
                         ("tuning_base_local runs", nb_l, "trial")):
        say(f"  {name:22s} {no_ik(D, key)}")

    # ------------------------------------------------------------ timing
    say(head("Timing (Section 3.1): timing/ (timing.py) and tuning_mppi/calibration.csv"))
    if os.path.exists(f"{src}/timing/ticks.csv"):
        tk, lf = rd("timing/ticks.csv"), rd("timing/lifts.csv")
        q = lambda x, p: np.percentile(x, p)
        say(f"  {tk.rep.nunique()} repetitions of the 6 README runs, {len(tk)} MPPI ticks (machine: see timing/summary.txt)")
        say(f"  MPPI solve: median {q(tk.solve_ms, 50):.1f} ms, p99 {q(tk.solve_ms, 99):.1f} ms, max {tk.solve_ms.max():.1f} ms; "
            f"controller compute per tick: p99 {q(tk.tick_ms, 99):.1f} ms, max {tk.tick_ms.max():.1f} ms, {np.mean(tk.tick_ms > 20):.2%} of "
            f"ticks over 20 ms")
        say(f"  target refresh (grasp pose + posture selector): median {tk.refresh_ms.median():.1f} ms; target age at the solve: "
            + ", ".join(f"{a:.0f} ms in {n / len(tk):.0%}" for a, n in tk.age_ms.round().value_counts().sort_index().items()))
        say(f"  TCP vs committed command: median {tk.track_mm.median():.2f} mm, p95 {q(tk.track_mm.dropna(), 95):.2f} mm")
        lt = lf.ik_ms + lf.ompl_ms + lf.simplify_ms
        say(f"  lift planning (IK goal + RRT-Connect + simplification): {lt.min():.0f}-{lt.max():.0f} ms, median {lt.median():.0f} ms "
            f"({len(lf)} lifts) = {lt.min() / 20:.1f}-{lt.max() / 20:.1f} control periods")
    else:
        say("  timing/ not found: run python3 timing.py --out ../results/timing")
    if os.path.exists(f"{src}/tuning_mppi/calibration.csv"):
        cal = rd("tuning_mppi/calibration.csv")
        r = cal[(cal.K == 400) & (cal.H == 30)].iloc[0]
        say(f"  MPPI calibration (tune_mppi.py, ThinkPad P50, 4 threads), K 400 x H 30: mean {r.mean_ms} ms, p99 {r.p99_ms} ms")

    # ------------------------------------------------------------ protocol
    say(head("Protocol (Section 6): cases and seeds"))
    for name, D in (("final", final), ("ablation", abl), ("rule", rule), ("sweep", sweep), ("delta", delta), ("fresh", fresh),
                    ("tuning_test", test), ("tuning search", nb_l)):
        kinds = D.drop_duplicates("case").case.str.extract(r"^(free|line_svarying|line|turn)")[0].value_counts().to_dict()
        say(f"  {name:14s} {D.case.nunique():3d} cases {kinds}, seeds {sorted(int(s) for s in D.seed.unique())}")
    say("  the 37 paper cases (28 rolling incl. 5 static + 9 turntables) served development, V1's hand choice, validation (seeds 0-2),")
    say("  the test (seeds 3-7) and every rule analysis; only the 136 fresh cases are confirmatory")

    # ------------------------------------------------------------ no source
    say(head("Outline numbers with no source in the package"))
    say("  'about 1.1 s of view' for an online acceleration switch (outline:24, 92): no data or script")
    say("  '16.3 ms on a 2-core cloud machine' (outline:34): no data (timing.py on that machine would give it)")
    say("  'faster approaches' (outline:60, Table 3): only the 75-trial MPPI retune is in the package")
    return (L + phase2(src, models["C"], gr, gs) + robustness(src, models["C"], gr) + phase3(src, models["C"], gr)
            + phase3_explore(src, models["C"], gr) + addendum(src) + figure_values(src, models["C"], gr, gs)
            + phase4(src, models["C"], gr) + phase4_explore(src, models["C"], gr) + figure_values_p4(src))


if __name__ == "__main__":
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        sys.exit(0)
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = os.path.abspath(sys.argv[1])
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    lines = main(src)
    text = "\n".join(lines).lstrip("\n")
    with open(f"{src}/paper_numbers.txt", "w") as f:
        f.write(text + "\n")
    print(text)
