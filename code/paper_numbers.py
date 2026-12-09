"""Every number in the paper outline, recomputed from the result data in results/ (no simulation), each with its source.

  python3 paper_numbers.py ../results       writes ../results/paper_numbers.txt (about 3 min: bootstraps and model fits)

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


def boot_ci(d, n=20000):
    rng = np.random.default_rng(0)
    return np.percentile([rng.choice(d, len(d)).mean() for _ in range(n)], [2.5, 97.5])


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
    return L


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = os.path.abspath(sys.argv[1])
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    lines = main(src)
    text = "\n".join(lines).lstrip("\n")
    with open(f"{src}/paper_numbers.txt", "w") as f:
        f.write(text + "\n")
    print(text)
