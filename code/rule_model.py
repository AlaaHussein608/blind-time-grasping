"""Probabilistic blind-time rule: a reanalysis of the result CSVs (no simulation). Used by rule.py and paper_numbers.py.

Two parts, fitted on the paper cases with the 80 mm opening (finger tolerance delta = 10 mm):

  error growth   the horizontal estimate error at the grasp trigger, e_trig, is log-normal around the median
                   m(T_b) = e0 + v T_b + a T_b^2 / 2
                 with e0 the measured median error at the start of the blind phase (e_p0) and v, a >= 0 fitted on the
                 log scale, per filter. Blind-time limit for a tolerance delta: m(T_max) = delta.
  success        a clean grasp at the first attempt (ok and no retry) given the error e at the trigger, form "C":
                   P = p_max * P(|e cos(th) + x1| < delta  and  |e sin(th) + x2| < delta_perp)
                 th ~ U(0, pi): direction of the horizontal error relative to the closing axis (not logged);
                 x1, x2 ~ N(0, sigma^2): execution error; delta = (opening - ball diameter) / 2 along the closing axis,
                 delta_perp: tolerance along the finger width. A narrower opening changes delta only.
                 For comparison: form "A" (closing axis only, no delta_perp) and form "B" (probit,
                 P = p_max * Phi((delta - e_exec - e) / s)).
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

DELTA_MM = 10.0                                   # 80 mm opening, 60 mm ball
FORMS = {"A": ("p_max", "sigma"), "B": ("p_max", "e_exec", "s"), "C": ("p_max", "sigma", "delta_perp")}
_X0 = {"A": [3.0, np.log(3.0)], "B": [3.0, 0.0, np.log(3.0)], "C": [3.0, np.log(3.0), np.log(15.0)]}
_TH = (np.arange(90) + 0.5) * np.pi / 180        # th in (0, pi/2): the probability is symmetric in th
_GH = np.polynomial.hermite_e.hermegauss(24)      # nodes and weights for an expectation over N(0, 1)


def first_attempt(D):
    """1 for a clean grasp at the first attempt (ok and no retry), else 0."""
    return ((D.ok == 1) & (D.retries == 0)).astype(int)


# ---------------------------------------------------------------- error growth
def growth(G):
    """Fit on the runs with a trigger (columns blind [s], e_trig and e_p0 [m]): dict e0, v, a [mm, mm/s, mm/s^2],
    s (spread of log e around the median) and n."""
    G = G[G.blind.notna() & G.e_trig.notna() & G.e_p0.notna()]
    e0 = 1e3 * G.e_p0.median()
    T, le = G.blind.values, np.log(np.maximum(1e3 * G.e_trig.values, 0.1))
    r = optimize.least_squares(lambda x: np.log(e0 + x[0] * T + 0.5 * x[1] * T ** 2) - le, [10.0, 5.0],
                               bounds=([0.0, 0.0], [np.inf, np.inf]))
    return dict(e0=e0, v=r.x[0], a=r.x[1], s=float(np.std(r.fun)), n=len(G))


def t_limit(g, delta_mm):
    """Blind time at which the median error reaches delta (0 if it starts above it, inf if it never does)."""
    e0, v, a = g["e0"], g["v"], g["a"]
    if e0 >= delta_mm:
        return 0.0
    if a <= 1e-12:
        return (delta_mm - e0) / v if v > 1e-12 else np.inf
    return (-v + np.sqrt(v * v + 2 * a * (delta_mm - e0))) / a


def limit(G, delta_mm, n_boot=2000):
    """Blind-time limit (the median error reaches delta) of the runs G of one filter, with its 95% bootstrap CI over the
    cases: (T, lo, hi). Used by rule.py, sweep.py, delta.py and the figures; paper_numbers.py (limit_lines) computes the
    same for two deltas at once from the same resamples, so that all give the same numbers."""
    G = G[G.e_trig.notna()]
    b = case_boot(G, lambda X: t_limit(growth(X), delta_mm), n=n_boot)
    return t_limit(growth(G), delta_mm), np.percentile(b, 2.5), np.percentile(b, 97.5)


def median_curve(g, T):
    """Fitted median error [mm] at blind times T."""
    T = np.asarray(T, float)
    return g["e0"] + g["v"] * T + 0.5 * g["a"] * T ** 2


def case_boot(G, stat, n=2000, seed=0):
    """Percentile-bootstrap replicates of stat(G) over cases (all runs of a resampled case together)."""
    idx = [np.flatnonzero(G.case.values == c) for c in pd.unique(G.case)]
    rng = np.random.default_rng(seed)
    return np.array([stat(G.iloc[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])]) for _ in range(n)])


# ---------------------------------------------------------------- success given the error at the trigger
def _band(c, d, s):
    return stats.norm.cdf((d - c) / s) - stats.norm.cdf((-d - c) / s)


def p_success(e_mm, delta_mm, par, form="C"):
    """Probability of a first-attempt clean grasp for errors e_mm at the trigger."""
    e = np.asarray(e_mm, float)
    if form == "B":
        return par["p_max"] * stats.norm.cdf((delta_mm - par["e_exec"] - e) / par["s"])
    e = e[:, None]
    q = _band(e * np.cos(_TH), delta_mm, par["sigma"])
    if form == "C":
        q = q * _band(e * np.sin(_TH), par["delta_perp"], par["sigma"])
    return par["p_max"] * q.mean(1)


def _par(th, form):
    return {k: 1 / (1 + np.exp(-x)) if k == "p_max" else (x if k == "e_exec" else np.exp(x)) for k, x in zip(FORMS[form], th)}


def nll(p, y):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_success(e_mm, y, delta_mm=DELTA_MM, form="C"):
    """Maximum-likelihood fit; returns the parameters, nll, AIC and n."""
    e, y = np.asarray(e_mm, float), np.asarray(y, float)
    r = optimize.minimize(lambda th: nll(p_success(e, delta_mm, _par(th, form), form), y), _X0[form], method="Nelder-Mead",
                          options=dict(xatol=1e-6, fatol=1e-6, maxiter=5000))
    return dict(_par(r.x, form), nll=r.fun, aic=2 * r.fun + 2 * len(FORMS[form]), n=len(y))


def scores(p, y):
    """Brier score, mean log-likelihood, AUC, mean prediction and observed rate."""
    p, y = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9), np.asarray(y, int)
    r, n1 = stats.rankdata(p), int(y.sum())
    n0 = len(y) - n1
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
    return dict(brier=float(np.mean((p - y) ** 2)), ll=-nll(p, y) / len(y), auc=auc, pred=float(p.mean()), obs=float(y.mean()))


def p_success_tb(T, g, delta_mm, par, form="C"):
    """Predicted first-attempt success at blind times T: the success model averaged over the log-normal error."""
    x, w = _GH
    w = w / w.sum()
    m = g["e0"] + g["v"] * np.atleast_1d(T) + 0.5 * g["a"] * np.atleast_1d(T) ** 2
    return np.array([np.sum(w * p_success(mi * np.exp(g["s"] * x), delta_mm, par, form)) for mi in m])
