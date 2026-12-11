"""Phase 3 pre-run numbers (results/PREREGISTRATION_phase3.md, section 5 A), written after the selection and committed
alone before any test run; reported, not judged. Each is the frozen rule on the blind times of the winner's selection
runs in a motion group, minus the rule on the blind times of the existing baseline (A1-A4) or V1 (A6-A9) runs of the
test set in that group. The rule term of a set of runs is the mean over its cases of each case's mean predicted
first-attempt success over its triggered runs (one arm of paper_numbers.contrast). The tuning cases have no
constant-speed group, so A5 and A10 have no pre-run number.

  python3 vmc_prerun.py    reads ../results/tuning_vmc/selection.csv and best_params.json, the rule's data (rule.csv,
                           sweep.csv) and the test set's runs (final.csv, fresh.csv); writes
                           ../results/PREREGISTRATION_phase3_prerun.md
"""
import argparse
import json
import time
import pandas as pd
import tune_vis as TV                       # sets the working directory to code/
import paper_numbers as PN
import rule_model as RM

GROUPS = {"accelerating, pooled": ("rolling", "turntable"), "turntable": ("turntable",), "rolling, a > 0.0247": ("rolling",)}
CHECKS = [("A1", "baseline", "paper", "accelerating, pooled"), ("A2", "baseline", "paper", "turntable"),
          ("A3", "baseline", "paper", "rolling, a > 0.0247"), ("A4", "baseline", "fresh", "accelerating, pooled"),
          ("A5", "baseline", "fresh", "constant speed"), ("A6", "V1", "paper", "accelerating, pooled"),
          ("A7", "V1", "paper", "turntable"), ("A8", "V1", "paper", "rolling, a > 0.0247"),
          ("A9", "V1", "fresh", "accelerating, pooled"), ("A10", "V1", "fresh", "constant speed")]


def tuning_case(c):
    """Label (as tune_vis.run_one) and acceleration [m/s^2] of a tuning case: rolling friction 5/7 mu_r g with the case's
    fixed mu_r, turntable v^2 / r, 0 for a ball at rest."""
    if c[0] == "free":
        _, speed, x0, y0, n, mu, _ = c
        return f"free_s{speed}_x{x0}_y{y0}_n{n[0]},{n[1]}", 5 / 7 * mu * 9.81 if speed > 0 else 0.0
    _, cx, cy, rad, speed, start, sign = c
    return f"turn_c{cx},{cy}_r{rad}_s{speed}_a{start}_{sign}", speed ** 2 / rad


def term(X, g, par):
    """Rule term of the runs X, with its numbers of cases and triggered runs."""
    T = PN.runs(X, g, 10.0, par)
    T = T[T.t]
    return T.groupby("case").p.mean().mean(), T.case.nunique(), len(T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", default="../results/tuning_vmc/selection.csv")
    ap.add_argument("--best", default="../results/tuning_vmc/best_params.json")
    ap.add_argument("--out", default="../results/PREREGISTRATION_phase3_prerun.md")
    a = ap.parse_args()
    rd = lambda f: pd.read_csv(f"../results/{f}")
    rule = rd("rule/rule.csv")
    R = PN.prep(rule[rule.config != "oracle"])              # the frozen rule, fitted as in paper_numbers.main
    fit = pd.concat([R, PN.prep(rd("sweep/sweep.csv"))])
    par, g = RM.fit_success(fit.e, fit.ok1, 10.0, "C"), RM.growth(R[R.kf == "IMM"])
    best = json.load(open(a.best))
    W = pd.read_csv(a.sel)
    W = W[W.trial == best["trial"]]
    W = W.assign(a=W.case.map(dict(tuning_case(c) for c in TV.TUNE_CASES)))
    W = W.assign(g=PN.groups(W))
    F, Fr = PN.grouped(rd("final/final.csv"), rd("fresh/fresh.csv"))
    test = {"paper": F, "fresh": Fr}
    p = best["params"]
    L = ["# Phase 3 pre-run numbers", "",
         f"Written {time.strftime('%Y-%m-%d %H:%M')} by `code/vmc_prerun.py`, after the selection and before any test run "
         "(`PREREGISTRATION_phase3.md` §5 A). Reported, not judged.", "",
         f"- Winner (`results/tuning_vmc/best_params.json`): trial {best['trial']}; w {p['w_vis']:.4g}, γ {p['vmc_gamma']:.4g}, "
         f"ζ {p['zeta']:.4g} m/s, d_s {p['d_s']:.4g} m, d_i {p['d_s'] + p['dd_i']:.4g} m; mean score per run "
         f"{best['mean_score']:.4f} on the tuning cases × seeds 2-3.",
         f"- Frozen rule, fitted as in `paper_numbers.main`: model C p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, "
         f"delta_perp {par['delta_perp']:.3f} mm, delta 10 mm; IMM natural-occlusion growth e0 {g['e0']:.2f} mm, "
         f"v {g['v']:.2f} mm/s, a {g['a']:.2f} mm/s², s {g['s']:.2f}.",
         "- Each number: the rule term of the winner's 208 selection runs in the motion group, minus the rule term of the "
         "existing baseline (A1-A4) or V1 (A6-A9) runs of the test set in that group (`final.csv`: 37 paper cases × seeds "
         "3-7; `fresh.csv`: 136 fresh cases × seeds 3-4).",
         "- Rule term: the frozen rule's predicted first-attempt success from each triggered run's blind time; the mean "
         "over each case's triggered runs, then over the cases.",
         "- Groups: `paper_numbers.groups`. Tuning cases: rolling friction a = 5/7 μ_r g with the case's fixed μ_r; "
         "turntable v²/r.", "",
         "| ID | Comparison | Set, group | Pre-run [pts] | Selection runs: term (cases, runs) | Test-set runs: term (cases, runs) |",
         "|---|---|---|---|---|---|"]
    for cid, arm, s, grp in CHECKS:
        if grp not in GROUPS:
            L.append(f"| {cid} | VMC-like − {arm} | {s}, {grp} | none | no {grp} tuning cases | |")
            continue
        ws, wc, wn = term(W[W.g.isin(GROUPS[grp])], g, par)
        ts, tc, tn = term(test[s][(test[s].method == arm) & test[s].g.isin(GROUPS[grp])], g, par)
        L.append(f"| {cid} | VMC-like − {arm} | {s}, {grp} | {PN.PTS(ws - ts)} | {ws:.3f} ({wc}, {wn}) | {ts:.3f} ({tc}, {tn}) |")
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
