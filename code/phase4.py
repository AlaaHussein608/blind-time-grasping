"""Phase 4 (results/PREREGISTRATION_phase4.md): the runs that complete the design, with the settings of the existing runs.
  Part 1. VMC-like (IMM, REOBSERVE on, the Phase 3 winner of ../results/tuning_vmc/best_params.json) on the 37 kinematic
          cases of the final set (final.CASES[:37]: test_grasp.L, 23 at constant speed and 5 static, and
          test_grasp.VARYING, 9 at varying speed) x seeds 3-7, with final.py's run function, as vmc_test.py ran the paper
          cases: 185 runs.
  Part 2. The never-blind camera and the oracle (final.METHODS: the baseline controller with the see-through camera, or
          with the true ball state) on the 136 fresh cases (fresh.CASES) x seeds 3-4, with final.py's run function and
          the acceleration column of fresh.py: 544 runs.
Each run also records its first robot-ball contact (time, controller state, robot body), as near_threshold.py does.

  python3 phase4.py --predict                       no simulation: the predicted values and pre-run numbers of the
                                                    preregistration, from the existing CSVs
  python3 phase4.py --identity                      3 existing rows (VMC-like, never-blind, oracle) rerun as Phase 4 runs
                                                    them; writes ../results/identity_check_phase4/phase4_rows.txt
  python3 phase4.py --quick --workers 2 --out DIR   smoke test: one case per method, seed 3
  python3 phase4.py                                 729 runs (~0.7 h with 4 workers), writes ../results/phase4/phase4.csv
Resume: run the same command again; cells (set x method x seed) already complete are skipped.
"""

import os
import csv
import json
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import final
import fresh
import near_threshold as NT
import vmc_test
from identity_check import label, formatted

RES = "../results"
FIELDS = ["set", "method", "a", "seed", "case"] + TV.REC + ["touch_t", "touch_state", "touch_body"]       # as vmc.csv
PARTS = [("final-line", "VMC-like", final.CASES[:37], (3, 4, 5, 6, 7)),
         ("fresh", "never-blind", fresh.CASES, (3, 4)),
         ("fresh", "oracle", fresh.CASES, (3, 4))]


def run_cell(task):
    """One run with final.run_final; fresh cases also get fresh.py's acceleration column a (final-set rows leave it
    empty, as vmc.csv does)."""
    s, m, case, seed, params = task
    NT.TOUCH.clear()
    if m == "VMC-like":
        final.METHODS[m] = (params, "vmc", "imm", None)
    rec = final.run_final((m, case, seed))
    if s == "fresh":
        rec["a"] = round(fresh.accel(case), 4)
    return dict(rec, set=s, touch_t=NT.TOUCH.get("touch_t", np.nan), touch_state=NT.TOUCH.get("touch_state", ""),
                touch_body=NT.TOUCH.get("touch_body", ""))


# ---------------------------------------------------------------- identity check
def identity(params):
    """Reruns, each in a fresh worker with this script's initializer, the first row with a grasp trigger recorded after
    the blind-time fix of: vmc.csv (VMC-like, paper cases), neverblind_rerun.csv (never-blind) and final.csv (oracle).
    Compares every column of the source file except wall_s and placed, as the CSV writer formats it."""
    cases = {label(c): c for c in final.CASES}
    rows = [("vmc/vmc.csv", lambda r: r["set"] == "paper"), ("neverblind_rerun/neverblind_rerun.csv", lambda r: True),
            ("final/final.csv", lambda r: r["method"] == "oracle")]                  # the oracle records no blind time
    ctx, jobs = mp.get_context("spawn"), []
    for src, keep in rows:
        with open(f"{RES}/{src}", newline="") as f:
            rd = csv.DictReader(f)
            r = next(r for r in rd if keep(r) and r["e_trig"] not in ("", "nan")
                     and (r["blind"] in ("", "nan") or float(r["blind"]) >= 0.04))
            fields = rd.fieldnames
        pool = ctx.Pool(1, initializer=NT.init, initargs=(False,))
        if src.startswith("vmc"):
            job = pool.apply_async(vmc_test.run_cell, (("paper", cases[r["case"]], int(r["seed"]), params),))
        else:
            job = pool.apply_async(run_cell, (("final", r["method"], cases[r["case"]], int(r["seed"]), params),))
        jobs.append((src, fields, r, pool, job))
    lines, same = ["Phase 4 identity check: 3 existing rows rerun with phase4.py's worker (near_threshold.init) and run function", ""], 0
    for src, fields, r, pool, job in jobs:
        new = formatted(fields, {k: v for k, v in job.get().items() if k in fields})
        pool.close()
        cols = [k for k in fields if k not in ("wall_s", "placed")]
        diff = [k for k in cols if new[k] != r[k]]
        same += not diff
        lines += [f"{src}  method {r['method']}  case {r['case']}  seed {r['seed']}",
                  f"  {len(cols)} columns compared: " + ("all identical" if not diff else "DIFFERENT: " + ", ".join(diff)),
                  "  " + "  ".join(f"{k} {r[k]} | {new[k]}" for k in ("ok", "success", "retries", "blind", "e_trig", "t_grasp"))
                  + f"   (original | rerun; wall_s {r['wall_s']} | {new['wall_s']})"]
    lines += ["", f"{same} of {len(jobs)} rows identical in every compared column"]
    out = f"{RES}/identity_check_phase4"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/phase4_rows.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return same == len(jobs)


# ---------------------------------------------------------------- predicted values (no simulation)
GR = {"accelerating, pooled": ("rolling", "turntable"), "constant speed": ("constant",), "static": ("static",),
      "all": ("static", "varying", "constant", "turntable", "rolling", "rolling low")}


def existing():
    """The frozen rule (as paper_numbers.main) and the existing runs with the columns of paper_numbers.runs: the final set
    (final.csv; the 166 never-blind rows from before the blind-time fix take blind, e_p0 and e_v0 from
    neverblind_rerun.csv; VMC-like: the paper-case runs of vmc.csv) and the fresh set (fresh.csv; VMC-like: vmc.csv)."""
    import paper_numbers as PN
    import rule_model as RM
    rd = lambda f: pd.read_csv(f"{RES}/{f}")
    rule = rd("rule/rule.csv")
    R = PN.prep(rule[rule.config != "oracle"])
    fit = pd.concat([R, PN.prep(rd("sweep/sweep.csv"))])
    par, g = RM.fit_success(fit.e, fit.ok1, 10.0, "C"), RM.growth(R[R.kf == "IMM"])
    F, V = rd("final/final.csv"), rd("vmc/vmc.csv")
    nb = rd("neverblind_rerun/neverblind_rerun.csv").set_index(["case", "seed"])
    old = (F.method == "never-blind") & (F.blind < 0.04)
    for c in ("blind", "e_p0", "e_v0"):
        F.loc[old, c] = nb.loc[pd.MultiIndex.from_frame(F.loc[old, ["case", "seed"]]), c].values
    P, Q = V[V.set == "paper"], V[V.set == "fresh"]
    F = pd.concat([F, P])
    F["a"] = [PN.paper_accel(c, s) for c, s in zip(F.case, F.seed)]
    Fr = pd.concat([rd("fresh/fresh.csv"), Q])
    Fr["a"] = Fr.a.where(~Fr.case.str.contains(r"_s0\.0_"), 0.0)
    return PN, par, g, {s: PN.runs(X.assign(g=PN.groups(X)), g, 10.0, par) for s, X in (("final", F), ("fresh", Fr))}, int(old.sum())


def predict():
    PN, par, g, D, n_old = existing()
    pts = lambda v: f"{100 * v:+.1f}"

    def diff(s, grp, a, b, col="ok", trig=False):
        X = D[s][D[s].g.isin(GR[grp])]
        arms = {k: X[X.method == k] for k in (a, b)}
        d, _ = PN.contrast(arms, {b: 1, a: -1}, col, trig)
        lo, hi = PN.boot_ci(d.values)
        cond = PN.contrast(arms, {b: 1, a: -1}, "p", True)[0].mean() if trig else None
        return d.mean(), lo, hi, len(d), cond

    def term(s, grp, m):
        T = D[s][(D[s].method == m) & D[s].g.isin(GR[grp]) & D[s].t]
        return T.groupby("case").p.mean().mean(), T.case.nunique(), len(T)

    print(f"frozen rule: model C p_max {par['p_max']:.3f}, sigma {par['sigma']:.3f} mm, delta_perp {par['delta_perp']:.3f} mm, delta 10 mm; "
          f"IMM growth e0 {g['e0']:.2f} mm, v {g['v']:.2f} mm/s, a {g['a']:.2f} mm/s^2, s {g['s']:.2f}")
    print(f"never-blind rows of final.csv with blind, e_p0, e_v0 from neverblind_rerun.csv: {n_old}")
    print("\nA. pre-run numbers: rule term of the source runs - rule term of the comparison arm's runs in the test set")
    print("| ID | Comparison | Test set, group | Pre-run [pts] | Source runs: term (cases, runs) | Comparison arm: term (cases, runs) |")
    print("|---|---|---|---|---|---|")
    for cid, m, a, s, grp, src in (("A1", "VMC-like", "baseline", "final", "constant speed", "fresh"),
                                   ("A2", "VMC-like", "V1", "final", "constant speed", "fresh"),
                                   ("A3", "never-blind", "baseline", "fresh", "accelerating, pooled", "final"),
                                   ("A4", "never-blind", "baseline", "fresh", "constant speed", "final")):
        t1, t0 = term(src, grp, m), term(s, grp, a)
        print(f"| {cid} | {m} − {a} | {s}, {grp} | {pts(t1[0] - t0[0])} | {m}, {src} set: {t1[0]:.3f} ({t1[1]}, {t1[2]}) "
              f"| {a}, {s} set: {t0[0]:.3f} ({t0[1]}, {t0[2]}) |")
    print("\nA. known before the runs: the final set's own never-blind runs, first attempt (triggered), never-blind - baseline")
    for grp in ("accelerating, pooled", "constant speed"):
        e, lo, hi, n, cond = diff("final", grp, "baseline", "never-blind", "ok1", True)
        print(f"  {grp}: observed {pts(e)} [{pts(lo)}, {pts(hi)}], {n} cases; conditional prediction {pts(cond)}")
    print("\nB. predicted values: the same contrast, clean grasps (ok, all runs), on the other case set")
    print("| ID | Comparison | Test set, group | Predicted [pts] | Source: set, group, 95% CI, cases |")
    print("|---|---|---|---|---|")
    for cid, b, a, s, grp, src in (("B1", "VMC-like", "baseline", "final", "constant speed", "fresh"),
                                   ("B2", "VMC-like", "V1", "final", "constant speed", "fresh"),
                                   ("B3", "never-blind", "baseline", "fresh", "accelerating, pooled", "final"),
                                   ("B4", "never-blind", "baseline", "fresh", "constant speed", "final"),
                                   ("B5", "never-blind", "baseline", "fresh", "static", "final"),
                                   ("B6", "oracle", "never-blind", "fresh", "accelerating, pooled", "final"),
                                   ("B7", "oracle", "never-blind", "fresh", "constant speed", "final"),
                                   ("B8", "never-blind", "VMC-like", "fresh", "accelerating, pooled", "final"),
                                   ("C1", "oracle", "never-blind", "fresh", "all", "final")):
        e, lo, hi, n, _ = diff(src, grp, a, b)
        print(f"| {cid} | {b} − {a} | {s}, {grp} | {pts(e)} | {src} set, {grp}: [{pts(lo)}, {pts(hi)}], {n} cases |")
    print("\nfor the run time: sum of wall_s [h]: V1 on the 37 kinematic final cases "
          f"{D['final'][(D['final'].method == 'V1') & D['final'].case.str.startswith('line')].wall_s.sum() / 3600:.2f}; "
          f"fresh baseline {D['fresh'][D['fresh'].method == 'baseline'].wall_s.sum() / 3600:.2f}; mean wall_s per run on the final set, "
          + ", ".join(f"{m} {D['final'][D['final'].method == m].wall_s.mean():.1f} s" for m in ("baseline", "never-blind", "oracle")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--predict", action="store_true", help="only print the predicted values (no simulation)")
    ap.add_argument("--identity", action="store_true", help="rerun 3 existing rows and compare")
    ap.add_argument("--quick", action="store_true", help="smoke test: one case per method, seed 3")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    if a.predict:
        predict()
        raise SystemExit
    params = json.load(open(f"{RES}/tuning_vmc/best_params.json"))["params"]
    if a.identity:
        raise SystemExit(0 if identity(params) else 1)
    parts = [(s, m, [cases[0] if s == "final-line" else cases[20]], (3,)) for s, m, cases, _ in PARTS] if a.quick else PARTS
    out = a.out or ("phase4_quick" if a.quick else f"{RES}/phase4")
    os.makedirs(out, exist_ok=True)
    path = f"{out}/phase4.csv"
    done = pd.read_csv(path).groupby(["set", "method", "seed"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    print("VMC-like parameters:", params, flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=NT.init, initargs=(a.quick,)) as pool:
        for s, m, cases, seeds in parts:
            for seed in seeds:
                if done.get((s, m, seed), 0) == len(cases):
                    print(f"{s} {m} seed {seed} already done", flush=True)
                    continue
                recs = list(pool.imap_unordered(run_cell, [(s, m, c, seed, params) for c in cases]))
                TV.append_csv(path, FIELDS, recs)
                print(f"{s} {m} seed {seed}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                      f"{sum(r['ok'] and not r['retries'] for r in recs)}", flush=True)
