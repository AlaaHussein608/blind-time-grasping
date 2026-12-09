"""Fresh-case test: baseline vs V1 (IMM, REOBSERVE on, current MPPI weights) on 136 new random cases that were never used
in development, tuning or testing (generator seeds 4041-4044; tuning used 2027-2029), seeds 3 and 4.
  64 free rolling balls (strat_free), 16 balls rolling in from far (strat_far), 24 turntables (strat_turn),
  32 kinematic constant-speed balls incl. static (strat_free starts, ball=None).
Prediction stated before the run (blind-time rule: the blind phase costs the grasp only if 1/2 a T_b^2 > delta,
i.e. a > 2 delta / T_b^2 = 0.025 m/s^2 for delta 10 mm, T_b 0.9 s):
  P1  ball acceleration > 0.025 m/s^2: V1 has more ok than the baseline.
  P2  constant speed (a = 0): V1 has no more ok than the baseline.
Correction after the run: the first version of accel() gave static free balls (speed 0) a = 5/7 mu_r g, so 14 of the
16 static free balls were counted in P1. A ball at rest does not accelerate: accel() now returns 0 for them, and the
summary takes the group from the case label (the column a of the runs in results/fresh/fresh.csv still holds the old value).

  python3 fresh.py --quick --workers 2     smoke test (2 cases, seed 3), writes fresh_quick/
  python3 fresh.py                         full run (2 x 136 x 2 = 544 runs, about 30-45 min), writes fresh/
  python3 fresh.py --summary ../results/fresh    only rewrite summary.txt from the fresh.csv in that folder (no simulation)
Resume: run the same command again; methods already complete in fresh.csv are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

V1 = dict(TV.HAND, gamma=0.0)
METHODS = {"baseline": (None, "dbpf"), "V1": (V1, "vis")}
CASES = (TV.strat_free(4041) + TV.strat_far(4043) + TV.strat_turn(4042) +
         [("line", *c[1:5]) for c in TV.strat_free(4044)[::2]])
A_RULE = 2 * 0.010 / 0.9 ** 2


def accel(case):
    """Ball acceleration [m/s^2]: rolling friction 5/7 mu_r g (0 for a ball at rest), turntable v^2 / r, kinematic line 0."""
    if case[0] == "free":
        return 5 / 7 * case[5] * 9.81 if case[1] > 0 else 0.0
    if case[0] == "turn":
        return case[4] ** 2 / case[3]
    return 0.0


def motion(D):
    """Motion group and acceleration of each run from its case label: static (speed 0), constant speed, rolling friction,
    turntable; a = 0 for static balls whatever the column a says."""
    static = D.case.str.contains(r"_s0\.0_")
    kind = D.case.str.split("_").str[0].map({"line": "constant speed", "free": "rolling friction", "turn": "turntable"})
    return kind.where(~static, "static"), D.a.where(~static, 0.0)


def run_fresh(task):
    m, case, seed = task
    params, approach = METHODS[m]
    TV.KF, TV.XRAY = "imm", None
    return dict(TV.run_one((params, case, seed, approach, {})), method=m, a=round(accel(case), 4))


def compare(D, label, lines):
    if D.empty:
        return lines.append(f"{label}: no runs")
    P = D.pivot_table(index=["case", "seed"], columns="method", values=["ok", "success"])
    n01, n10, p = TV.mcnemar(*({k: dict(ok=int(v)) for k, v in P[("ok", m)].items()} for m in ("baseline", "V1")))
    C = D.pivot_table(index="case", columns="method", values="ok", aggfunc="mean")
    d = (C.V1 - C.baseline).values
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(20000)]
    lines += [f"{label} ({len(C)} cases, {len(P)} runs)",
              f"  ok      baseline {int(P[('ok', 'baseline')].sum())}   V1 {int(P[('ok', 'V1')].sum())}   runs: fixed {n01}, broke {n10},"
              f" McNemar p = {p:.2g}   cases: V1 - baseline {100 * d.mean():+.1f} pts, 95% CI [{100 * np.percentile(boot, 2.5):+.1f},"
              f" {100 * np.percentile(boot, 97.5):+.1f}]  ({int((d > 0).sum())} better, {int((d < 0).sum())} worse)",
              f"  lifted  baseline {int(P[('success', 'baseline')].sum())}   V1 {int(P[('success', 'V1')].sum())}"]


def summary(D, out):
    group, a = motion(D)
    D = D.assign(group=group, a=a)
    lines = [f"fresh cases: {D.case.nunique()} new cases x seeds {sorted(int(s) for s in D.seed.unique())}; rule threshold a = {A_RULE:.3f} m/s^2",
             "static balls (speed 0) have a = 0 (corrected after the run, see the docstring of fresh.py)", ""]
    compare(D, "all", lines)
    compare(D[D.a > A_RULE], "P1  a > threshold (prediction: V1 better)", lines)
    compare(D[(D.a > 0) & (D.a <= A_RULE)], "    0 < a <= threshold", lines)
    compare(D[D.a == 0], "P2  a = 0, constant speed and static (prediction: V1 not better)", lines)
    lines += ["", "by motion:"]
    for g in ("static", "constant speed", "rolling friction", "turntable"):
        compare(D[D.group == g], f"    {g}", lines)
    lines.append("")
    for m in METHODS:
        g = D[D.method == m]
        lines.append(f"{m:9s} median blind {g.blind.median():.2f} s   median e_trig {1e3 * g.e_trig.median():.1f} mm   errors "
                     f"{int((g.error.fillna('') != '').sum())}")
    text = "\n".join(lines)
    with open(f"{out}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes fresh_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/fresh.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/fresh.csv"), a.summary)
        raise SystemExit
    out, cases, seeds = ("fresh_quick", [CASES[20], CASES[110]], (3,)) if a.quick else ("fresh", CASES, (3, 4))
    os.makedirs(out, exist_ok=True)
    path = f"{out}/fresh.csv"
    done = pd.read_csv(path).method.value_counts() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for m in METHODS:
            if done.get(m, 0) == len(cases) * len(seeds):
                print(f"{m} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_fresh, [(m, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["method", "a", "seed", "case"] + TV.REC, recs)
            print(f"{m}: ok {sum(r['ok'] for r in recs)}/{len(recs)}", flush=True)
    summary(pd.read_csv(path), out)
