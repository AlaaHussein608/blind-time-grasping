"""Controlled blind-time sweep (research plan, rule check). The occlusion is replaced by a see-through camera that sees
the ball until the TCP comes within h of the ball height, then nothing: h sets the blind time T_b while the controller
(baseline DBPF approach, REOBSERVE on), the camera noise, latency and frame loss stay the same. Prediction from rule.py
(natural occlusion): success holds while the estimate error at the trigger stays under 10 mm, which the CV filter
crosses at T_b ~ 0.45 s and the IMM filter at ~ 1.0 s (prediction as stated before the run). summary.txt gives the
measured limits two ways: medians per height h, interpolated, and the error-growth fit over all runs with its 95% CI
(rule_model.py), which is the estimator of results/paper_numbers.txt.

  python3 sweep.py --quick --workers 2     smoke test (3 cases x seed 3, two heights), writes sweep_quick/
  python3 sweep.py                         full run (CV, IMM x 6 heights x the 37 paper cases x seeds 3-5), writes sweep/
  python3 sweep.py --summary ../results/sweep    only rewrite summary.txt from the sweep.csv in that folder (no simulation)
Resume: run the same command again; cells already complete in sweep.csv are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import rule_model as RM

H = (0.0, 0.03, 0.06, 0.10, 0.15, 0.25)  # blind below this TCP height above the ball [m]
DELTA = 0.010


def run_sweep(task):
    (kf, h), case, seed = task
    TV.KF, TV.XRAY = kf, h
    return dict(TV.run_one((None, case, seed, "dbpf", {})), kf=kf, h=h)


def summary(D, out):
    mm = lambda x: f"{1e3 * x:5.1f}"
    lines = [f"blind-time sweep: see-through camera blind below TCP height h, baseline controller, seeds {sorted(int(s) for s in D.seed.unique())}", ""]
    for kf, g in D.groupby("kf", sort=False):
        lines.append(f"{kf.upper()} filter")
        for h, c in g.groupby("h"):
            n, ok = len(c), int(c.ok.sum())
            lo, hi = TV.wilson(ok, n)
            e = c.e_trig.dropna()
            lines.append(f"  h {h:.2f} m   ok {ok}/{n} ({100 * ok / n:.0f}%, CI {100 * lo:.0f}-{100 * hi:.0f}%)   median blind "
                         f"{c.blind.median():.2f} s   e_trig median {mm(e.median())} mm, <= delta in {(e <= DELTA).mean():.0%}"
                         f"   friction {int(c[c.case.str.startswith('free')].ok.sum())}/{int(c.case.str.startswith('free').sum())}"
                         f"   turntable {int(c[c.case.str.startswith('turn')].ok.sum())}/{int(c.case.str.startswith('turn').sum())}")
        m = g.groupby("h").agg(T=("blind", "median"), e=("e_trig", "median")).sort_values("T")
        over = np.flatnonzero(m.e.values > DELTA)
        if len(over) and over[0] > 0:
            i = over[0]
            t = np.interp(DELTA, m.e.values[i - 1:i + 1], m["T"].values[i - 1:i + 1])
            lines.append(f"  median e_trig reaches {DELTA * 1e3:.0f} mm at T_b = {t:.2f} s (medians per height, interpolated)")
        t, lo, hi = RM.limit(g, DELTA * 1e3)
        lines.append(f"  median e_trig reaches {DELTA * 1e3:.0f} mm at T_b = {t:.2f} s, 95% CI {lo:.2f}-{hi:.2f} (error-growth fit "
                     f"over all runs, rule_model.py, as results/paper_numbers.txt)")
        lines.append("")
    text = "\n".join(lines)
    with open(f"{out}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes sweep_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/sweep.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/sweep.csv"), a.summary)
        raise SystemExit
    out, cases, seeds, hs = ("sweep_quick", TV.HELD_CASES[:2] + TV.HELD_CASES[28:29], (3,), (0.0, 0.15)) if a.quick else \
        ("sweep", TV.HELD_CASES, (3, 4, 5), H)
    os.makedirs(out, exist_ok=True)
    path = f"{out}/sweep.csv"
    done = pd.read_csv(path).groupby(["kf", "h"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cell in [(kf, h) for kf in ("cv", "imm") for h in hs]:
            if done.get(cell, 0) == len(cases) * len(seeds):
                print(f"{cell[0]} h {cell[1]:.2f} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_sweep, [(cell, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["kf", "h", "seed", "case"] + TV.REC, recs)
            print(f"{cell[0]} h {cell[1]:.2f}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, median blind "
                  f"{np.nanmedian([r['blind'] for r in recs]):.2f} s", flush=True)
    summary(pd.read_csv(path), out)
