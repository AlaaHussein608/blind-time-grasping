"""Prediction test of the blind-time rule: narrow the gripper opening from 80 to 70 mm, which halves the finger tolerance
delta = (opening - ball diameter) / 2 from 10 to 5 mm. Same controlled sweep as sweep.py (see-through camera blinded below
TCP height h, baseline controller, IMM and CV, the 37 paper cases x seeds 3-5); sweep/sweep.csv is the 80 mm reference.
Predictions stated before the run, from the 80 mm data:
  P1  the estimate error at the trigger at which success falls through 65% moves from about 10 mm (9.9 mm in
      sweep/sweep.csv) to about 5 mm.
  P2  where the median error is below 5 mm (IMM, T_b < ~0.7 s) success is about the same as at 80 mm; where it is
      between 5 and 10 mm (IMM ~0.7-0.9 s, CV ~0.25-0.5 s) success drops clearly below the 80 mm value.
  P3  the median error crosses 5 mm at T_b ~ 0.72 s (IMM) and ~ 0.24 s (CV): the error growth itself does not depend on
      the gripper, so these are the blind-time limits for delta = 5 mm.
summary.txt checks P3 with the estimator of the prediction (medians per height h, interpolated) and also gives the
error-growth fit over all runs with its 95% CI (rule_model.py), the estimator of results/paper_numbers.txt.

  python3 delta.py --quick --workers 2     smoke test (3 cases x seed 3, h 0), writes delta_quick/
  python3 delta.py                         full run (2 filters x 5 heights x 37 cases x 3 seeds = 1110 runs, ~1 h), writes delta/
  python3 delta.py --summary ../results/delta    only rewrite summary.txt from the delta.csv in that folder (no simulation)
Resume: run the same command again; cells already complete in delta.csv are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import rule_model as RM

H = (0.0, 0.03, 0.06, 0.10, 0.15)
OPEN = 255.0 * 0.035 / 0.040              # gripper command for 35 mm per finger: 70 mm opening (255 = 80 mm)
BINS = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20]


def run_delta(task):
    (kf, h), case, seed = task
    TV.KF, TV.XRAY, TV.core.GRIPPER_OPEN = kf, h, OPEN
    return dict(TV.run_one((None, case, seed, "dbpf", {})), kf=kf, h=h)


def crossing(D, level=0.65):
    """Estimate error [mm] at which success falls through `level` (linear between bin centres)."""
    b = D.groupby(pd.cut(D.e_trig * 1e3, BINS), observed=True).ok.mean()
    x = [(i.left + i.right) / 2 for i in b.index]
    k = int(np.argmax(b.values < level))
    return np.interp(level, [b.values[k], b.values[k - 1]], [x[k], x[k - 1]]) if k > 0 else np.nan


def summary(D, out):
    ref = "sweep/sweep.csv"
    path = os.path.join(os.path.dirname(os.path.abspath(out)), ref)          # next to out/
    R = pd.read_csv(path) if os.path.exists(path) else None
    if R is not None:
        R = R[R.h.isin(H) & R.seed.isin(D.seed.unique())]
    lines = [f"finger tolerance test: opening 70 mm (delta 5 mm) vs 80 mm (delta 10 mm, {ref}), seeds {sorted(int(s) for s in D.seed.unique())}", ""]
    for kf in ("cv", "imm"):
        lines.append(f"{kf.upper()} filter          70 mm              80 mm")
        for h in H:
            g = D[(D.kf == kf) & (D.h == h)]
            r = R[(R.kf == kf) & (R.h == h)] if R is not None else g.iloc[:0]
            if len(g):
                lines.append(f"  h {h:.2f} m  blind {g.blind.median():.2f} s  e_trig {1e3 * g.e_trig.median():4.1f} mm   ok "
                             f"{int(g.ok.sum()):3d}/{len(g)} ({100 * g.ok.mean():3.0f}%)" +
                             (f"   {int(r.ok.sum()):3d}/{len(r)} ({100 * r.ok.mean():3.0f}%)" if len(r) else ""))
        m = D[D.kf == kf].groupby("h").agg(T=("blind", "median"), e=("e_trig", "median")).sort_values("T")
        k = int(np.argmax(m.e.values > 0.005))
        if k > 0:
            lines.append(f"  P3: median error crosses 5 mm at T_b = {np.interp(0.005, m.e.values[k - 1:k + 1], m['T'].values[k - 1:k + 1]):.2f} s"
                         " (medians per height, interpolated)")
        t, lo, hi = RM.limit(D[D.kf == kf], 5.0)
        lines.append(f"      median error reaches 5 mm at T_b = {t:.2f} s, 95% CI {lo:.2f}-{hi:.2f} (error-growth fit over all runs, "
                     f"rule_model.py, as results/paper_numbers.txt)")
        lines.append("")
    lines.append("P1: success by estimate error at the trigger, all cells pooled")
    for name, X in (("70 mm", D), ("80 mm", R)):
        if X is not None:
            b = X.groupby(pd.cut(X.e_trig * 1e3, BINS), observed=True).ok.agg(["size", "mean"])
            lines.append(f"  {name}: " + "  ".join(f"{i.left:g}-{i.right:g} mm {100 * v['mean']:3.0f}% (n {int(v['size'])})" for i, v in b.iterrows()))
            lines.append(f"  {name}: success falls through 65% at e = {crossing(X):.1f} mm")
    text = "\n".join(lines)
    with open(f"{out}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes delta_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/delta.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/delta.csv"), a.summary)
        raise SystemExit
    out, cases, seeds, hs = ("delta_quick", TV.HELD_CASES[:2] + TV.HELD_CASES[28:29], (3,), (0.0,)) if a.quick else \
        ("delta", TV.HELD_CASES, (3, 4, 5), H)
    os.makedirs(out, exist_ok=True)
    path = f"{out}/delta.csv"
    done = pd.read_csv(path).groupby(["kf", "h"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cell in [(kf, h) for kf in ("cv", "imm") for h in hs]:
            if done.get(cell, 0) == len(cases) * len(seeds):
                print(f"{cell[0]} h {cell[1]:.2f} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_delta, [(cell, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["kf", "h", "seed", "case"] + TV.REC, recs)
            print(f"{cell[0]} h {cell[1]:.2f}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, median blind "
                  f"{np.nanmedian([r['blind'] for r in recs]):.2f} s", flush=True)
    summary(pd.read_csv(path), out)
