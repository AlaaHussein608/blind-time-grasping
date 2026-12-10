"""Phase 2, experiment 2 (results/PREREGISTRATION_phase2.md): mechanism 2x2 with the V1 cost on, REOBSERVE on, on the
37 paper cases x seeds 3-7.

  F  the camera filter whose estimate the controller uses: trigger, grasp pose and start of the MPPI target. It sets
     the estimate at the start of the blind phase (e_p0, e_v0) as well as the forecast during it.
  M  the motion model of the MPPI target over its horizon (run_grasp.TARGET): "cv" straight line, "imm" with the IMM's
     acceleration and stop rule. With F = CV, an IMM runs on the same frames and only its acceleration is used.

The cells F = M already exist: ablation 'V - R' and 'V I R' (= rule.csv 'V1 CV' and 'V1 IMM'). This script runs the
other two.

  python3 mechanism.py --quick --workers 2     smoke test (2 cases x seed 3)
  python3 mechanism.py                         2 cells x 37 cases x 5 seeds = 370 runs (~0.6 h), writes ../results/mechanism/
Resume: run the same command again; cells already complete are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

V1 = dict(TV.HAND, gamma=0.0)
CELLS = {"F CV, M IMM": ("cv", "imm"), "F IMM, M CV": ("imm", "cv")}     # (camera filter, MPPI target model)


def run_cell(task):
    cell, case, seed = task
    TV.KF, TV.run_grasp.TARGET = CELLS[cell]
    return dict(TV.run_one((V1, case, seed, "vis", {})), cell=cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes mechanism_quick/")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    out, cases, seeds = ("mechanism_quick", TV.HELD_CASES[:2], (3,)) if a.quick else ("../results/mechanism", TV.HELD_CASES, (3, 4, 5, 6, 7))
    out = a.out or out
    os.makedirs(out, exist_ok=True)
    path = f"{out}/mechanism.csv"
    done = pd.read_csv(path).cell.value_counts() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cell in CELLS:
            if done.get(cell, 0) == len(cases) * len(seeds):
                print(f"{cell} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_cell, [(cell, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["cell", "seed", "case"] + TV.REC, recs)
            print(f"{cell}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                  f"{sum(r['ok'] and not r['retries'] for r in recs)}, median blind {np.nanmedian([r['blind'] for r in recs]):.2f} s",
                  flush=True)
