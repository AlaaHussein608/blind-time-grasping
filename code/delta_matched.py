"""Phase 2, experiments 1 and 4b (results/PREREGISTRATION_phase2.md).

The finger-tolerance test of delta.py, with the controller's finger model matched to the commanded opening
(core.FINGER = opening / 2; delta.py left it at 40 mm). Openings 70, 75 and 85 mm give
delta = (opening - 60 mm) / 2 = 5, 7.5 and 12.5 mm.

Same design as delta.py: baseline (DBPF) controller, REOBSERVE on, see-through camera blind below TCP height h, CV and
IMM, the 37 paper cases x seeds 3-5. The 80 mm reference is sweep/sweep.csv; its finger model is already 40 mm.

85 mm is a simulated hand widened beyond the Franka Hand's 80 mm: the model's finger joint range (0-0.04 m) and gripper
command range (0-255) are widened. Only the tolerance changes: finger geometry, gripper force and controller are those
of the other openings. The fingers travel further when closing, as they do at any opening.

--refresh (experiment 4b): the target is refreshed every 20 ms control tick (core.T_SELECT = T_CTRL); 70 mm, IMM only.

  python3 delta_matched.py --quick --workers 2     smoke test (2 cases x seed 3, h 0, 70 and 85 mm, IMM)
  python3 delta_matched.py                         experiment 1: 3 openings x 2 filters x 5 heights x 37 cases x 3 seeds
                                                   = 3330 runs (~3.3 h), writes ../results/delta_matched/
  python3 delta_matched.py --refresh               experiment 4b: 70 mm, IMM, 555 runs (~0.5 h), writes ../results/refresh_delta/
Resume: run the same command again; cells already complete are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import delta

OPENINGS = (70, 75, 85)                   # [mm]; 80 mm: sweep/sweep.csv


def run_cell(task):
    (opening, kf, h, refresh), case, seed = task
    C, f = TV.core, opening / 2000                                  # f: opening per finger [m]
    TV.KF, TV.XRAY, C.FINGER, C.GRIPPER_OPEN = kf, h, f, 255.0 * f / 0.04
    if refresh:
        C.T_SELECT = C.T_CTRL
    m = C.MODEL                                                     # 85 mm: beyond the Franka Hand (0-0.04 m, 0-255)
    m.jnt_range[[m.joint("finger_joint1").id, m.joint("finger_joint2").id]] = [0.0, max(f, 0.04)]
    m.actuator_ctrlrange[m.actuator("actuator8").id] = [0.0, max(C.GRIPPER_OPEN, 255.0)]
    return dict(TV.run_one((None, case, seed, "dbpf", {})), opening=opening, kf=kf, h=h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes delta_matched_quick/")
    ap.add_argument("--refresh", action="store_true", help="experiment 4b: target refreshed every tick, 70 mm, IMM")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    if a.quick:
        out, cases, seeds, cells = "delta_matched_quick", TV.HELD_CASES[:2], (3,), [(o, "imm", 0.0, a.refresh) for o in (70, 85)]
    elif a.refresh:
        out, cases, seeds, cells = "../results/refresh_delta", TV.HELD_CASES, (3, 4, 5), [(70, "imm", h, True) for h in delta.H]
    else:
        out, cases, seeds = "../results/delta_matched", TV.HELD_CASES, (3, 4, 5)
        cells = [(o, kf, h, False) for o in OPENINGS for kf in ("cv", "imm") for h in delta.H]
    out = a.out or out
    os.makedirs(out, exist_ok=True)
    path = f"{out}/delta_matched.csv"
    done = pd.read_csv(path).groupby(["opening", "kf", "h"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cell in cells:
            name = f"{cell[0]} mm {cell[1]} h {cell[2]:.2f}"
            if done.get(cell[:3], 0) == len(cases) * len(seeds):
                print(f"{name} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_cell, [(cell, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["opening", "kf", "h", "seed", "case"] + TV.REC, recs)
            print(f"{name}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                  f"{sum(r['ok'] and not r['retries'] for r in recs)}, median blind {np.nanmedian([r['blind'] for r in recs]):.2f} s",
                  flush=True)
