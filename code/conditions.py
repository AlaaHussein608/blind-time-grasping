"""Phase 2, experiments 4a and 5 (results/PREREGISTRATION_phase2.md).

Baseline IMM and V1 IMM (REOBSERVE on) on the 37 paper cases x seeds 3-7, under one changed condition at a time. The
nominal reference is rule/rule.csv ('baseline IMM', 'V1 IMM'), with the same cases and seeds.

  refresh     the target is refreshed every 20 ms control tick (core.T_SELECT = T_CTRL; nominal 1/30 s,
              i.e. 25 Hz)                                                    -> ../results/refresh/
  calib       camera calibration error vision.draw_calib(rng(seed)). The run seed is the --calib-seed of
              run_grasp.py, so both methods see the same error              -> ../results/sensitivity/
  latency     camera latency 0.08 s (nominal 0.04)                          -> ../results/sensitivity/
  fps15       camera 15 Hz (nominal 30)                                     -> ../results/sensitivity/
  height2.5   camera 2.5 m above the floor (nominal 3 m): vision.CAM_H, the model's overhead camera and
              core.CAM                                                      -> ../results/sensitivity/
Each condition gets its own pool of new workers, so everything else is nominal.

  python3 conditions.py --quick --workers 2 refresh calib latency fps15 height2.5    smoke test (2 cases x seed 3)
  python3 conditions.py refresh                               experiment 4a: 2 methods x 185 = 370 runs (~0.5 h)
  python3 conditions.py calib latency fps15 height2.5         experiment 5: 4 x 370 = 1480 runs (~2.1 h)
Resume: run the same command again; cells (condition x method) already complete are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

CONDITIONS = ("refresh", "calib", "latency", "fps15", "height2.5")
METHODS = {"baseline IMM": (None, "dbpf"), "V1 IMM": (dict(TV.HAND, gamma=0.0), "vis")}


def run_cell(task):
    (cond, m), case, seed = task
    params, approach = METHODS[m]
    C, V = TV.core, TV.run_grasp.vision
    TV.KF, TV.XRAY = "imm", None
    if cond == "refresh":
        C.T_SELECT = C.T_CTRL
    elif cond == "calib":
        TV.RUN_KW = dict(calib=V.draw_calib(np.random.default_rng(seed)))
    elif cond == "latency":
        V.LATENCY, TV.RUN_KW = 0.08, dict(latency=0.08)
    elif cond == "fps15":
        V.FPS = 15
    elif cond == "height2.5":
        V.CAM_H = C.MODEL.cam_pos[C.MODEL.camera("overhead").id, 2] = C.CAM[2] = 2.5
    return dict(TV.run_one((params, case, seed, approach, {})), condition=cond, method=m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("conditions", nargs="+", choices=CONDITIONS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes conditions_quick/")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    cases, seeds = (TV.HELD_CASES[:2], (3,)) if a.quick else (TV.HELD_CASES, (3, 4, 5, 6, 7))
    for cond in a.conditions:
        name = "refresh" if cond == "refresh" else "sensitivity"
        out = a.out or ("conditions_quick" if a.quick else f"../results/{name}")
        os.makedirs(out, exist_ok=True)
        path = f"{out}/{name}.csv"
        done = pd.read_csv(path).groupby(["condition", "method"]).size() if os.path.exists(path) else pd.Series(dtype=int)
        with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
            for m in METHODS:
                if done.get((cond, m), 0) == len(cases) * len(seeds):
                    print(f"{cond} {m} already done", flush=True)
                    continue
                recs = list(pool.imap_unordered(run_cell, [((cond, m), c, s) for s in seeds for c in cases]))
                TV.append_csv(path, ["condition", "method", "seed", "case"] + TV.REC, recs)
                print(f"{cond} {m}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                      f"{sum(r['ok'] and not r['retries'] for r in recs)}, median blind {np.nanmedian([r['blind'] for r in recs]):.2f} s",
                      flush=True)
