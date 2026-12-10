"""Phase 3 test (results/PREREGISTRATION_phase3.md, section 4): the VMC-like baseline, IMM, with the parameters the
selection chose (../results/tuning_vmc/best_params.json), on
  the 37 paper cases (tune_vis.HELD_CASES) x seeds 3-7, with final.py's run function and settings, and
  the 136 fresh cases (fresh.py) x seeds 3-4, with fresh.py's run function and settings.
Each run also records its first robot-ball contact (time, controller state, robot body), as near_threshold.py does.

  python3 vmc_test.py --quick --workers 2 --out DIR    smoke test: one paper and one fresh case, seed 3, FIRST_VMC
  python3 vmc_test.py                                  457 runs (~0.8 h with 4 workers), writes ../results/vmc/vmc.csv
Resume: run the same command again; cells (set x seed) already complete are skipped.
"""

import os
import multiprocessing as mp
import argparse
import json
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import final
import fresh
import near_threshold as NT

METHOD = "VMC-like"
SETS = {"paper": (TV.HELD_CASES, (3, 4, 5, 6, 7)), "fresh": (fresh.CASES, (3, 4))}


def run_cell(task):
    """One run with the run function of final.py (paper cases) or fresh.py (fresh cases)."""
    s, case, seed, params = task
    NT.TOUCH.clear()
    if s == "paper":
        final.METHODS[METHOD] = (params, "vmc", "imm", None)
        rec = final.run_final((METHOD, case, seed))
    else:
        fresh.METHODS[METHOD] = (params, "vmc")
        rec = fresh.run_fresh((METHOD, case, seed))
    return dict(rec, set=s, touch_t=NT.TOUCH.get("touch_t", np.nan), touch_state=NT.TOUCH.get("touch_state", ""),
                touch_body=NT.TOUCH.get("touch_body", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test with the first-trial parameters, writes vmc_quick/")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    if a.quick:
        params, out, sets = TV.FIRST_VMC, "vmc_quick", {"paper": ([TV.HELD_CASES[30]], (3,)), "fresh": ([fresh.CASES[110]], (3,))}
    else:
        params, out, sets = json.load(open("../results/tuning_vmc/best_params.json"))["params"], "../results/vmc", SETS
    out = a.out or out
    os.makedirs(out, exist_ok=True)
    path = f"{out}/vmc.csv"
    done = pd.read_csv(path).groupby(["set", "seed"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    print("parameters:", params, flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=NT.init, initargs=(a.quick,)) as pool:
        for name, (cases, seeds) in sets.items():
            for seed in seeds:
                if done.get((name, seed), 0) == len(cases):
                    print(f"{name} seed {seed} already done", flush=True)
                    continue
                recs = list(pool.imap_unordered(run_cell, [(name, c, seed, params) for c in cases]))
                TV.append_csv(path, ["set", "method", "a", "seed", "case"] + TV.REC + ["touch_t", "touch_state", "touch_body"],
                              recs)
                print(f"{name} seed {seed}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                      f"{sum(r['ok'] and not r['retries'] for r in recs)}", flush=True)
