"""Phase 2, experiment 6 (results/PREREGISTRATION_phase2.md): rerun of the 166 near never-blind rows of final/final.csv
recorded before the blind-time fix (method never-blind, blind < 0.04 s).

Same case, seed and settings (final.run_final: baseline DBPF, IMM, REOBSERVE on, see-through camera blind only below
TCP height 0). The fix changed only what is recorded (blind, e_p0, e_v0); the analysis compares every other column with
the original row.

  python3 neverblind_rerun.py --quick --workers 2     smoke test (the first 2 rows)
  python3 neverblind_rerun.py                         166 runs (~0.1 h), writes ../results/neverblind_rerun/
Resume: run the same command again (the CSV is written once, when all runs are done).
"""

import os
import multiprocessing as mp
import argparse
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import final as FN
from identity_check import label

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes neverblind_rerun_quick/")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    F = pd.read_csv("../results/final/final.csv")
    rows = F[(F.method == "never-blind") & (F.blind < 0.04)]
    cases = {label(c): c for c in FN.CASES}
    tasks = [("never-blind", cases[r.case], int(r.seed)) for r in rows.itertuples()][:2 if a.quick else None]
    out = a.out or ("neverblind_rerun_quick" if a.quick else "../results/neverblind_rerun")
    os.makedirs(out, exist_ok=True)
    path = f"{out}/neverblind_rerun.csv"
    if os.path.exists(path):
        print(f"{path} already done", flush=True)
        raise SystemExit
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        recs = list(pool.imap_unordered(FN.run_final, tasks))
    TV.append_csv(path, ["method", "seed", "case"] + TV.REC, recs)
    print(f"never-blind rerun: {len(recs)} runs, ok {sum(r['ok'] for r in recs)}, blind < 0.04 s: "
          f"{sum(r['blind'] < 0.04 for r in recs)}", flush=True)
