"""Final comparison for the paper: the plan's four ball motions x five methods, seeds 3-7.

Ball motions (74 cases): constant speed incl. static (test_grasp.L, 28), varying speed (test_grasp.VARYING, 9),
rolling friction (the same 28 starts as free balls, 28) and turntable (9); the last two are the final test's 37 cases.
Methods, all with the IMM filter, REOBSERVE on and the current MPPI weights:
  baseline      DBPF approach
  V1            + visibility cost with the height gate (hand-picked W_VIS 50, m 0.01, h_in 0.06, h_out 0.12)
  VMC-style     + the same visibility cost always on (no height gate), as a line-of-sight constraint; printed as
                "ungated line-of-sight cost" (final.csv keeps the method value)
  never-blind   baseline with a camera that is never occluded: upper bound for any extra camera
  oracle        baseline with the true ball state: perception upper bound

  python3 final.py --quick --workers 2     smoke test (one case per motion, seed 3), writes final_quick/
  python3 final.py                         full run (5 x 74 x 5 = 1850 runs, about 3 h), writes final/
  python3 final.py --summary ../results/final    only rewrite summary.txt from the final.csv in that folder (no simulation)
Resume: run the same command again; methods already complete in final.csv are skipped.
"""

import os
import multiprocessing as mp
import argparse
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

V1 = dict(TV.HAND, gamma=0.0)
METHODS = {"baseline": (None, "dbpf", "imm", None), "V1": (V1, "vis", "imm", None),
           "VMC-style": (dict(V1, h_in=-1.0, dh=0.1), "vis", "imm", None),      # gate weight 1 at every height
           "never-blind": (None, "dbpf", "imm", 0.0), "oracle": (None, "dbpf", "oracle", None)}
CASES = ([("line", *c) for c in TV.test_grasp.L] + [("line", *c) for c in TV.test_grasp.VARYING] + TV.HELD_CASES)
MOTIONS = (("constant speed", lambda c: c.str.startswith("line_s") & ~c.str.startswith("line_svarying")),
           ("varying speed", lambda c: c.str.startswith("line_svarying")),
           ("rolling friction", lambda c: c.str.startswith("free")), ("turntable", lambda c: c.str.startswith("turn")))
LABEL = {"VMC-style": "ungated line-of-sight cost"}       # printed labels; final.csv keeps the method values


def label(m):
    return LABEL.get(m, m)


def run_final(task):
    m, case, seed = task
    params, approach, kf, xray = METHODS[m]
    TV.KF, TV.XRAY = kf, xray
    return dict(TV.run_one((params, case, seed, approach, {})), method=m)


def summary(D, out):
    R = {m: {(x.case, x.seed): x._asdict() for x in g.itertuples()} for m, g in D.groupby("method")}
    lines = [f"final comparison: {D.case.nunique()} cases x seeds {sorted(int(s) for s in D.seed.unique())}", "",
             f"{'':26s}" + "".join(f"{name:>18s}" for name, _ in MOTIONS) + f"{'all':>22s}"]
    for m in METHODS:
        g = D[D.method == m]
        cells = []
        for _, sel in MOTIONS:
            h = g[sel(g.case)]
            cells.append(f"{int(h.ok.sum()):>4d}/{len(h):<3d} ({100 * h.ok.mean():3.0f}%)" if len(h) else f"{'-':>15s}")
        lo, hi = TV.wilson(int(g.ok.sum()), len(g))
        lines.append(f"{label(m):26s}" + "".join(f"{c:>18s}" for c in cells) +
                     f"   {int(g.ok.sum())}/{len(g)} ({100 * g.ok.mean():.1f}%, CI {100 * lo:.0f}-{100 * hi:.0f}%)")
    lines.append("")
    for m in METHODS:
        g = D[D.method == m]
        bump = ((g.ball_before_trigger > 0) | (g.ball_other > 0)).sum()
        lines.append(f"{label(m):26s} median blind {g.blind.median():.2f} s   median e_trig {1e3 * g.e_trig.median():5.1f} mm   "
                     f"no grasp {int(g.t_grasp.isna().sum())}   bumped {bump}   errors {int((g.error.fillna('') != '').sum())}")
    lines += ["", "paired (McNemar), all cases:"]
    for a, b in (("V1", "baseline"), ("VMC-style", "baseline"), ("V1", "VMC-style"), ("never-blind", "V1"), ("oracle", "never-blind")):
        n01, n10, p = TV.mcnemar(R[b], R[a])
        lines.append(f"  {label(a)} vs {label(b)}: fixed {n01}, broke {n10}, p = {p:.2g}")
    ref = os.path.join(os.path.dirname(os.path.abspath(out)), "tuning_test", "test.csv")   # next to out/
    if os.path.exists(ref) and len(D.seed.unique()) == 5:
        T = pd.read_csv(ref)
        lines.append("")
        for m, old in (("baseline", "baseline (DBPF)"), ("V1", "V1 (collision spheres, no selector term)")):
            a = T[T.candidate == old].set_index(["case", "seed"]).ok
            b = D[D.method == m].set_index(["case", "seed"]).ok
            lines.append(f"consistency: '{m}' vs the final test '{old}' on its 37 cases: {int((a == b.reindex(a.index)).sum())}/{len(a)} runs identical")
    text = "\n".join(lines)
    with open(f"{out}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes final_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/final.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/final.csv"), a.summary)
        raise SystemExit
    out, cases, seeds = ("final_quick", [CASES[0], CASES[28], CASES[37], CASES[65]], (3,)) if a.quick else ("final", CASES, (3, 4, 5, 6, 7))
    os.makedirs(out, exist_ok=True)
    path = f"{out}/final.csv"
    done = pd.read_csv(path).method.value_counts() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for m in METHODS:
            if done.get(m, 0) == len(cases) * len(seeds):
                print(f"{label(m)} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_final, [(m, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["method", "seed", "case"] + TV.REC, recs)
            print(f"{label(m)}: ok {sum(r['ok'] for r in recs)}/{len(recs)}", flush=True)
    summary(pd.read_csv(path), out)
