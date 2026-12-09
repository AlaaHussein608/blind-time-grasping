"""Ablation of the three blind-phase methods (research plan: "each of the three methods on and off, 8 configurations"):
  V  visibility cost in MPPI (V1: approach "vis", hand-picked W_VIS 50, m 0.01, h_in 0.06, h_out 0.12)  off: DBPF approach
  I  IMM filter (constant velocity + CTRA)                                                                off: CV Kalman filter
  R  REOBSERVE after a missed grasp (up 0.15 m and aside until 3 new camera frames)                      off: straight back to TRACK
Same protocol as the final test (tune_vis.py --test): the 37 paper cases x new seeds 3-7, ok = grasped and lifted with no
unwanted contact up to the lift, current MPPI weights. "- I R" is the baseline and "V I R" is V1 of the final test:
both must reproduce tuning_test/test.csv run for run (checked in the summary).

  python3 ablate.py --quick --workers 2     smoke test (3 cases x seed 3, about 5 min), writes ablation_quick/
  python3 ablate.py                         full run (8 x 185 runs, about 2 h), writes ablation/
  python3 ablate.py --summary ../results/ablation    only rewrite summary.txt from the ablation.csv in that folder (no simulation)
Resume: run the same command again; configurations already complete in ablation.csv are skipped.
Saved in ablation/: ablation.csv (one row per run) and summary.txt.
"""

import os
import multiprocessing as mp
import argparse
import itertools
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

V1 = dict(TV.HAND, gamma=0.0)
CONFIGS = [(v, i, r) for v, i, r in itertools.product((False, True), repeat=3)]
FACTORS = (("V", "visibility cost"), ("I", "IMM filter (off: CV)"), ("R", "REOBSERVE"))


def name(cfg):
    return " ".join(f if on else "-" for (f, _), on in zip(FACTORS, cfg))


def run_ab(task):
    (v, i, r), case, seed = task
    TV.KF, TV.run_grasp.REOBS = ("imm" if i else "cv"), r
    rec = TV.run_one((V1 if v else None, case, seed, "vis" if v else "dbpf", {}))
    return dict(rec, config=name((v, i, r)))


def summary(D, out):
    R = {c: {(x.case, x.seed): x._asdict() for x in g.itertuples()} for c, g in D.groupby("config")}
    base, full = name((False, True, True)), name((True, True, True))
    lines = [f"ablation: the 37 paper cases x seeds {sorted(int(s) for s in D.seed.unique())}; V visibility cost, I IMM (- = CV), R REOBSERVE",
             f"'{base}' = baseline of the final test, '{full}' = V1", ""]
    for c in [name(cfg) for cfg in CONFIGS]:
        g = D[D.config == c]
        n, ok = len(g), int(g.ok.sum())
        lo, hi = TV.wilson(ok, n)
        fr, tu = g[g.case.str.startswith("free")], g[g.case.str.startswith("turn")]
        bump = ((g.ball_before_trigger > 0) | (g.ball_other > 0)).sum()
        lines += [f"{c}   ok {ok}/{n} ({100 * ok / n:.1f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)   lifted {int(g.success.sum())}"
                  f"   friction {int(fr.ok.sum())}/{len(fr)}   turntable {int(tu.ok.sum())}/{len(tu)}",
                  f"        no grasp {int(g.blind.isna().sum())}   bumped {bump}   median blind {g.blind.median():.2f} s"
                  f"   mean retries {g.retries.mean():.2f}   errors {int((g.error.fillna('') != '').sum())}"]
        for ref in (base, full):
            if ref != c:
                n01, n10, p = TV.mcnemar(R[ref], R[c])
                lines.append(f"        vs {ref}: fixed {n01}, broke {n10}, McNemar p = {p:.2g}")
    lines += ["", "main effects: each factor on vs off, paired over the 4 settings of the other two factors"]
    for k, (f, label) in enumerate(FACTORS):
        on, off = {}, {}
        for cfg in CONFIGS:
            if cfg[k]:
                other = cfg[:k] + cfg[k + 1:]
                for key, rec in R[name(cfg)].items():
                    on[other + key] = rec
                cfg_off = cfg[:k] + (False,) + cfg[k + 1:]
                for key, rec in R[name(cfg_off)].items():
                    off[other + key] = rec
        n01, n10, p = TV.mcnemar(off, on)
        lines.append(f"  {f} {label:22s} ok on {sum(r['ok'] for r in on.values())} vs off {sum(r['ok'] for r in off.values())}"
                     f" of {len(on)}   fixed {n01}, broke {n10}, McNemar p = {p:.2g}")
    ref = os.path.join(os.path.dirname(os.path.abspath(out)), "tuning_test", "test.csv")   # next to out/
    if os.path.exists(ref) and len(D.seed.unique()) == 5:
        T = pd.read_csv(ref)
        lines.append("")
        for c, old in ((base, "baseline (DBPF)"), (full, "V1 (collision spheres, no selector term)")):
            a = T[T.candidate == old].set_index(["case", "seed"]).ok
            b = D[D.config == c].set_index(["case", "seed"]).ok
            lines.append(f"consistency: '{c}' vs the final test '{old}': {int((a == b.reindex(a.index)).sum())}/{len(a)} runs identical")
    text = "\n".join(lines)
    with open(f"{out}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes ablation_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/ablation.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/ablation.csv"), a.summary)
        raise SystemExit
    out, cases, seeds = ("ablation_quick", TV.HELD_CASES[:3], (3,)) if a.quick else ("ablation", TV.HELD_CASES, (3, 4, 5, 6, 7))
    os.makedirs(out, exist_ok=True)
    path = f"{out}/ablation.csv"
    done = pd.read_csv(path).config.value_counts() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cfg in CONFIGS:
            if done.get(name(cfg), 0) == len(cases) * len(seeds):
                print(f"{name(cfg)} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_ab, [(cfg, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["config", "seed", "case"] + TV.REC, recs)
            print(f"{name(cfg)}: ok {sum(r['ok'] for r in recs)}/{len(recs)}", flush=True)
    summary(pd.read_csv(path), out)
