"""Blind-time rule (research plan, contribution 4): does the error growth e(T_b) = e_p0 + sigma_v T_b + 1/2 sigma_a T_b^2
explain the ablation (visibility cost helps only with the IMM filter)? And the perception upper bound (oracle) on the same
runs. The error growth and the blind-time limits are estimated by rule_model.py (one estimator, with bootstrap CIs).

Configurations, REOBSERVE on, the 37 paper cases x seeds 3-7 as the final test:
  baseline / V1 with the CV filter, baseline / V1 with the IMM filter (these two repeat the final test), and the oracle
  (true ball position, velocity and acceleration instead of the camera, baseline controller).
Per run (tune_vis.run_one): blind time T_b, horizontal estimate error e_p0 / e_v0 when the last camera frame before the
grasp reaches the filter (start of the blind phase), and e_trig at the grasp trigger.

  python3 rule.py --quick --workers 2     smoke test (3 cases x seed 3), writes rule_quick/
  python3 rule.py                         full run (5 x 185 runs, about 1.5 h), writes rule/
  python3 rule.py --summary ../results/rule    only rewrite summary.txt from the rule.csv in that folder (no simulation)
Resume: run the same command again; configurations already complete in rule.csv are skipped.
"""

import os
import multiprocessing as mp
import argparse
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import rule_model as RM

V1 = dict(TV.HAND, gamma=0.0)
CONFIGS = {"baseline CV": ("cv", False), "V1 CV": ("cv", True), "baseline IMM": ("imm", False), "V1 IMM": ("imm", True),
           "oracle": ("oracle", False)}
DELTA = 0.010                             # finger tolerance delta [m] (plan: 80 mm opening, 60 mm ball)


def run_rule(task):
    cfg, case, seed = task
    kf, vis = CONFIGS[cfg]
    TV.KF = kf
    return dict(TV.run_one((V1 if vis else None, case, seed, "vis" if vis else "dbpf", {})), config=cfg)


def summary(D, out):
    mm = lambda x: f"{1e3 * x:5.1f}"
    lines = [f"blind-time rule: the 37 paper cases x seeds {sorted(int(s) for s in D.seed.unique())}, delta = {DELTA * 1e3:.0f} mm", ""]
    for c in CONFIGS:
        g = D[D.config == c]
        n, ok = len(g), int(g.ok.sum())
        lo, hi = TV.wilson(ok, n)
        lines.append(f"{c:13s} ok {ok}/{n} ({100 * ok / n:.1f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)   friction "
                     f"{int(g[g.case.str.startswith('free')].ok.sum())}/{int(g.case.str.startswith('free').sum())}   turntable "
                     f"{int(g[g.case.str.startswith('turn')].ok.sum())}/{int(g.case.str.startswith('turn').sum())}")
        if c == "oracle":
            lines.append(f"              estimate error at the trigger: median {mm(g.e_trig.median())} mm")
            continue
        h = g[g.e_trig.notna()]
        small, ok1 = h.e_trig <= DELTA, RM.first_attempt(h)
        lines += [f"              median: blind {g.blind.median():.2f} s   start of the blind phase e_p0 {mm(g.e_p0.median())} mm,"
                  f" e_v0 {mm(g.e_v0.median())} mm/s   at the trigger e_trig {mm(g.e_trig.median())} mm",
                  f"              e_trig <= delta in {int(small.sum())}/{len(h)} grasps: ok {h[small].ok.mean():.0%} (first attempt "
                  f"{ok1[small].mean():.0%})   e_trig > delta: ok {h[~small].ok.mean():.0%} (first attempt {ok1[~small].mean():.0%})"]
    lines += ["", "error growth per filter (baseline and V1 pooled, runs with a trigger): e_trig is log-normal around the median",
              "m(T_b) = e_p0 + sigma_v T_b + 1/2 sigma_a T_b^2, e_p0 the measured median error at the start of the blind phase",
              "(rule_model.py); blind-time limit: m(T_b) = delta; 95% CI: bootstrap over the cases (2000 resamples)"]
    for kf in ("CV", "IMM"):
        g = D[D.config.str.endswith(kf)]
        f = RM.growth(g)
        t, lo, hi = RM.limit(g, DELTA * 1e3)
        lines.append(f"  {kf:3s}  e_p0 {f['e0']:4.1f} mm   sigma_v {f['v']:5.1f} mm/s   sigma_a {f['a']:5.1f} mm/s^2   spread (sd of log e) "
                     f"{f['s']:.2f}   median error reaches delta at T_b = {t:.2f} s (95% CI {lo:.2f}-{hi:.2f}), {f['n']} runs")
    o = D[D.config == "oracle"].set_index(["case", "seed"]).ok
    lines += ["", "failures the oracle also has (not a perception problem):"]
    for c in ("baseline IMM", "V1 IMM"):
        f = D[(D.config == c) & (D.ok == 0)].set_index(["case", "seed"]).ok
        lines.append(f"  {c:13s} {len(f)} failures, oracle fails {int((o.reindex(f.index) == 0).sum())} of them")
    ref = os.path.join(os.path.dirname(os.path.abspath(out)), "tuning_test", "test.csv")   # next to the output folder
    if os.path.exists(ref) and len(D.seed.unique()) == 5:
        T = pd.read_csv(ref)
        lines.append("")
        for c, old in (("baseline IMM", "baseline (DBPF)"), ("V1 IMM", "V1 (collision spheres, no selector term)")):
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
    ap.add_argument("--quick", action="store_true", help="smoke test, writes rule_quick/")
    ap.add_argument("--summary", metavar="DIR", help="only rewrite DIR/summary.txt from DIR/rule.csv (no simulation)")
    a = ap.parse_args()
    if a.summary:
        summary(pd.read_csv(f"{a.summary}/rule.csv"), a.summary)
        raise SystemExit
    out, cases, seeds = ("rule_quick", TV.HELD_CASES[:2] + TV.HELD_CASES[28:29], (3,)) if a.quick else ("rule", TV.HELD_CASES, (3, 4, 5, 6, 7))
    os.makedirs(out, exist_ok=True)
    path = f"{out}/rule.csv"
    done = pd.read_csv(path).config.value_counts() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        for cfg in CONFIGS:
            if done.get(cfg, 0) == len(cases) * len(seeds):
                print(f"{cfg} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_rule, [(cfg, c, s) for s in seeds for c in cases]))
            TV.append_csv(path, ["config", "seed", "case"] + TV.REC, recs)
            print(f"{cfg}: ok {sum(r['ok'] for r in recs)}/{len(recs)}", flush=True)
    summary(pd.read_csv(path), out)
