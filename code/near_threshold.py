"""Phase 2, experiment 3 (results/PREREGISTRATION_phase2.md): V1 vs baseline (IMM, REOBSERVE on) near the acceleration
threshold of the blind-time rule, a = 2 delta / T_b^2 = 0.0247 m/s^2 (fresh.py), and on static balls.

New random cases (generator seeds 4051-4053, never used before), run with seeds 3-5:
  40 turntables, a = v^2 / r. 20 with a log-uniform in [0.005, 0.0247] m/s^2 and 20 in [0.0247, 0.06], one per
     equal-log stratum. Radius 0.15-0.30 m, speed sqrt(a r). Centre 0.3-0.55 m from the base axis (8 sectors), circle
     within 0.2-0.85 m of it (as strat_turn).
  40 free rolling balls, a = 5/7 mu_r g, same strata. Start 0.3-0.7 m from the base axis (8 sectors), path >= 0.25 m
     from it, speed 0.1-0.3 m/s, >= 1 s in reach at the start speed (as strat_free).
  20 static balls, 0.3-0.7 m from the base axis, one per 18 deg sector: 10 free balls at rest (mu_r 0.002-0.02) and
     10 kinematic balls.
Each run also records its first robot-ball contact: time, controller state and robot body (why V1 fails on static
balls).

  python3 near_threshold.py --quick --workers 2     smoke test (one case per group x seed 3)
  python3 near_threshold.py                         100 cases x 2 methods x 3 seeds = 600 runs (~1.1 h), writes ../results/near_threshold/
Resume: run the same command again; cells (method x seed) already complete are skipped.
"""

import os
import multiprocessing as mp
import argparse
import numpy as np
import pandas as pd
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import fresh

A_LO, A_RULE, A_HI = 0.005, 2 * 0.010 / 0.9 ** 2, 0.06
METHODS = {"baseline": (None, "dbpf"), "V1": (dict(TV.HAND, gamma=0.0), "vis")}
TOUCH = {}                                # first robot-ball contact of the run in this worker


def stratum(k):
    """Bounds of the acceleration stratum of moving case k (0-39): stratum k % 20 of 20 equal-log parts of
    [A_LO, A_RULE] (k < 20) or [A_RULE, A_HI]."""
    lo, hi = (A_LO, A_RULE) if k < 20 else (A_RULE, A_HI)
    w = np.log(hi / lo) / 20
    return lo * np.exp(k % 20 * w), lo * np.exp((k % 20 + 1) * w)


def draw_a(rng, k):
    lo, hi = stratum(k)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def in_stratum(case, k):
    """The acceleration of the rounded case is still in its stratum."""
    lo, hi = stratum(k)
    return lo <= fresh.accel(case) < hi


def turn_cases(seed):
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(40):
        while True:
            a, d, ang = draw_a(rng, k), rng.uniform(0.3, 0.55), np.radians(45 * (k % 8 + rng.random()))
            rad, start, sign = rng.uniform(0.15, 0.30), rng.uniform(0, 360), int(rng.choice((-1, 1)))
            case = ("turn", *(round(float(v), 3) for v in (d * np.cos(ang), d * np.sin(ang), rad)),
                    round(float(np.sqrt(a * rad)), 4), round(float(start), 3), sign)
            if d + rad <= 0.85 and abs(d - rad) >= 0.2 and in_stratum(case, k):
                cases.append(case)
                break
    return cases


def roll_cases(seed):
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(40):
        while True:
            a, ang, r = draw_a(rng, k), np.radians(45 * (k % 8 + rng.random())), rng.uniform(0.3, 0.7)
            p = r * np.array([np.cos(ang), np.sin(ang)])
            u = TV._direction(rng, p)
            c = tuple(round(float(v), 3) for v in (rng.uniform(0.1, 0.3), *p)) + ((round(float(u[0]), 3), round(float(u[1]), 3)),)
            case = ("free", *c, round(7 * a / (5 * 9.81), 6), None)
            if TV.reach_times(c)[1] >= 1.0 and in_stratum(case, k):
                cases.append(case)
                break
    return cases


def static_cases(seed):
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(20):
        ang, r = np.radians(18 * (k + rng.random())), rng.uniform(0.3, 0.7)
        x, y = (round(float(v), 3) for v in r * np.array([np.cos(ang), np.sin(ang)]))
        mu = round(float(rng.uniform(0.002, 0.02)), 4)
        cases.append(("free", 0.0, x, y, (1.0, 0.0), mu, None) if k % 2 == 0 else ("line", 0.0, x, y, (1.0, 0.0)))
    return cases


CASES = turn_cases(4051) + roll_cases(4052) + static_cases(4053)


def group(case):
    return "static" if case[0] != "turn" and case[1] == 0 else {"turn": "turntable", "free": "rolling"}[case[0]]


def init(verbose):
    """tune_vis.init_worker, and the simulation also records the first robot-ball contact of each run in TOUCH."""
    TV.init_worker(verbose)
    sim = TV.run_grasp.GraspSim
    log = sim._log_contacts

    def _log_contacts(self):
        n = self.log["ball_finger"] + self.log["ball_other"]
        log(self)
        if not TOUCH and self.log["ball_finger"] + self.log["ball_other"] > n:
            c = next(c for c in self.d.contact[:self.d.ncon]
                     if self.ball_geom in (c.geom1, c.geom2) and (self.robot_geom[c.geom1] or self.robot_geom[c.geom2]))
            TOUCH.update(touch_t=round(float(self.d.time), 3), touch_state=self.phase,
                         touch_body=self.m.body(self._ball_partner(c)).name)
    sim._log_contacts = _log_contacts


def run_cell(task):
    m, case, seed = task
    params, approach = METHODS[m]
    TV.KF, TV.XRAY = "imm", None
    TOUCH.clear()
    rec = TV.run_one((params, case, seed, approach, {}))
    return dict(rec, method=m, group=group(case), a=round(fresh.accel(case), 6), touch_t=TOUCH.get("touch_t", np.nan),
                touch_state=TOUCH.get("touch_state", ""), touch_body=TOUCH.get("touch_body", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test, writes near_threshold_quick/")
    ap.add_argument("--out", help="output folder instead of the default")
    a = ap.parse_args()
    out, cases, seeds = ("near_threshold_quick", CASES[::40], (3,)) if a.quick else ("../results/near_threshold", CASES, (3, 4, 5))
    out = a.out or out
    os.makedirs(out, exist_ok=True)
    path = f"{out}/near_threshold.csv"
    done = pd.read_csv(path).groupby(["method", "seed"]).size() if os.path.exists(path) else pd.Series(dtype=int)
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(a.quick,)) as pool:
        for cell in [(m, s) for s in seeds for m in METHODS]:
            if done.get(cell, 0) == len(cases):
                print(f"{cell[0]} seed {cell[1]} already done", flush=True)
                continue
            recs = list(pool.imap_unordered(run_cell, [(cell[0], c, cell[1]) for c in cases]))
            TV.append_csv(path, ["method", "group", "a", "seed", "case"] + TV.REC + ["touch_t", "touch_state", "touch_body"], recs)
            print(f"{cell[0]} seed {cell[1]}: ok {sum(r['ok'] for r in recs)}/{len(recs)}, first attempt "
                  f"{sum(r['ok'] and not r['retries'] for r in recs)}", flush=True)
