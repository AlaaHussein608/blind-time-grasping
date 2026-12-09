"""Controller timing and joint tracking (paper Section 3.1). No other result depends on this script.

Runs the six run_grasp.py examples of the README headless, with MPPI on 4 threads as in the calibration
(results/tuning_mppi/calibration.csv), and records on every control tick that runs MPPI (TRACK, APPROACH, GRASP,
REOBSERVE):
  solve_ms    MPPI solve time (K = 400, H = 30)
  tick_ms     controller compute of the tick: camera filter, target refresh (grasp pose, posture selector with IK),
              state transitions and MPPI; without Sim.advance (1 kHz physics and camera rendering), which a real
              system runs outside the controller
  refresh_ms  time of the target refresh, on the ticks that refresh the target (else empty)
  age_ms      age of the MPPI target: time since the last target refresh (T_SELECT = 1/30 s on 20 ms ticks: every
              second tick, i.e. 25 Hz)
  track_mm    distance between the TCP and the TCP of the committed command, i.e. where the arm should be now
and for every lift the planning time (IK goal, RRT-Connect, path simplification).

  python3 timing.py                     writes timing/ (ticks.csv, lifts.csv, summary.txt), about 2 min
  python3 timing.py --out DIR --reps N  writes DIR/ instead; N repetitions of the six runs (default 3)
Run it on an otherwise idle machine: timing depends on the CPU and on the load (on a laptop, single ticks of one
repetition can take twice as long), so the six runs are repeated and summary.txt gives every repetition; it also names
the CPU and the library versions. The simulation is in lockstep, so the measured times do not change the runs.
"""
import os
import sys
import time
import argparse
import platform

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = (  # the README examples: name, run_grasp.run arguments, seed
    ("rolling 0.4 m/s, baseline", dict(speed=0.4, x0=-0.15, y0=0.5, ball=("free", 0.01), kf="imm"), 0),
    ("rolling 0.4 m/s, V1", dict(speed=0.4, x0=-0.15, y0=0.5, ball=("free", 0.01), kf="imm", approach="vis"), 0),
    ("turntable 0.8 rad/s, baseline", dict(x0=0.45, y0=0.25, ball=("circle", 0.45, 0.0, 0.8), kf="imm"), 2),
    ("turntable 0.8 rad/s, V1", dict(x0=0.45, y0=0.25, ball=("circle", 0.45, 0.0, 0.8), kf="imm", approach="vis"), 2),
    ("constant 0.4 m/s, IMM", dict(speed=0.4, x0=0.5, y0=-0.9, n=(0, 1), kf="imm"), 0),
    ("constant 0.4 m/s, oracle", dict(speed=0.4, x0=0.5, y0=-0.9, n=(0, 1), kf="oracle"), 0),
)


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def q(x, p):
    return f"{np.percentile(x, p):.1f}" if len(x) else "-"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="timing", help="output folder (default timing/)")
    ap.add_argument("--reps", type=int, default=3, help="repetitions of the six runs (default 3)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.chdir(HERE)                                     # the MJCF and the network weights are loaded by relative path
    os.environ.setdefault("MUJOCO_GL", "egl")          # camera rendering (override: MUJOCO_GL=osmesa or glfw)
    import run_grasp as RG                             # imports fast_mppi first: 4 threads before numpy loads
    import core as C
    import numpy as np
    import pandas as pd
    import mujoco
    import numba

    MPPI_STATES = ("TRACK", "APPROACH", "GRASP", "REOBSERVE")
    W = dict(adv=0.0, refresh=None)
    rows, lifts = [], []
    run_name, rep = None, 0
    f_update, f_advance, f_step = C.Target.update, C.Sim.advance, RG.GraspController.step

    def update(self, t, *a, **k):
        t_last, w = self.t_last, time.perf_counter()
        r = f_update(self, t, *a, **k)
        if self.t_last != t_last:                      # refreshed on this call
            W["refresh"] = time.perf_counter() - w
        return r

    def advance(self, *a, **k):
        w = time.perf_counter()
        r = f_advance(self, *a, **k)
        W["adv"] = time.perf_counter() - w
        return r

    def step(self):
        t = self.sim.d.time
        track = np.nan
        if self.state in MPPI_STATES and self.tgt.q_star is not None:
            track = np.linalg.norm(self._tcp()[0] - self._tcp_at(self.c_prev[0]))
        n_solve, W["refresh"] = len(self.log["solve"]), None
        w = time.perf_counter()
        r = f_step(self)
        wall = time.perf_counter() - w
        if len(self.log["solve"]) > n_solve:          # MPPI ran on this tick
            rows.append(dict(rep=rep, run=run_name, t=round(t, 3), state=self.state, solve_ms=1e3 * self.log["solve"][-1],
                             tick_ms=1e3 * (wall - W["adv"]), refresh_ms=np.nan if W["refresh"] is None else 1e3 * W["refresh"],
                             age_ms=1e3 * (t - self.tgt.t_last), track_mm=1e3 * track))
        return r

    C.Target.update, C.Sim.advance, RG.GraspController.step = update, advance, step
    os.makedirs(out, exist_ok=True)
    runs = []
    for rep, (run_name, kw, seed) in ((r, c) for r in range(a.reps) for c in CASES):
        w0 = time.time()
        res, gc, sim = RG.run(duration=18.0, seed=seed, viewer=False, verbose=False, **kw)
        lg = sim.log
        clean = lg["self"] + lg["ground"] + lg["ball_other"] + lg["ball_before_trigger"] == 0
        for p in gc.plan_time:
            lifts.append(dict(rep=rep, run=run_name, ik_ms=1e3 * p.get("ik", 0.0), ompl_ms=1e3 * p.get("ompl", 0.0),
                              simplify_ms=1e3 * p.get("simplify", 0.0), n_wp=p.get("n_wp", 0)))
        runs.append((rep, f"  {run_name:31s} seed {seed}  success {bool(res['success'])}  no unwanted contact {clean}  retries "
                          f"{gc.retries}"))
        print(f"rep {rep} {runs[-1][1]}  ({time.time() - w0:.0f} s wall)", flush=True)
    K, H = gc.ctrl.K, gc.ctrl.H
    T, L = pd.DataFrame(rows), pd.DataFrame(lifts)
    L["total_ms"] = L.ik_ms + L.ompl_ms + L.simplify_ms
    T.round(3).to_csv(f"{out}/ticks.csv", index=False)
    L.round(2).to_csv(f"{out}/lifts.csv", index=False)

    s, k, tr, rf = T.solve_ms.values, T.tick_ms.values, T.track_mm.dropna().values, T.refresh_ms.dropna().values
    ages = T.age_ms.round().value_counts().sort_index()
    same = len({x for _, x in runs}) == len(CASES)
    t_refresh = 1e3 * C.T_CTRL * np.ceil(C.T_SELECT / C.T_CTRL - 1e-9)       # T_SELECT rounded up to whole ticks
    lines = [f"controller timing, {len(CASES)} README examples x {a.reps} repetitions, {len(T)} MPPI ticks",
             f"machine: {cpu_name()}, {os.cpu_count()} logical CPUs; Python {platform.python_version()}, NumPy {np.__version__}, "
             f"numba {numba.__version__}, MuJoCo {mujoco.__version__}; MPPI K = {K}, H = {H}, "
             f"{os.environ.get('NUMBA_NUM_THREADS')} threads", "",
             f"runs (outcomes identical in all {a.reps} repetitions: {same}):", *[x for r, x in runs if r == 0], "",
             "all repetitions pooled:",
             "per MPPI tick [ms]                   median    p95    p99    max   share > 15 ms   share > 20 ms",
             f"  MPPI solve                         {q(s, 50):>6s} {q(s, 95):>6s} {q(s, 99):>6s} {s.max():6.1f}"
             f"   {np.mean(s > 15):12.2%}   {np.mean(s > 20):12.2%}",
             f"  controller compute (no physics)    {q(k, 50):>6s} {q(k, 95):>6s} {q(k, 99):>6s} {k.max():6.1f}"
             f"   {np.mean(k > 15):12.2%}   {np.mean(k > 20):12.2%}",
             f"  target refresh ({len(rf)} refreshes)    {q(rf, 50):>6s} {q(rf, 95):>6s} {q(rf, 99):>6s} {rf.max():6.1f}", "",
             "per repetition [ms]:", *[f"  rep {r}: MPPI solve p99 {q(g.solve_ms, 99)}, max {g.solve_ms.max():.1f};  controller compute "
                                       f"p99 {q(g.tick_ms, 99)}, max {g.tick_ms.max():.1f}, ticks > 20 ms {np.mean(g.tick_ms > 20):.2%}"
                                       for r, g in T.groupby("rep")], "",
             "age of the MPPI target at the solve [ms]: " + ", ".join(f"{x:.0f}: {n} ticks" for x, n in ages.items()),
             f"  -> T_SELECT = {1e3 * C.T_SELECT:.1f} ms on {1e3 * C.T_CTRL:.0f} ms ticks: the target is refreshed every "
             f"{t_refresh:.0f} ms ({1e3 / t_refresh:.0f} Hz)", "",
             f"TCP vs committed command [mm]: median {q(tr, 50)}, p95 {q(tr, 95)}, max {tr.max():.1f} ({len(tr)} ticks)", "",
             f"lift planning [ms], {len(L)} lifts: total {L.total_ms.min():.0f}-{L.total_ms.max():.0f} (median "
             f"{L.total_ms.median():.0f}); IK goal median {L.ik_ms.median():.0f}, RRT-Connect {L.ompl_ms.median():.0f}, "
             f"simplification {L.simplify_ms.median():.0f}; control period {1e3 * C.T_CTRL:.0f} ms"]
    open(f"{out}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.stdout.flush()
    os._exit(0)                                        # skip the slow teardown of the renderer and the numba threads
