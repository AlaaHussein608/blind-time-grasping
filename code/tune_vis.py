"""Bayesian optimisation (Optuna TPE) of the 5 parameters of the line-of-sight (visibility) terms, approach "vis2"
(MPPI cost with visibility spheres fitted to the visual meshes + the same term in the posture selector):
w_vis (run_grasp.W_VIS, log-uniform 5-1000), m_vis (margin around the line of sight, 0-0.03 m), h_in (TCP height above
the grasp point where the MPPI cost is fully off, 0-0.12 m), dh (h_out = h_in + dh, the height where it is fully on,
0.02-0.15 m) and gamma (core.GAMMA_VIS, posture-selector weight, 0-6; 0 = selector term off). Everything else, the
DBPF / MPPI weights included, stays at the code defaults (tune_mppi.py tuned them).
Each trial runs 104 stratified tuning cases with the camera in the loop: 64 free rolling balls starting in reach
(4 speed bands incl. static x 2 rolling-resistance bands x 8 directions around the robot), 16 balls rolling in from
outside reach, 24 turntables (2 radius bands x 2 speed bands x 6 directions); x 2 seeds, in a pool of single-threaded
worker processes. ok = the ball is grasped and lifted (held through the lift) with no
unwanted contact (self, ground, ball on the palm, ball before the trigger) up to the lift. Score per run =
ok * (1 - 0.01 t_grasp), trial value = sum over runs (maximised). Weak trials are pruned after the first seed. The
first trial is the hand-picked w_vis 50, m_vis 0.01, h_in 0.06, dh 0.06, gamma 1.

  pip install --user optuna
  python3 tune_vis.py --quick --workers 2     smoke test first (about 15 min, writes tuning_vis_quick/)
  python3 tune_vis.py --hours 8 --search-only nights 1-2: search only. Resume = the same command
                                              (--warm OLD.db for a new study: OLD's 3 best settings are tried first)
                                              (it continues the stored study with a new --hours budget)
  python3 tune_vis.py --hours 8               last night: search, then the validation
  python3 tune_vis.py --validate-only         only the validation of the stored study
  python3 tune_vis.py --test                  final test (about 1 h): baseline, V1, P hand-picked and the two tuned
                                              settings (FINAL) on the 37 paper cases x NEW seeds 3-7, never used for
                                              any choice; paired McNemar tests, 95% CIs, blind time; tuning_test/

Time (4 workers, about 40 s per simulation): a full trial 208 runs, about 35 min; a pruned trial about 17 min;
so about 20 trials per 8 h. Run it 2-3 nights (same command, it resumes) for 40-60 trials, then the validation
(about 8 candidates x 111 runs, about 2.5 h): the paper's 37 held-out cases (28 straight-line free balls +
9 turntables) x seeds 0,1,2, never used by the search. Candidates = the top --top trials, the hand-picked trial,
"vis" (MPPI cost on the collision spheres, no selector term, hand-picked values; label -2) and the baseline = DBPF
without any visibility term (label -1).

Saved in tuning_vis/:
  vis.db             Optuna study (sqlite), resumable
  runs.csv           every simulation of the search (trial, seed, case, params, outcome, contacts, t_grasp, ...)
  validation.csv     every validation simulation (candidate = trial number, -1 = baseline DBPF, -2 = "vis")
  summary.txt        candidates ranked by validation score, the winner as a W_VIS / MPPI(...) line, parameter importance
  best_params.json   the winner

Phase 3 (results/PREREGISTRATION_phase3.md, results/PHASE3_LOG.md), --family vmc: the same search for the 5 parameters
of the VMC-like line-of-sight term, approach "vmc": w_vis (weight at 0.1 m from the ball, log-uniform 1-1e5), vmc_gamma
(exponent of eq. 17, 0-4), zeta (damper gain, log-uniform 0.02-2 m/s), d_s (stopping distance, 0-0.10 m) and dd_i
(d_i - d_s, 0.02-0.30 m); first trial FIRST_VMC. Selection on the tuning cases only: the 11 best complete trials and
the first trial (the 12th best if the first is among them) x seeds 2-3; the highest mean score per run wins. Writes
../results/tuning_vmc/ (vmc.db, runs.csv, selection.csv, summary.txt, best_params.json).
  python3 tune_vis.py --family vmc --quick --workers 4                  smoke test, writes tuning_vmc_quick/
  python3 tune_vis.py --family vmc --until 32 --hours 24 --search-only   search night 1 (night 2: --until 64; an
                                                                         interrupted night: the same command again)
  python3 tune_vis.py --family vmc --validate-only                       the selection
"""

import os
import multiprocessing as mp

os.environ.setdefault("MUJOCO_GL", "egl")      # camera rendering (override: MUJOCO_GL=glfw ...); set in the spawned workers too
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1" if mp.parent_process() is not None else "4"    # workers 1 thread, the parent 4

import argparse
import math
import csv
import json
import time
import numpy as np
import optuna
import test_grasp

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                                  # XML / npz are loaded by relative path

# ================================================================ cases
# free ball: ("free", speed, x0, y0, n, mu_r, i)   mu_r None: drawn per run from rng([seed, i, 0]) (held-out)
# turntable: ("turn", cx, cy, radius, speed, start_deg, sign)
R_REACH = 0.72                                  # reach circle about the base axis [m], as run_grasp.R_REACH
DURATION = 15.0                                 # + 5 s for a ball starting outside the reach circle
KF = "imm"                                      # camera filter (ablate.py: "cv")
XRAY = None                                     # sweep.py: see-through camera, blind below this TCP height [m]
RUN_KW = {}                                     # extra keyword arguments of run_grasp.run (conditions.py: latency, calib)


def reach_times(case):
    """Time until the ball enters the reach circle, and how long it stays inside (inf: static ball inside)."""
    speed, x0, y0, n = case
    p = np.array([x0, y0])
    if speed == 0:
        return 0.0, np.inf if p @ p <= R_REACH ** 2 else 0.0
    u = np.array(n, float) / np.hypot(*n)
    b = p @ u
    disc = b * b - (p @ p - R_REACH ** 2)
    if disc <= 0 or -b + np.sqrt(disc) <= 0:
        return np.inf, 0.0
    s_in, s_out = max(-b - np.sqrt(disc), 0.0), -b + np.sqrt(disc)
    return s_in / speed, (s_out - s_in) / speed


def _direction(rng, p):
    """Unit direction whose straight path passes >= 0.25 m from the base axis (not through the robot base)."""
    while True:
        th = rng.uniform(-np.pi, np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        if abs(p[0] * u[1] - p[1] * u[0]) >= 0.25:
            return u


def strat_free(seed):
    """64 balls starting 0.3-0.7 m from the base axis: 4 speed bands (static, 0.02-0.1, 0.1-0.2, 0.2-0.4 m/s) x
    2 rolling-resistance bands (mu_r 0.002-0.008, 0.008-0.02) x 8 sectors of 45 deg around the base axis; a moving
    ball stays >= 1 s in reach at its start speed."""
    rng = np.random.default_rng(seed)
    cases = []
    for vlo, vhi in ((0.0, 0.0), (0.02, 0.1), (0.1, 0.2), (0.2, 0.4)):
        for mlo, mhi in ((0.002, 0.008), (0.008, 0.02)):
            for k in range(8):
                while True:
                    a, r = np.radians(45 * (k + rng.random())), rng.uniform(0.3, 0.7)
                    p = r * np.array([np.cos(a), np.sin(a)])
                    speed = rng.uniform(vlo, vhi)
                    u = _direction(rng, p) if speed > 0 else np.array([1.0, 0.0])
                    case = tuple(round(float(v), 3) for v in (speed, *p)) + ((round(float(u[0]), 3), round(float(u[1]), 3)),)
                    if speed == 0 or reach_times(case)[1] >= 1.0:
                        cases.append(("free", *case, round(float(rng.uniform(mlo, mhi)), 4), None))
                        break
    return cases


def strat_far(seed):
    """16 balls rolling in from 0.8-1.0 m (one per 22.5 deg sector), 0.2-0.4 m/s, mu_r 0.002-0.02, aimed at a point
    0.35-0.6 m from the base axis; kept only if rolling friction (a = 5/7 mu_r g) lets it roll >= 0.15 m into reach."""
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(16):
        while True:
            a, r = np.radians(22.5 * (k + rng.random())), rng.uniform(0.8, 1.0)
            p = r * np.array([np.cos(a), np.sin(a)])
            b = rng.uniform(-np.pi, np.pi)
            u = rng.uniform(0.35, 0.6) * np.array([np.cos(b), np.sin(b)]) - p
            u /= np.linalg.norm(u)
            speed, mu = rng.uniform(0.2, 0.4), rng.uniform(0.002, 0.02)
            case = tuple(round(float(v), 3) for v in (speed, *p)) + ((round(float(u[0]), 3), round(float(u[1]), 3)),)
            t_in, _ = reach_times(case)
            if abs(p[0] * u[1] - p[1] * u[0]) >= 0.25 and np.isfinite(t_in) and \
                    speed ** 2 / (2 * 5 / 7 * mu * 9.81) >= t_in * speed + 0.15:
                cases.append(("free", *case, round(float(mu), 4), None))
                break
    return cases


def strat_turn(seed):
    """24 turntables: 2 radius bands (0.15-0.22, 0.22-0.3 m) x 2 speed bands (0.08-0.15, 0.15-0.25 m/s) x 6 sectors of
    60 deg for the centre (0.3-0.55 m from the base axis); the circle stays within 0.2-0.85 m of the base axis."""
    rng = np.random.default_rng(seed)
    cases = []
    for rlo, rhi in ((0.15, 0.22), (0.22, 0.3)):
        for vlo, vhi in ((0.08, 0.15), (0.15, 0.25)):
            for k in range(6):
                while True:
                    d, a = rng.uniform(0.3, 0.55), np.radians(60 * (k + rng.random()))
                    rad, speed, start, sign = rng.uniform(rlo, rhi), rng.uniform(vlo, vhi), rng.uniform(0, 360), rng.choice((-1, 1))
                    if d + rad <= 0.85 and abs(d - rad) >= 0.2:
                        cases.append(("turn", *(round(float(v), 3) for v in (d * np.cos(a), d * np.sin(a), rad, speed, start)), int(sign)))
                        break
    return cases


TUNE_CASES = strat_free(2027) + strat_far(2029) + strat_turn(2028)      # search: 64 + 16 + 24 = 104 cases
HELD_CASES = [("free", *c, None, i) for i, c in enumerate(test_grasp.L)] + [("turn", *c) for c in (
    (0.45, 0, 0.25, 0.10, 90, 1), (0.45, 0, 0.25, 0.20, 90, -1), (0, 0.5, 0.2, 0.10, 0, 1), (0, 0.5, 0.2, 0.15, 180, -1),
    (0.3, -0.4, 0.3, 0.15, 0, 1), (0.3, 0.4, 0.15, 0.08, 270, 1), (0.5, 0.3, 0.35, 0.25, 180, -1),
    (-0.3, 0.4, 0.25, 0.10, 0, -1), (0.4, -0.3, 0.2, 0.20, 90, 1))]     # validation only, the paper's 37 cases


# ================================================================ parameters
PARAMS = ["w_vis", "m_vis", "h_in", "dh", "gamma"]
HAND = dict(w_vis=50.0, m_vis=0.01, h_in=0.06, dh=0.06, gamma=1.0)
REC = ["ok", "success", "self", "ground", "ball_finger", "ball_other", "ball_before_trigger", "blind", "e_p0", "e_v0", "e_trig",
       "t_grasp", "retries", "wall_s", "error"]


def suggest(trial):
    return dict(w_vis=trial.suggest_float("w_vis", 5, 1000, log=True), m_vis=trial.suggest_float("m_vis", 0, 0.03),
                h_in=trial.suggest_float("h_in", 0, 0.12), dh=trial.suggest_float("dh", 0.02, 0.15),
                gamma=trial.suggest_float("gamma", 0, 6))


def vis_line(p):
    return (f"W_VIS = {p['w_vis']:.4g}, GAMMA_VIS = {p['gamma']:.4g}, MPPI(m_vis={p['m_vis']:.4g}, h_in={p['h_in']:.4g}, "
            f"h_out={p['h_in'] + p['dh']:.4g})")


PARAMS_VMC = ["w_vis", "vmc_gamma", "zeta", "d_s", "dd_i"]
FIRST_VMC = dict(w_vis=1.0, vmc_gamma=3.0, zeta=1.0, d_s=0.05, dd_i=0.25)      # PHASE3_LOG.md: VMC's code and paper


def suggest_vmc(trial):
    return dict(w_vis=trial.suggest_float("w_vis", 1, 1e5, log=True), vmc_gamma=trial.suggest_float("vmc_gamma", 0, 4),
                zeta=trial.suggest_float("zeta", 0.02, 2, log=True), d_s=trial.suggest_float("d_s", 0, 0.10),
                dd_i=trial.suggest_float("dd_i", 0.02, 0.30))


# ================================================================ workers
def init_worker(verbose):
    global run_grasp, fast_mppi, core
    os.chdir(HERE)
    import run_grasp, fast_mppi, core
    import numba
    set_state = run_grasp.GraspController._set

    def _set(self, state, t):                                   # contact counters when the lift starts
        if state == "LIFT":
            self.log_lift = dict(self.sim.log)
        set_state(self, state, t)
    run_grasp.GraspController._set = _set
    numba.set_num_threads(1)
    if verbose:
        print("worker numba threads:", numba.get_num_threads(), flush=True)


def run_one(task):
    """One simulation. Returns its record; an exception counts as ok = 0 with the error text.
    approach "vis2" (tuned), "vis" (label -2) or "dbpf" (baseline, params None); mkw = MPPI weights ({} = defaults)."""
    params, case, seed, approach, mkw = task
    if case[0] == "free":
        _, speed, x0, y0, n, mu, i = case
        mu = np.random.default_rng([seed, i, 0]).uniform(0.002, 0.02) if mu is None else mu
        ball, label = ("free", mu), f"free_s{speed}_x{x0}_y{y0}_n{n[0]},{n[1]}"
    elif case[0] == "line":                             # kinematic ball: constant speed (incl. static) or "varying"
        _, speed, x0, y0, n = case
        ball, label = None, f"line_s{speed}_x{x0}_y{y0}_n{n[0]},{n[1]}"
    else:
        _, cx, cy, rad, speed, start, sign = case
        a = np.radians(start)
        x0, y0, n = cx + rad * np.cos(a), cy + rad * np.sin(a), (1, 0)
        ball, label = ("circle", cx, cy, sign * speed / rad), f"turn_c{cx},{cy}_r{rad}_s{speed}_a{start}_{sign}"
    if params and "zeta" in params:                         # the VMC-like term (approach "vmc", Phase 3)
        run_grasp.W_VIS = params["w_vis"]
        run_grasp.MPPI = lambda seed=0, **k: fast_mppi.MPPI(seed=seed, vmc_gamma=params["vmc_gamma"], zeta=params["zeta"],
                                                            d_s=params["d_s"], d_i=params["d_s"] + params["dd_i"], **mkw, **k)
    elif params:
        run_grasp.W_VIS, core.GAMMA_VIS = params["w_vis"], params["gamma"]
        run_grasp.MPPI = lambda seed=0, **k: fast_mppi.MPPI(seed=seed, m_vis=params["m_vis"], h_in=params["h_in"],
                                                            h_out=params["h_in"] + params["dh"], **mkw, **k)
    else:
        run_grasp.MPPI = lambda seed=0, **k: fast_mppi.MPPI(seed=seed, **mkw, **k)
    rec = dict(seed=seed, case=label, ok=0, success=0, self=0, ground=0,
               ball_finger=0, ball_other=0, ball_before_trigger=0, blind=np.nan, e_p0=np.nan, e_v0=np.nan, e_trig=np.nan,
               t_grasp=np.nan, retries=0, error="")
    w0 = time.time()
    try:
        res, gc, sim = run_grasp.run(speed, x0, y0, n, duration=DURATION + 5.0 * (np.hypot(x0, y0) > R_REACH), seed=seed, viewer=False, verbose=False,
                                     ball=ball, kf=KF, approach=approach, xray=XRAY, **RUN_KW)
        lg = getattr(gc, "log_lift", sim.log)                   # up to the lift (no lift: no success anyway)
        clean = lg["self"] + lg["ground"] + lg["ball_other"] + lg["ball_before_trigger"] == 0
        rec.update({k: lg[k] for k in ("self", "ground", "ball_finger", "ball_other", "ball_before_trigger")})
        t_g = next((t for t, st in gc.events if st == "GRASP"), np.nan)
        seen = [f["t"] for f in gc.frames if f["accepted"] and f["t"] + run_grasp.vision.LATENCY <= t_g]   # detections the filter had at the grasp
        rec.update(success=int(res["success"]), retries=gc.retries,
                   ok=int(res["success"] and clean), t_grasp=t_g, blind=t_g - max(seen) if seen else np.nan)
        L = {k: np.array(gc.log[k]) for k in ("t", "p_ball", "p_est", "v_est", "v_true")}
        e_p, e_v = (np.linalg.norm((L[a] - L[b])[:, :2], axis=1) for a, b in (("p_est", "p_ball"), ("v_est", "v_true")))
        if np.isfinite(t_g):                                    # horizontal estimate error at the trigger
            rec["e_trig"] = e_p[np.searchsorted(L["t"], t_g)]
        if seen:                                                # ... when the last frame before the grasp reached the filter
            k = np.searchsorted(L["t"], max(seen) + run_grasp.vision.LATENCY)
            rec.update(e_p0=e_p[k], e_v0=e_v[k])
    except Exception as e:
        rec["error"] = repr(e)
    rec["wall_s"] = round(time.time() - w0, 1)
    return rec


def evaluate(pool, params, cases, seeds, approach="vis2", mkw=None):
    return list(pool.imap_unordered(run_one, [(params, c, s, approach, mkw or {}) for s in seeds for c in cases]))


def score(r):
    return r["ok"] * (1 - 0.01 * r["t_grasp"]) if r["ok"] else 0.0


def mean_t(recs):
    t = [r["t_grasp"] for r in recs if r["ok"]]
    return float(np.mean(t)) if t else float("nan")


def append_csv(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader()
        w.writerows(rows)


# ================================================================ search
def search(pool, S):
    runs = f"{S['out']}/runs.csv"
    study = optuna.create_study(
        study_name=S["study"], storage=f"sqlite:///{S['out']}/{S['study']}.db", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=10, seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))
    study.sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=10, seed=len(study.trials))  # seed 0 when new; a resume must not repeat the startup draws
    if S["until"]:                                               # run until the study has this many finished trials
        S["trials"] = S["until"] - sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
                                       for t in study.trials)
    if not study.trials:
        study.enqueue_trial(S["first"])
        if S["warm"]:                                            # the best settings of an earlier study come next
            old = optuna.load_study(study_name="vis", storage=f"sqlite:///{S['warm']}")
            done = sorted([t for t in old.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
            for t in done[:3]:
                study.enqueue_trial(t.params)
    t_start = time.time()

    def objective(trial):
        params = S["suggest"](trial)
        total, n_ok, n_runs, ok_t, n_ok_seed = 0.0, 0, 0, [], []
        for i, seed in enumerate(S["search_seeds"]):
            recs = evaluate(pool, params, S["tune"], (seed,), S["approach"])
            append_csv(runs, ["trial"] + ["seed", "case"] + S["params"] + REC,
                       [dict(r, trial=trial.number, **params) for r in recs])
            total += sum(score(r) for r in recs)
            n_ok_seed.append(sum(r["ok"] for r in recs))
            n_ok, n_runs = sum(n_ok_seed), n_runs + len(recs)
            ok_t += [r["t_grasp"] for r in recs if r["ok"]]
            for k, v in dict(n_ok=n_ok, n_runs=n_runs, n_ok_seed=n_ok_seed,
                             mean_t_grasp=float(np.mean(ok_t)) if ok_t else float("nan")).items():
                trial.set_user_attr(k, v)
            trial.report(total, i)
            if i < min(2, len(S["search_seeds"]) - 1) and trial.should_prune():
                raise optuna.TrialPruned()
        return total

    def show(study, ft):
        a = ft.user_attrs
        value = ft.value if ft.value is not None else ft.intermediate_values[max(ft.intermediate_values)]
        done = [t.value for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        print(f"trial {ft.number:3d} {ft.state.name:8s} score {value:7.2f}  ok {a['n_ok']}/{a['n_runs']}  "
              f"t_grasp {a['mean_t_grasp']:.2f} s  wall {ft.duration.total_seconds() / 60:.1f} min  "
              f"best {max(done) if done else float('nan'):.2f}  elapsed {(time.time() - t_start) / 3600:.2f} h", flush=True)

    study.optimize(objective, n_trials=S["trials"], timeout=S["hours"] * 3600, callbacks=[show])
    return study


# ================================================================ validation
NAME = {-1: "baseline (DBPF)", -2: "vis (collision spheres, no selector term)"}


def validate(pool, S, study, top):
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
    cands = [(t.number, t.params, t.value, "vis2") for t in done[:top]]  # (label, params, search score, approach)
    hand = [t for t in done if t.number == 0 and t.params == HAND]      # the enqueued first trial
    if hand and not any(c[0] == 0 for c in cands):
        cands.append((0, HAND, hand[0].value, "vis2"))
    cands.append((-2, dict(HAND, gamma=0.0), float("nan"), "vis"))      # "vis": collision spheres, no selector term
    cands.append((-1, None, float("nan"), "dbpf"))                      # baseline: DBPF, no visibility term
    vpath = f"{S['out']}/validation.csv"
    if os.path.exists(vpath):
        os.remove(vpath)
    sets = [("heldout", S["held"], S["val_held_seeds"])]
    results = []
    for label, params, search_score, approach in cands:
        out = {}
        for name, cases, seeds in sets:
            out[name] = evaluate(pool, params, cases, seeds, approach)
            append_csv(vpath, ["candidate", "set"] + ["seed", "case"] + PARAMS + REC,
                       [dict(r, candidate=label, set=name, **(params or {})) for r in out[name]])
        allr = out["heldout"]
        results.append(dict(label=label, params=params, search=search_score, val=sum(score(r) for r in allr),
                            n={k: (sum(r["ok"] for r in v), sum(r["success"] for r in v),
                                   sum(r["self"] + r["ground"] + r["ball_other"] + r["ball_before_trigger"] == 0 for r in v), len(v)) for k, v in out.items()},
                            t_grasp=mean_t(allr)))
        print(f"validated {NAME.get(label, f'trial {label}')}: score {results[-1]['val']:.2f}", flush=True)
    results.sort(key=lambda r: -r["val"])

    lines = ["candidates ranked by validation score (the 37 held-out cases x seeds 0,1,2)", ""]
    for i, r in enumerate(results, 1):
        lines += [f"{i}. {NAME.get(r['label'], 'trial %d' % r['label'])}",
                  "   params: " + (", ".join(f"{k}={v:.4g}" for k, v in r["params"].items()) if r["params"] else "none"),
                  f"   search score {r['search']:.2f}   validation score {r['val']:.2f}   mean t_grasp {r['t_grasp']:.2f} s"]
        lines += [f"   {k}: ok {o}  lifted {p}  clean {c}  of {n}" for k, (o, p, c, n) in r["n"].items()]
    best = next(r for r in results if r["label"] >= 0)
    lines += ["", "winner, ready to paste:", "  " + vis_line(best["params"])]
    with open(f"{S['out']}/best_params.json", "w") as f:
        json.dump(dict(params=best["params"], line=vis_line(best["params"]), validation_score=best["val"],
                       baseline_score=next(r["val"] for r in results if r["label"] == -1)), f, indent=1)
    imp = optuna.importance.get_param_importances(study)
    lines += ["", "parameter importance:"] + [f"  {k:6s} {v:.3f}" for k, v in imp.items()]
    text = "\n".join(lines)
    with open(f"{S['out']}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


def select_vmc(pool, S, study):
    """Phase 3 selection (PREREGISTRATION_phase3.md, section 3): the 11 best complete trials and the first trial (the
    12th best if the first is among the 11), each on the tuning cases x S["select_seeds"]; the highest mean score per
    run wins. Writes selection.csv, summary.txt and best_params.json."""
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
    cands = done[:11] + [t for t in done if t.number == 0] if all(t.number != 0 for t in done[:11]) else done[:12]
    path = f"{S['out']}/selection.csv"
    if os.path.exists(path):
        os.remove(path)
    res = []
    for t in cands:
        recs = evaluate(pool, t.params, S["tune"], S["select_seeds"], "vmc")
        append_csv(path, ["trial", "seed", "case"] + PARAMS_VMC + REC, [dict(r, trial=t.number, **t.params) for r in recs])
        res.append(dict(trial=t.number, params=t.params, search=t.value, mean=float(np.mean([score(r) for r in recs])),
                        ok=sum(r["ok"] for r in recs), n=len(recs), t_grasp=mean_t(recs)))
        print(f"selected trial {t.number}: mean score {res[-1]['mean']:.4f}, ok {res[-1]['ok']}/{len(recs)}", flush=True)
    res.sort(key=lambda r: -r["mean"])
    lines = [f"candidates ranked by mean score per run ({len(S['tune'])} tuning cases x seeds {list(S['select_seeds'])})", ""]
    for i, r in enumerate(res, 1):
        lines += [f"{i}. trial {r['trial']}: " + ", ".join(f"{k}={v:.4g}" for k, v in r["params"].items()),
                  f"   search score {r['search']:.2f}   mean score {r['mean']:.4f}   ok {r['ok']}/{r['n']}   "
                  f"mean t_grasp {r['t_grasp']:.2f} s"]
    best = res[0]
    p = best["params"]
    with open(f"{S['out']}/best_params.json", "w") as f:
        json.dump(dict(params=p, trial=best["trial"], mean_score=best["mean"], d_i=p["d_s"] + p["dd_i"],
                       alpha=p["w_vis"] / 0.1 ** p["vmc_gamma"]), f, indent=1)
    imp = optuna.importance.get_param_importances(study)
    lines += ["", f"winner: trial {best['trial']}", "", "parameter importance:"] + [f"  {k:9s} {v:.3f}" for k, v in imp.items()]
    text = "\n".join(lines)
    with open(f"{S['out']}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


# ================================================================ final test
P_NIGHT1 = dict(w_vis=127.7407886459377, m_vis=0.0012477130660365704, h_in=0.034823348959831496,
                dh=0.07889311179837932, gamma=2.8651163952362806)        # night 1, trial 14
P_NIGHT2 = dict(w_vis=101.02442877946397, m_vis=0.002473583321950664, h_in=0.03933541385544054,
                dh=0.04068246352413632, gamma=3.653479329112002)          # night 2, trial 22
FINAL = [("baseline (DBPF)", None, "dbpf"), ("V1 (collision spheres, no selector term)", dict(HAND, gamma=0.0), "vis"),
         ("P hand-picked", HAND, "vis2"), ("P tuned, night 1 trial 14", P_NIGHT1, "vis2"),
         ("P tuned, night 2 trial 22", P_NIGHT2, "vis2")]


def mcnemar(a, b):
    """Paired runs (same case, same seed): b fixes n01, breaks n10; exact two-sided McNemar p."""
    k = [x for x in a if x in b]
    n01, n10 = sum(b[x]["ok"] and not a[x]["ok"] for x in k), sum(a[x]["ok"] and not b[x]["ok"] for x in k)
    n = n01 + n10
    return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0


def wilson(k, n, z=1.96):
    c, h = (k + z * z / 2) / (n + z * z), z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


PAIRS = [(c, r) for c, refs in (("V1 (collision spheres, no selector term)", ("baseline (DBPF)",)),
                                 ("P hand-picked", ("baseline (DBPF)",)),
                                 ("P tuned, night 1 trial 14", ("baseline (DBPF)", "V1 (collision spheres, no selector term)", "P hand-picked")),
                                 ("P tuned, night 2 trial 22", ("baseline (DBPF)", "V1 (collision spheres, no selector term)", "P hand-picked")))
         for r in refs]


def test(pool, S, final=FINAL, pairs=PAIRS):
    """final: (name, visibility params, approach[, MPPI weights]); pairs: (candidate, reference) paired tests."""
    path = f"{S['out']}/test.csv"
    if os.path.exists(path):
        os.remove(path)
    res = []
    for name, params, approach, *mkw in final:
        recs = evaluate(pool, params, S["held"], S["test_seeds"], approach, mkw[0] if mkw else None)
        append_csv(path, ["candidate", "seed", "case"] + PARAMS + REC, [dict(r, candidate=name, **(params or {})) for r in recs])
        res.append((name, {(r["case"], r["seed"]): r for r in recs}))
        print(f"tested {name}", flush=True)
    lines = [f"final test: the {len(S['held'])} paper cases x new seeds {S['test_seeds']} (never used for any choice)", ""]
    R0 = dict(res)
    for name, R in res:
        v = list(R.values())
        n, ok = len(v), sum(r["ok"] for r in v)
        lo, hi = wilson(ok, n)
        fr, tu = [r for r in v if r["case"].startswith("free")], [r for r in v if r["case"].startswith("turn")]
        bl = [r["blind"] for r in v if np.isfinite(r["blind"])]
        clean = sum(r["self"] + r["ground"] + r["ball_other"] + r["ball_before_trigger"] == 0 for r in v)
        lines += [name,
                  f"   ok {ok}/{n} ({100 * ok / n:.1f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)   lifted {sum(r['success'] for r in v)}"
                  f"   clean {clean}   errors {sum(bool(r['error']) for r in v)}",
                  f"   friction balls ok {sum(r['ok'] for r in fr)}/{len(fr)}   turntables ok {sum(r['ok'] for r in tu)}/{len(tu)}",
                  f"   mean t_grasp {mean_t(v):.2f} s   blind before the grasp: median {np.median(bl):.2f} s,"
                  f" 90th percentile {np.percentile(bl, 90):.2f} s"]
        for ref in [r for c, r in pairs if c == name]:
            n01, n10, p = mcnemar(R0[ref], R)
            lines.append(f"   vs {ref}: fixed {n01}, broke {n10}, exact McNemar p = {p:.2g}")
        lines.append("")
    text = "\n".join(lines)
    with open(f"{S['out']}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


# ================================================================ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="search time budget [h]")
    ap.add_argument("--trials", type=int, default=None, help="max trials of this run (default unlimited)")
    ap.add_argument("--until", type=int, default=None, help="run until the study has this many finished trials")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--study", default="vis")
    ap.add_argument("--top", type=int, default=5, help="best trials to validate (plus the hand-picked trial and the baseline)")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--search-only", action="store_true", help="no validation after the search (resume later)")
    ap.add_argument("--warm", default="", help="earlier study .db: its 3 best settings are the first trials of a new study")
    ap.add_argument("--test", action="store_true", help="final test of FINAL on the paper cases x new seeds 3-7")
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny search, writes tuning_vis_quick/")
    ap.add_argument("--family", choices=("vis2", "vmc"), default="vis2",
                    help="vmc: the VMC-like term of Phase 3 (PREREGISTRATION_phase3.md), writes ../results/tuning_vmc/")
    a = ap.parse_args()

    S = dict(out="tuning_vis", study=a.study, hours=a.hours, trials=a.trials, tune=TUNE_CASES, held=HELD_CASES, warm=a.warm,
             search_seeds=(0, 1), val_held_seeds=(0, 1, 2), test_seeds=(3, 4, 5, 6, 7),
             first=HAND, suggest=suggest, params=PARAMS, approach="vis2", until=a.until)
    if a.family == "vmc":
        S.update(out="../results/tuning_vmc", study="vmc", first=FIRST_VMC, suggest=suggest_vmc, params=PARAMS_VMC,
                 approach="vmc", select_seeds=(2, 3))
    if a.test:
        S.update(out="tuning_test")
    if a.quick:
        S.update(out="tuning_vis_quick", study="quick", trials=2, tune=TUNE_CASES[40:42] + TUNE_CASES[64:65] + TUNE_CASES[80:81],
                 held=HELD_CASES[:3], search_seeds=(0,), val_held_seeds=(0,), test_seeds=(3,))
        if a.test:
            S.update(out="tuning_test_quick")
        if a.family == "vmc":
            S.update(out="tuning_vmc_quick", select_seeds=(2,))
    os.makedirs(S["out"], exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    with mp.get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(a.quick,)) as pool:
        if a.test:
            test(pool, S)
        elif a.validate_only:
            study = optuna.load_study(study_name=S["study"], storage=f"sqlite:///{S['out']}/{S['study']}.db")
        else:
            study = search(pool, S)
        if not (a.search_only or a.test):
            if a.family == "vmc":
                select_vmc(pool, S, study)
            else:
                validate(pool, S, study, a.top)
