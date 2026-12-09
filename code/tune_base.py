"""Fair-baseline retune: Bayesian optimisation (Optuna TPE) of the DBPF baseline's MPPI constants WITH the camera in
the loop, so that the visibility cost (V1) is compared against a baseline that also had the chance to adapt to the camera.

Tuned: the same 11 constants and ranges as tune_mppi.py (lam, sigma, knots, l2, l3, a1, a2x, a2y, a2z, w_qd, K x H),
K x H restricted to the pairs that tune_mppi.py's calibration found fast enough (p99 solve <= 15 ms, 4 threads; the
calibration is shipped as results/tuning_mppi/calibration.csv, tune_mppi.py itself is not part of this package).
Everything else is exactly as in tune_vis.py (imported from it): the 104 stratified tuning cases (free rolling balls,
balls rolling in from far, turntables) x seeds 0,1 with pruning after seed 0, the camera + IMM pipeline, ok = the ball
is grasped and lifted with no unwanted contact up to the lift, score = ok * (1 - 0.01 t_grasp), the held-out
validation on the 37 paper cases x seeds 0,1,2. The first trial is the current MPPI weights (mppi.py defaults, the
tune_mppi.py result). Same budget as the visibility study: two nights.

  python3 tune_base.py --quick --workers 2     smoke test first (about 15 min, writes tuning_base_quick/)
  add --local to any command below: search around the current weights instead (each weight /3 to x3, knots 3-5,
  K x H in KH_LOCAL), in its own folder tuning_base_local/
  python3 tune_base.py --hours 8 --search-only night 1: search only. Resume = the same command
  python3 tune_base.py --hours 8               night 2: search, then the validation (about 1.5 h)
  python3 tune_base.py --validate-only         only the validation of the stored study
  python3 tune_base.py --test                  final test (about 45 min) on the 37 paper cases x NEW seeds 3-7:
                                              baseline and V1, each with the current and with the camera-tuned
                                              MPPI weights; paired McNemar tests, 95% CIs, blind time

Saved in tuning_base/: base.db (Optuna study, resumable), runs.csv, validation.csv, summary.txt, best_params.json
(the winner's MPPI weights; read by --test), and test/test.csv, test/summary.txt.
"""

import os
import multiprocessing as mp
import argparse
import json
import time
import numpy as np
import optuna
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory

PARAMS = ["lam", "sigma", "knots", "l2", "l3", "a1", "a2x", "a2y", "a2z", "w_qd", "KH"]
CURRENT = dict(lam=0.655, sigma=0.482, knots=3, l2=0.7519, l3=0.5097, a1=0.3476, a2x=12.27, a2y=16.53, a2z=6.478,
               w_qd=0.0704, KH="400x30")                        # mppi.py defaults (tune_mppi.py, no camera)
KH = ["200x15", "200x20", "200x25", "200x30", "200x40", "300x15", "300x20", "300x25", "300x30", "300x40",
      "400x15", "400x20", "400x25", "400x30", "600x15", "600x20"]   # results/tuning_mppi/calibration.csv, feasible (p99 <= 15 ms)
KH_LOCAL = ["300x30", "300x40", "400x25", "400x30"]             # --local: horizons 0.5-0.8 s around the current 400x30
V1 = dict(TV.HAND, gamma=0.0)                                   # the visibility cost, hand-picked values


def suggest(trial, local):
    if local:                                                   # around the current weights: /3 to x3
        p = {n: trial.suggest_float(n, CURRENT[n] / 3, CURRENT[n] * 3, log=True)
             for n in ("lam", "sigma", "l2", "l3", "a1", "a2x", "a2y", "a2z", "w_qd")}
        return dict(p, knots=trial.suggest_int("knots", 3, 5), KH=trial.suggest_categorical("KH", KH_LOCAL))
    f = lambda n, lo, hi: trial.suggest_float(n, lo, hi, log=True)
    return dict(lam=f("lam", 0.03, 3), sigma=f("sigma", 0.1, 3), knots=trial.suggest_int("knots", 3, 8),
                l2=f("l2", 0.05, 5), l3=f("l3", 0.1, 10), a1=f("a1", 0.2, 5), a2x=f("a2x", 1, 50),
                a2y=f("a2y", 1, 50), a2z=f("a2z", 1, 50), w_qd=f("w_qd", 0.01, 3),
                KH=trial.suggest_categorical("KH", KH))


def mppi_kwargs(p):
    K, H = map(int, p["KH"].split("x"))
    return dict(K=K, H=H, lam=p["lam"], sigma=p["sigma"], knots=int(p["knots"]), l2=p["l2"], l3=p["l3"],
                a1=p["a1"], a2=(p["a2x"], p["a2y"], p["a2z"]), w_qd=p["w_qd"])


def mppi_line(p):
    kw = mppi_kwargs(p)
    a2 = ", ".join(f"{v:.4g}" for v in kw.pop("a2"))
    return "MPPI(" + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()) + f", a2=({a2}))"


def search(pool, S):
    runs = f"{S['out']}/runs.csv"
    study = optuna.create_study(
        study_name="base", storage=f"sqlite:///{S['out']}/base.db", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=15, seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0))
    study.sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=15, seed=len(study.trials))
    if not study.trials:
        study.enqueue_trial(CURRENT)
    t_start = time.time()

    def objective(trial):
        p = suggest(trial, S["local"])
        total, n_runs, ok_t, n_ok_seed = 0.0, 0, [], []
        for i, seed in enumerate(S["search_seeds"]):
            recs = TV.evaluate(pool, None, S["tune"], (seed,), "dbpf", mppi_kwargs(p))
            TV.append_csv(runs, ["trial", "seed", "case"] + PARAMS + TV.REC, [dict(r, trial=trial.number, **p) for r in recs])
            total += sum(TV.score(r) for r in recs)
            n_ok_seed.append(sum(r["ok"] for r in recs))
            n_runs += len(recs)
            ok_t += [r["t_grasp"] for r in recs if r["ok"]]
            for k, v in dict(n_ok=sum(n_ok_seed), n_runs=n_runs, n_ok_seed=n_ok_seed,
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
              f"t_grasp {a['mean_t_grasp']:.2f} s  KH {ft.params['KH']}  wall {ft.duration.total_seconds() / 60:.1f} min  "
              f"best {max(done) if done else float('nan'):.2f}  elapsed {(time.time() - t_start) / 3600:.2f} h", flush=True)

    study.optimize(objective, n_trials=S["trials"], timeout=S["hours"] * 3600, callbacks=[show])
    return study


def validate(pool, S, study, top):
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
    cands = [(t.number, t.params, t.value) for t in done[:top]]
    if not any(p == CURRENT for _, p, _ in cands):
        cur = [t for t in done if t.params == CURRENT]
        cands.append((-1, CURRENT, cur[0].value if cur else float("nan")))
    vpath = f"{S['out']}/validation.csv"
    if os.path.exists(vpath):
        os.remove(vpath)
    results = []
    for label, p, search_score in cands:
        recs = TV.evaluate(pool, None, S["held"], S["val_held_seeds"], "dbpf", mppi_kwargs(p))
        TV.append_csv(vpath, ["candidate", "seed", "case"] + PARAMS + TV.REC, [dict(r, candidate=label, **p) for r in recs])
        results.append(dict(label=label, params=p, search=search_score, val=sum(TV.score(r) for r in recs),
                            ok=sum(r["ok"] for r in recs), lifted=sum(r["success"] for r in recs), n=len(recs),
                            clean=sum(r["self"] + r["ground"] + r["ball_other"] + r["ball_before_trigger"] == 0 for r in recs),
                            t_grasp=TV.mean_t(recs)))
        print(f"validated {'current weights' if p == CURRENT else f'trial {label}'}: score {results[-1]['val']:.2f}", flush=True)
    results.sort(key=lambda r: -r["val"])
    lines = ["baseline (DBPF approach, no visibility term) with candidate MPPI weights,",
             "ranked by validation score (the 37 held-out cases x seeds 0,1,2)", ""]
    for i, r in enumerate(results, 1):
        lines += [f"{i}. {'current weights (tune_mppi.py, no camera)' if r['params'] == CURRENT else 'trial %d' % r['label']}",
                  "   " + mppi_line(r["params"]),
                  f"   search score {r['search']:.2f}   validation score {r['val']:.2f}   mean t_grasp {r['t_grasp']:.2f} s",
                  f"   heldout: ok {r['ok']}  lifted {r['lifted']}  clean {r['clean']}  of {r['n']}"]
    best = results[0]
    lines += ["", "winner, ready to paste:", "  " + mppi_line(best["params"])]
    with open(f"{S['out']}/best_params.json", "w") as f:
        json.dump(dict(params=best["params"], line=mppi_line(best["params"]), validation_score=best["val"],
                       current_score=next(r["val"] for r in results if r["params"] == CURRENT)), f, indent=1)
    imp = optuna.importance.get_param_importances(study)
    lines += ["", "parameter importance:"] + [f"  {k:6s} {v:.3f}" for k, v in imp.items()]
    text = "\n".join(lines)
    with open(f"{S['out']}/summary.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)


def test(pool, S):
    """Baseline and V1, each with the current and with the camera-tuned MPPI weights (best_params.json)."""
    best = json.load(open(f"{S['out']}/best_params.json"))["params"]
    final = [("baseline, current weights", None, "dbpf", mppi_kwargs(CURRENT)),
             ("baseline, camera-tuned weights", None, "dbpf", mppi_kwargs(best)),
             ("V1, current weights", V1, "vis", mppi_kwargs(CURRENT)),
             ("V1, camera-tuned weights", V1, "vis", mppi_kwargs(best))]
    pairs = [("baseline, camera-tuned weights", "baseline, current weights"),
             ("V1, current weights", "baseline, current weights"),
             ("V1, current weights", "baseline, camera-tuned weights"),
             ("V1, camera-tuned weights", "baseline, camera-tuned weights"),
             ("V1, camera-tuned weights", "V1, current weights")]
    os.makedirs(f"{S['out']}/test", exist_ok=True)
    TV.test(pool, dict(S, out=f"{S['out']}/test"), final, pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="search time budget [h]")
    ap.add_argument("--trials", type=int, default=None, help="max trials of this run (default unlimited)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top", type=int, default=5, help="best trials to validate (plus the current weights)")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--search-only", action="store_true", help="no validation after the search (resume later)")
    ap.add_argument("--test", action="store_true", help="final test on the paper cases x new seeds 3-7")
    ap.add_argument("--quick", action="store_true", help="smoke test, writes tuning_base_quick/")
    ap.add_argument("--local", action="store_true", help="search around the current weights, writes tuning_base_local/")
    a = ap.parse_args()

    S = dict(out="tuning_base_local" if a.local else "tuning_base", local=a.local, hours=a.hours, trials=a.trials, tune=TV.TUNE_CASES, held=TV.HELD_CASES,
             search_seeds=(0, 1), val_held_seeds=(0, 1, 2), test_seeds=(3, 4, 5, 6, 7))
    if a.quick:
        S.update(out=S["out"] + "_quick", trials=2, tune=TV.TUNE_CASES[40:42] + TV.TUNE_CASES[64:65] + TV.TUNE_CASES[80:81],
                 held=TV.HELD_CASES[:3], search_seeds=(0,), val_held_seeds=(0,), test_seeds=(3,))
    os.makedirs(S["out"], exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    with mp.get_context("spawn").Pool(a.workers, initializer=TV.init_worker, initargs=(a.quick,)) as pool:
        if a.test:
            test(pool, S)
        else:
            if a.validate_only:
                study = optuna.load_study(study_name="base", storage=f"sqlite:///{S['out']}/base.db")
            else:
                study = search(pool, S)
            if not a.search_only:
                validate(pool, S, study, a.top)
