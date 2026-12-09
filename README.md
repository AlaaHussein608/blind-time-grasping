# Grasping a moving ball through the blind phase: code and data

Code and result data for the paper *When Does Occlusion Break a Dynamic Grasp? A Blind-Time Rule for Grasping Moving
Objects with One Fixed Camera*. A Franka Panda in MuJoCo grasps a moving ball seen by one fixed overhead camera; during
the final approach the hand hides the ball (the blind phase). Every number and figure in the paper can be rebuilt
from `results/`, and every result can be re-simulated with the scripts in `code/`.

## Contents

```
README.md           this file
LICENSE             MIT License (the code in code/; the MuJoCo models and meshes from MuJoCo Menagerie keep their own
                    license, see License below)
requirements.txt    Python packages, exact versions used for the results
code/               simulation, controllers, experiments, figure scripts (run everything from here)
  assets/           Franka Panda meshes from MuJoCo Menagerie (Apache 2.0, see assets/LICENSE)
results/            the result data of every experiment in the paper (CSV per run + summary.txt);
                    paper_numbers.txt: every number of the paper, recomputed from these data
figures/            the paper figures (PNG, 300 dpi, and PDF)
```

### code/

| File | Role |
|---|---|
| `panda.xml`, `panda_ball.xml` | MuJoCo model: Panda, ground plane, ball (radius 0.03 m), overhead camera at (0, 0, 3) m; modified from MuJoCo Menagerie (Apache 2.0) |
| `core.py` | Constants, kinematics, grasp pose, reference velocity (DBPF Eq. 14), posture selector (TAM) |
| `mppi.py`, `fast_mppi.py`, `selfcol.py`, `selfcol_net.npz` | MPPI controller (numba kernel) with the self-collision network and the line-of-sight (visibility) cost |
| `vision.py` | Camera model (30 Hz, 40 ms latency, burst frame loss, calibration error), CV / IMM (CV + CTRA) filters, oracle and see-through camera |
| `run_grasp.py` | Grasp state machine (TRACK, APPROACH, GRASP, REOBSERVE, LIFT; RETURN when the ball leaves reach) and one simulation run, `run()` |
| `test_grasp.py` | The paper's 28 + 9 test-case starts and the turntable cases |
| `tune_vis.py` | Shared experiment code (`run_one`, case sets, metrics, McNemar, Wilson); Bayesian optimisation of the visibility terms; the first final test |
| `tune_base.py` | Camera-in-the-loop retune of the baseline's 11 MPPI weights (fairness check) |
| `ablate.py` | 8-configuration ablation: visibility cost x filter x REOBSERVE |
| `rule.py` | Blind-time rule measurements and the oracle |
| `rule_model.py` | The blind-time rule as a model: error growth with blind time, blind-time limits with bootstrap CIs, probability of a clean first-attempt grasp given the error at the trigger (no simulation) |
| `sweep.py` | Controlled blind-time sweep (see-through camera blinded below a TCP height) |
| `delta.py` | Prediction test: gripper opening 70 mm (finger tolerance 5 mm instead of 10 mm) |
| `final.py` | Final comparison over four ball motions, five methods |
| `fresh.py` | Baseline vs V1 on 136 new random cases |
| `paper_figs.py`, `blind_fig.py`, `rule_fig.py`, `sweep_fig.py` | Figure scripts |
| `paper_numbers.py` | Every number in the paper from `results/` (tests, CIs, Wilcoxon with the treatment of ties, limits, timing) -> `results/paper_numbers.txt`; also the rows of Fig. 6 |
| `timing.py` | Controller timing (MPPI solve, whole tick, target refresh, lift planning) and joint tracking on the README runs -> `timing/` |

Each experiment script explains its design, its options and its outputs in the docstring at the top of the file;
`python3 <script>.py --help` lists the options.

## Setup

All results were produced on Ubuntu 22.04 with Python 3.10 and the exact versions in `requirements.txt`, CPU only,
offscreen rendering with EGL. The figures in `figures/` were made with these versions (Matplotlib 3.10.9, DejaVu Sans);
another Matplotlib version or font changes the pixels, not the plotted values. The package was also checked with
Python 3.13, MuJoCo 4.0.1, NumPy 2.5.3, pandas 3.0.5 and Matplotlib 3.11.2 (smoke tests run). `frantik` (analytic
Franka IK) and `ompl` are installed from PyPI.

```
pip install -r requirements.txt
cd code
python3 final.py --quick --workers 2       # smoke test, about 10 min, writes final_quick/
```

Rendering uses `MUJOCO_GL=egl` (set by `tune_vis.py`; override with `MUJOCO_GL=osmesa` or `glfw` if needed). If EGL
fails to start on a machine with several GPUs or EGL devices, choose one with `MUJOCO_EGL_DEVICE_ID` (e.g.
`MUJOCO_EGL_DEVICE_ID=1`). Software rendering (`osmesa`) produces slightly different pixels, which can change
borderline runs. Each experiment runs in a pool of single-threaded worker processes (`--workers`, default 4).

## Watching a single run

`run_grasp.py` runs one simulation in the MuJoCo viewer and prints a report (success, contacts, camera statistics,
estimate error at the grasp trigger). Its default filter is CV; add `--kf imm` for the filter used in the paper.
`--approach vis` uses exactly V1's settings (they are the code defaults). Run from `code/`:

```
# ball rolling with friction, starting at 0.4 m/s: baseline (misses, touches the ball), then V1 (clean grasp)
python3 run_grasp.py --speed 0.4 --x0 -0.15 --y0 0.5 --mu-r 0.01 --kf imm
python3 run_grasp.py --speed 0.4 --x0 -0.15 --y0 0.5 --mu-r 0.01 --kf imm --approach vis

# turntable at 0.2 m/s (centre (0.45, 0), start (0.45, 0.25), 0.8 rad/s), seed 2: baseline (bumps the ball, retries
# twice), then V1 (clean)
python3 run_grasp.py --x0 0.45 --y0 0.25 --circle 0.45 0.0 0.8 --kf imm --seed 2
python3 run_grasp.py --x0 0.45 --y0 0.25 --circle 0.45 0.0 0.8 --kf imm --approach vis --seed 2

# constant 0.4 m/s: with the camera, then with the true ball state (oracle); both grasp cleanly
python3 run_grasp.py --speed 0.4 --x0 0.5 --y0 -0.9 --nx 0 --ny 1 --kf imm
python3 run_grasp.py --speed 0.4 --x0 0.5 --y0 -0.9 --nx 0 --ny 1 --kf oracle
```

The outcomes in the comments are for the default `--seed 0` (the turntable example: `--seed 2`); other seeds change the
camera noise and frame loss.

Other options: `--seed N` (camera noise and frame loss), `--varying` (sine speed profile), `--approach vis2`
(variant with the posture-selector term), `--duration S`, `--no-viewer` (report only); `python3 run_grasp.py --help`
lists all. A run ends when the lift is complete (the ball 0.2 m up in the hand); the viewer then stays open. With `--kf oracle`
there are no camera frames, so the camera statistics in the report are empty (a harmless NumPy warning).

## Definitions used by all experiments

- **ok (clean grasp)**: the ball is grasped and lifted (held through the lift and raised more than 0.10 m) with no
  unwanted contact (arm with itself, arm with the ground, ball on the palm, ball touched before the grasp trigger) up
  to the lift. The secondary metric **lifted** (`success`) ignores the contacts.
- **blind time**: time of the first grasp trigger minus the capture time of the last camera frame the filter had
  received by then.
- **e_trig**: horizontal estimate error at the first grasp trigger; **e_p0 / e_v0**: position / velocity error when
  the last frame before the grasp reached the filter.
- **Seeds**: the tuning searches use seeds 0-1 and the validations seeds 0-2; all tests use seeds 3-7 (never used for
  any choice). For the 37 paper cases the rolling friction of a run is drawn from its seed; for the generated cases
  (tuning, fresh) it is part of the case. Either way all methods see the same balls.
- **Methods**: baseline = DBPF-style approach (`approach="dbpf"`); V1 = baseline + line-of-sight cost with the height
  gate (`approach="vis"`, weight 50, margin 0.01 m, gate 0.06-0.12 m); filter IMM unless stated; MPPI weights as in
  `fast_mppi`/`mppi` defaults.

## Reproducing the paper

Run each command from `code/`. Outputs are written next to the code (`code/<folder>/`); the data used in the paper are
the same folders in `results/`. Times are for 4 workers on a 4-core laptop.

| Paper item | Command | Output folder | Time |
|---|---|---|---|
| Fig. 1, Table 1: four ball motions, five methods | `python3 final.py` | `final/` | ~3 h |
| Fig. 2: error at the trigger vs blind time; oracle | `python3 rule.py` | `rule/` | ~1.5 h |
| Fig. 3: controlled blind-time sweep | `python3 sweep.py` | `sweep/` | ~1.2 h |
| Fig. 4: prediction test, 70 mm opening | `python3 delta.py` (after `sweep.py`, for the 80 mm reference) | `delta/` | ~1 h |
| Fig. 5, Table 2: ablation | `python3 ablate.py` | `ablation/` | ~3 h |
| Fig. 6: V1 vs baseline by ball motion and acceleration | `python3 fresh.py` (+ `final/`) | `fresh/` | ~1 h |
| Fig. 7: outcome vs blind time; visibility-term variants | `python3 tune_vis.py --test` | `tuning_test/` | ~1 h |
| Table 3: baseline retune, wide search (1 night) | `python3 tune_base.py --hours 8 --search-only` | `tuning_base/` | 8 h |
| Table 3: baseline retune, local search (2 nights + validation) | `python3 tune_base.py --local --hours 8 --search-only`, then `python3 tune_base.py --local --hours 8` | `tuning_base_local/` | 2 x 8 h + 1.5 h |
| Table 3: tuning of the visibility terms (P), night 1 | `python3 tune_vis.py --hours 8`, then rename `tuning_vis/` to `tuning_vis_night1/` | `tuning_vis_night1/` | 8 h + validation |
| Table 3: tuning of the visibility terms (P), night 2 | `python3 tune_vis.py --hours 8 --warm tuning_vis_night1/vis.db` | `tuning_vis/` | 8 h + validation |
| Section 3.1: controller timing and tracking | `python3 timing.py` | `timing/` | ~2 min |

The MPPI sample count and horizon (K = 400, H = 30) come from a solve-time calibration made with `tune_mppi.py` before
these experiments (not part of this package); its result is `results/tuning_mppi/calibration.csv` (p99 <= 15 ms on 4
threads = feasible), which `tune_base.py` uses.

Every experiment resumes when its command is run again. Each folder holds one CSV row per simulation run and a
`summary.txt` with the tables and tests reported in the paper. Optuna studies are stored as SQLite (`*.db`).

Numbers and figures from the data in `results/` (no simulation):

```
cd code
python3 paper_numbers.py ../results                                              # every number -> results/paper_numbers.txt (~2 min)
python3 rule.py --summary ../results/rule                                        # rewrite a summary.txt from its CSV (every experiment script)
python3 paper_figs.py ../results ../figures                                      # Figs. 1, 4, 5, 6
python3 rule_fig.py ../results/rule/rule.csv ../figures/blind_rule                # Fig. 2 (limits as in paper_numbers.txt)
python3 sweep_fig.py ../results/sweep/sweep.csv ../results/rule/rule.csv ../figures/blind_sweep   # Fig. 3
python3 blind_fig.py ../results/tuning_test/test.csv ../figures/blind_time        # Fig. 7
```

## Reproducibility notes

- **Determinism.** A run is fully determined by its case and seed; on the same machine and software every run repeats
  exactly (the paper's repeated configurations matched run for run, 185/185, across experiments). On a different CPU
  or library build, floating-point differences can change individual borderline runs; the aggregate results and the
  conclusions are expected to hold, not every single run.
- **Code evolution.** The experiments were run in the order of the table above while options were added to the code.
  Each addition keeps the earlier behaviour by default, and we checked that the recorded metrics of earlier runs are
  unchanged:
  - The controller originally also carried the ball to a drop point after the lift. No metric uses that phase, so it
    was removed: a run now ends when the lift is complete. All metrics are identical (checked run by run); the column
    `placed` in the older result files comes from that phase and is not used.
  - The blind time now counts only frames that had reached the filter (capture time + 40 ms latency before the
    trigger). This changes `blind` (and `e_p0`, `e_v0`) only when a frame was captured in the last 40 ms before the
    trigger. Rows produced before the fix with such a frame (blind < 0.04 s): 166 near never-blind rows of `final.csv`,
    92 rows of `sweep.csv` (h = 0), 2 rows of `ablation.csv` and 1 row of `rule.csv`. The fix can only raise these
    values.
  - `fresh.py` first gave static rolling balls the acceleration 5/7 mu_r g; a ball at rest has a = 0. The column `a` of
    `results/fresh/fresh.csv` keeps the old value; `fresh.py`, `paper_numbers.py` and Fig. 6 set a = 0 for static balls.
  - Columns `e_p0`, `e_v0`, `e_trig` exist only in results produced after they were added (`rule/` onwards).
- **Options not used in the paper**: the filter `ctra` on its own (it is one of the two IMM models); `vis2` is the
  visibility variant with the posture-selector term (reported as a negative result).

## Known limitations

- Rarely (at most 1.3% of the runs of an experiment, 2.7% of one configuration, all methods) the lift cannot be planned
  after a grasp near the edge of reach (`RuntimeError: no IK goal`); such a run is recorded as a failure.
- The MPPI target and the posture selector are refreshed every 40 ms (`T_SELECT` = 1/30 s on 20 ms control ticks:
  25 Hz), and between refreshes MPPI uses the last target without ageing it (`core.Target.horizon`).
- Frame loss and pixel noise share one random-number stream, so loss sequences can differ between methods in the same
  case and seed: extra variance in the paired comparisons, no bias.
- The "near never-blind" camera (`xray=0.0`) is still blind once the TCP is at the ball's height: at least 0.06 s
  (median) before the trigger; 166 of its values predate the blind-time fix and are too low.

## License

Code: MIT License, see `LICENSE`. From MuJoCo Menagerie (Franka Emika Panda), under the Apache License 2.0 (see
`code/assets/LICENSE`) and not under the MIT License: the robot meshes in `code/assets/`, and the MuJoCo models
`code/panda.xml` and `code/panda_ball.xml`, which are modified versions of Menagerie's `panda.xml` and `scene.xml`
(notice at the top of each file).
