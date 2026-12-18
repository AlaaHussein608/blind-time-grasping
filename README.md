# Grasping a moving ball through the blind phase: code and data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25377639.svg)](https://doi.org/10.5281/zenodo.25377639)

Code and result data for the paper *Grasping Moving Objects with One Fixed Camera: A Preregistered Simulation Study
of Self-Occlusion*. A Franka Panda in MuJoCo grasps a moving ball seen by one fixed overhead camera; during
the final approach the hand hides the ball (the blind phase). Every number and figure in the paper can be rebuilt
from `results/`, and every result can be re-simulated with the scripts in `code/`. Phase 1 is the original study;
Phases 2 and 3 are preregistered follow-up experiments, see
[Phases 2 and 3](#phases-2-and-3-preregistered-follow-up-experiments).

## Contents

```
README.md           this file
LICENSE             MIT License (the code in code/; the MuJoCo models and meshes from MuJoCo Menagerie keep their own
                    license, see License below)
requirements.txt    Python packages, exact versions used for the results
code/               simulation, controllers, experiments, figure scripts (run everything from here)
  assets/           Franka Panda meshes from MuJoCo Menagerie (Apache 2.0, see assets/LICENSE)
results/            the result data of every experiment in the paper (CSV per run + summary.txt);
                    paper_numbers.txt: every number of the paper, recomputed from these data;
                    PREREGISTRATION_phase2.md, PREREGISTRATION_phase3.md (+ _prerun.md): the plans of Phases 2 and 3;
                    PHASE2_LOG.md, PHASE3_LOG.md: plan changes, progress and deviations
figures/            the figures (PNG, 300 dpi, and PDF): paper_fig1-8 for the IEEE Access paper, the others for the first draft
```

### code/

| File | Role |
|---|---|
| `panda.xml`, `panda_ball.xml` | MuJoCo model: Panda, ground plane, ball (radius 0.03 m), overhead camera at (0, 0, 3) m; modified from MuJoCo Menagerie (Apache 2.0) |
| `core.py` | Constants, kinematics, grasp pose, reference velocity (DBPF Eq. 14), posture selector (TAM) |
| `mppi.py`, `fast_mppi.py`, `selfcol.py`, `selfcol_net.npz` | MPPI controller (numba kernel) with the self-collision network and the line-of-sight (visibility) costs: V1's height-gated hinge and the VMC-like term (both in `fast_mppi` only) |
| `vision.py` | Camera model (30 Hz, 40 ms latency, burst frame loss, calibration error), CV / IMM (CV + CTRA) filters, oracle and see-through camera |
| `run_grasp.py` | Grasp state machine (TRACK, APPROACH, GRASP, REOBSERVE, LIFT; RETURN when the ball leaves reach) and one simulation run, `run()` |
| `test_grasp.py` | The paper's 28 + 9 test-case starts and the turntable cases |
| `tune_vis.py` | Shared experiment code (`run_one`, case sets, metrics, McNemar, Wilson); Bayesian optimisation of the visibility terms; the first final test; `--family vmc`: search and selection of the VMC-like term (Phase 3) |
| `tune_base.py` | Camera-in-the-loop retune of the baseline's 11 MPPI weights (fairness check) |
| `ablate.py` | 8-configuration ablation: visibility cost x filter x REOBSERVE |
| `rule.py` | Blind-time rule measurements and the oracle |
| `rule_model.py` | The blind-time rule as a model: error growth with blind time, blind-time limits with bootstrap CIs, probability of a clean first-attempt grasp given the error at the trigger (no simulation) |
| `sweep.py` | Controlled blind-time sweep (see-through camera blinded below a TCP height) |
| `delta.py` | Prediction test: gripper opening 70 mm (finger tolerance 5 mm instead of 10 mm) |
| `final.py` | Final comparison over four ball motions, five methods |
| `fresh.py` | Baseline vs V1 on 136 new random cases |
| `paper_figs.py`, `blind_fig.py`, `rule_fig.py`, `sweep_fig.py` | Figure scripts |
| `paper_numbers.py` | Every number in the paper from `results/` (tests, CIs, Wilcoxon with the treatment of ties, limits, timing; the Phase 2 and 3 checks, GEE and Holm) -> `results/paper_numbers.txt`; also the rows of Fig. 6 and, in its last section, the values of the paper figures that no other section prints |
| `timing.py` | Controller timing (MPPI solve, whole tick, target refresh, lift planning) and joint tracking on the README runs -> `timing/` |
| `delta_matched.py` | Phase 2, Exp. 1 and 4b: the finger-tolerance test with the controller's finger model matched to the opening (70, 75, 85 mm); `--refresh`: target refreshed every tick |
| `mechanism.py` | Phase 2, Exp. 2: 2 x 2 of the camera filter (F) and the motion model of the MPPI target (M) |
| `near_threshold.py` | Phase 2, Exp. 3: V1 vs baseline on 100 new cases near the acceleration threshold and on static balls |
| `conditions.py` | Phase 2, Exp. 4a and 5: target refreshed every tick; calibration error, 80 ms latency, 15 Hz camera, camera at 2.5 m |
| `neverblind_rerun.py` | Phase 2, Exp. 6: rerun of the 166 never-blind runs recorded before the blind-time fix |
| `identity_check.py` | Reruns 5 existing rows to show that new options keep the earlier behaviour by default (Phases 2 and 3) |
| `vmc_prerun.py`, `vmc_test.py` | Phase 3: the pre-run numbers, then the test of the VMC-like baseline on the paper and fresh cases |
| `phase2_run.sh`, `phase3_run.sh`, `phase3_night3.sh` | Night runners of Phases 2 and 3; they append start and end lines to the logs |

Each experiment script explains its design, its options and its outputs in the docstring at the top of the file;
`python3 <script>.py --help` prints its usage: the options, or for `paper_numbers.py` and the figure scripts the input
and output paths. The shell runners take the night or step number (see their first lines).

## Setup

All results were produced on Ubuntu 22.04 with Python 3.10 and the exact versions in `requirements.txt`, CPU only
(Intel i7-6820HQ, 4 cores; `results/timing/summary.txt`), rendering with EGL in Phases 1-2 and GLFW in Phase 3 (see
below). The figures in `figures/` were made with these versions (Matplotlib 3.10.9, DejaVu Sans);
another Matplotlib version or font changes the pixels, not the plotted values. The package was also checked with
Python 3.13, MuJoCo 4.0.1, NumPy 2.5.3, pandas 3.0.5 and Matplotlib 3.11.2 (smoke tests run). `frantik` (analytic
Franka IK) and `ompl` are installed from PyPI.

```
pip install -r requirements.txt
cd code
python3 final.py --quick --workers 2       # smoke test, about 10 min, writes final_quick/
```

Rendering: the experiment scripts set `MUJOCO_GL=egl` unless `MUJOCO_GL` is already set (through `tune_vis.py`, which
they import first; `timing.py` directly); `run_grasp.py` on its own defaults to `glfw` (`vision.py`), which needs a
display. Phases 1-2 ran with `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1`; Phase 3 ran with `MUJOCO_GL=glfw`, inherited from
the authors' shell (`results/PHASE3_LOG.md`, 2026-12-11 20:01). The two gave identical results where both were run:
the 5 identity-check rows (`results/identity_check/` with egl, `results/identity_check_phase3/` with glfw) and 6
Phase 3 tuning runs rerun under both (`results/PHASE3_LOG.md`). If EGL fails to start on a machine with several GPUs
or EGL devices, choose one with `MUJOCO_EGL_DEVICE_ID` (e.g. `MUJOCO_EGL_DEVICE_ID=1`). Software rendering (`osmesa`)
produces slightly different pixels, which can change borderline runs. Each experiment runs in a pool of
single-threaded worker processes (`--workers`, default 4).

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
- **first attempt**: ok with no retry. Phases 2 and 3 give its rate among the runs that triggered a grasp.
- **Seeds**: the tuning searches use seeds 0-1 and the validations seeds 0-2; all tests use seeds 3-7 (never used for
  any choice). Phase 2 uses seeds 3-5 (Exp. 1, 3, 4b) or 3-7 (Exp. 2, 4a, 5, 6); the VMC-like selection (Phase 3) uses
  seeds 2-3 of the tuning cases, never the test cases. For the 37 paper cases the rolling friction of a run is drawn
  from its seed; for the generated cases (tuning, fresh) it is part of the case. Either way all methods see the same
  balls.
- **Methods**: baseline = DBPF-style approach (`approach="dbpf"`); V1 = baseline + line-of-sight cost with the height
  gate (`approach="vis"`, weight 50, margin 0.01 m, gate 0.06-0.12 m); ungated = V1's cost without the gate (method
  value `VMC-style` in `final.csv`, printed "ungated line-of-sight cost"); VMC-like (Phase 3) = baseline + the
  line-of-sight velocity damper of VMC (He et al., arXiv:2202.12557) as a slack cost weighted by the distance to the
  target (`approach="vmc"`; parameters in `results/tuning_vmc/best_params.json`, definition in
  `results/PREREGISTRATION_phase3.md` §1); filter IMM unless stated; MPPI weights as in `fast_mppi`/`mppi` defaults.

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
python3 paper_numbers.py ../results                                              # every number -> results/paper_numbers.txt (~5 min)
python3 rule.py --summary ../results/rule                                        # rewrite a summary.txt from its CSV (every experiment script)
python3 paper_figs.py ../results ../figures paper                                # IEEE Access paper: figures/paper_fig1-8 (~1 min)
# first draft (figure numbers of the outline):
python3 paper_figs.py ../results ../figures                                      # Figs. 1, 4, 5, 6
python3 rule_fig.py ../results/rule/rule.csv ../figures/blind_rule                # Fig. 2 (limits as in paper_numbers.txt)
python3 sweep_fig.py ../results/sweep/sweep.csv ../results/rule/rule.csv ../figures/blind_sweep   # Fig. 3
python3 blind_fig.py ../results/tuning_test/test.csv ../figures/blind_time        # Fig. 7
```

The paper figures are 3.5 or 7.16 in wide with all text at 8.5 pt, so the text stays at 8 pt or more when LaTeX scales
them to the template's column (85.29 mm) or text width (177.53 mm). They plot only the result CSVs and numbers of
`paper_numbers.py`; `python3 paper_figs.py --help` lists the data of each one. Every value they plot is printed in
`results/paper_numbers.txt`: the values that no other section prints are in its "Figure values" sections. Fig. 3,
redrawn with the Phase 4 runs on 2026-12-18, is in the last one, "Figure values after Phase 4".
`paper_fig1` renders one simulated run
(MuJoCo; `figures/paper_fig1` was rendered with `MUJOCO_GL=glfw`, the default is EGL) and plots no number.

## Phases 2 and 3: preregistered follow-up experiments

Both phases were preregistered before any run: Phase 2 in `results/PREREGISTRATION_phase2.md` (48 primary checks), and
Phase 3, a VMC-like baseline, in `results/PREREGISTRATION_phase3.md` (12 checks and 9 equivalence labels; the pre-run
numbers are in `results/PREREGISTRATION_phase3_prerun.md`). `results/PHASE2_LOG.md` and `results/PHASE3_LOG.md` log
the changes to the plans, every run step, the deviations and when the commits reached GitHub. Every new option keeps
the earlier behaviour by default: before each phase, `identity_check.py` reran 5 existing rows, identical in every
compared column (`results/identity_check/`, `results/identity_check_phase3/`).

Run each command from `code/`. Unlike the Phase 1 scripts, these write into `results/` by default: the experiment
scripts resume there and skip the cells already complete, while `identity_check.py` and `vmc_prerun.py` overwrite
their files. To re-simulate without touching the committed data, give `--out DIR`; `tune_vis.py --family vmc` has no
`--out`, so run it in a copy of the package. The runners call the commands in the order below and append start and
end lines to the logs: `./phase2_run.sh 1` and `2`; `./phase3_run.sh 1` and `2`, then `./phase3_night3.sh` (the
selection, the pre-run numbers and the test, each followed by a commit and a push). Times are the logged run times,
4 workers.

| Experiment | Command | Output folder | Time |
|---|---|---|---|
| Phase 2, Exp. 1: finger tolerance at 70, 75, 85 mm, finger model matched | `python3 delta_matched.py` | `delta_matched/` | 2 h 22 min |
| Phase 2, Exp. 2: mechanism, filter x target model | `python3 mechanism.py` | `mechanism/` | 26 min |
| Phase 2, Exp. 3: near the acceleration threshold; static balls | `python3 near_threshold.py` | `near_threshold/` | 38 min |
| Phase 2, Exp. 4a: target refreshed every tick | `python3 conditions.py refresh` | `refresh/` | 23 min |
| Phase 2, Exp. 4b: the same at 70 mm | `python3 delta_matched.py --refresh` | `refresh_delta/` | 22 min |
| Phase 2, Exp. 5: calibration error, latency, frame rate, camera height | `python3 conditions.py calib latency fps15 height2.5` | `sensitivity/` | 1 h 31 min |
| Phase 2, Exp. 6: never-blind rerun | `python3 neverblind_rerun.py` | `neverblind_rerun/` | 5 min |
| Phase 3: search, night 1 (32 trials) | `python3 tune_vis.py --family vmc --until 32 --hours 24 --search-only` | `tuning_vmc/` | 11 h 44 min |
| Phase 3: search, night 2 (64 trials) | `python3 tune_vis.py --family vmc --until 64 --hours 24 --search-only` | `tuning_vmc/` | 7 h 36 min |
| Phase 3: selection, 12 candidates x 208 runs | `python3 tune_vis.py --family vmc --validate-only` | `tuning_vmc/` | 3 h 16 min |
| Phase 3: pre-run numbers | `python3 vmc_prerun.py` | `PREREGISTRATION_phase3_prerun.md` | < 1 min |
| Phase 3: test, 37 paper + 136 fresh cases | `python3 vmc_test.py` | `vmc/` | 29 min |

`paper_numbers.py` analyses both phases: the Phase 2 checks, the robustness analyses (logistic GEE, Holm), the Phase 3
checks, and the exploratory Phase 3 analyses, which are marked as not preregistered. The paper figures 5-8 plot
Phase 2 and 3 data; the first-draft figures do not.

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
    values. Phase 2 reran the 166 never-blind rows with the fix (`neverblind_rerun/`): all 166 were identical in every
    compared column (the fix changes only `blind`, `e_p0` and `e_v0`).
  - `fresh.py` first gave static rolling balls the acceleration 5/7 mu_r g; a ball at rest has a = 0. The column `a` of
    `results/fresh/fresh.csv` keeps the old value; `fresh.py`, `paper_numbers.py` and Fig. 6 set a = 0 for static balls.
  - Columns `e_p0`, `e_v0`, `e_trig` exist only in results produced after they were added (`rule/` onwards).
- **Options not used in the paper**: the filter `ctra` on its own (it is one of the two IMM models); `vis2` is the
  visibility variant with the posture-selector term (reported as a negative result).
- **Run logs.** `results/tuning_vmc/night1.out`, `night2.out` and `night3.out` are the console output of the Phase 3
  nights, kept unchanged because the logs cite them. They contain absolute paths from the authors' machine (in numba
  warnings).
- **Timestamps.** Each preregistration reached GitHub before any run of its phase. Some later commits reached GitHub
  only after the runs or analyses they precede: in Phase 2 the options, the night-1 scripts with the plan changes, the
  night-2 runner entry and both sets of analysis definitions; in Phase 3 the selection and the pre-run numbers, whose
  pushes failed. For these the order rests on the local commit times. Both logs give GitHub's arrival times.

## Known limitations

- Rarely (at most 1.9% of the runs of an experiment, 2.7% of one configuration, all methods) the lift cannot be planned
  after a grasp near the edge of reach (`RuntimeError: no IK goal`); such a run is recorded as a failure.
  `paper_numbers.txt` lists the share per experiment.
- The MPPI target and the posture selector are refreshed every 40 ms (`T_SELECT` = 1/30 s on 20 ms control ticks:
  25 Hz), and between refreshes MPPI uses the last target without ageing it (`core.Target.horizon`).
- Frame loss and pixel noise share one random-number stream, so loss sequences can differ between methods in the same
  case and seed: extra variance in the paired comparisons, no bias.
- The "near never-blind" camera (`xray=0.0`) is still blind once the TCP is at the ball's height: median 0.073 s
  (95% CI 0.073-0.086 s) before the trigger, over its 355 triggered runs after the Phase 2 rerun (`neverblind_rerun/`;
  `paper_numbers.txt`, Phase 2 Exp. 6). `final/final.csv` and `final/summary.txt` keep the values as recorded, 166 of
  them from before the blind-time fix (median 0.06 s).
- In REOBSERVE (a retry) the MPPI target is moved 0.15 m up and 0.15 m toward the robot's base (`run_grasp.py`,
  `H_REOBS`, `D_REOBS`). Both line-of-sight terms then keep clear the segment from the camera to this moved target, not
  to the ball (`fast_mppi.py`). This follows `results/PREREGISTRATION_phase3.md` §1 literally. It affects only runs
  that retry, for V1 and VMC-like alike.

## How to cite

If you use this code or data, please cite the paper and the archived release of this repository:

- A. Hussein and H. Saad, "Grasping Moving Objects with One Fixed Camera: A Preregistered Simulation Study of
  Self-Occlusion," [TODO: journal, year, and DOI once published].
- A. Hussein and H. Saad, *Grasping Moving Objects with One Fixed Camera: A Preregistered Simulation Study of
  Self-Occlusion* (code and data), version v1.1.0, Zenodo, 2026,
  doi: [10.5281/zenodo.25377639](https://doi.org/10.5281/zenodo.25377639).

Authors: Alaa Hussein (ORCID [0009-0009-6016-1002](https://orcid.org/0009-0009-6016-1002)) and Haidar Saad (ORCID
[0009-0009-1438-5056](https://orcid.org/0009-0009-1438-5056)), Manara University, Lattakia, Syria. The metadata of
the archived release are in `.zenodo.json`. The DOI refers to version v1.1.0 (commit 34b5d0b), which adds Phase 4
and is the version that the paper cites.

## License

Code: MIT License, see `LICENSE`. From MuJoCo Menagerie (Franka Emika Panda), under the Apache License 2.0 (see
`code/assets/LICENSE`) and not under the MIT License: the robot meshes in `code/assets/`, and the MuJoCo models
`code/panda.xml` and `code/panda_ball.xml`, which are modified versions of Menagerie's `panda.xml` and `scene.xml`
(notice at the top of each file).
