# Phase 2 preregistration: new simulation runs

Written 2026-12-10, before any Phase 2 run, and committed on its own. Results are compared with the numbers below and
reported as met or not met. Any change to this plan is entered in `results/PHASE2_LOG.md` with its reason before the
affected runs.

## 0. Common rules

**Code.**
- No existing CSV or summary in `results/` is changed. Each experiment has a new script in `code/` and a new folder in
  `results/`.
- Every code change sits behind an option whose default keeps the current behaviour.
- Proof of no change: after the changes, 5 existing rows are rerun with the defaults. They must be identical in every
  column except `wall_s`. The rows, all recorded after the blind-time fix:
  - one `rule.csv` V1 IMM turntable row;
  - one `rule.csv` baseline CV rolling row;
  - one `delta.csv` CV row at h 0.06;
  - one `sweep.csv` IMM row at h 0.10;
  - one `fresh.csv` V1 static row.
- Each step is committed.

| Option (default = current behaviour) | Default | Experiment |
|---|---|---|
| `core.FINGER`: the finger opening the simulation starts at and the controller models (`Sim.reset`, `PandaFK`, `PostureSelector._fk`; now hard-coded at core.py:139, 254, 350) | 0.04 m | 1, 4 |
| `run_grasp.TARGET`: the motion model of the MPPI target. `None` = as the camera filter (now); `"cv"` = straight line; `"imm"` = with the acceleration of an IMM run on the same frames (new `vision.Vision(kf2=...)`) | `None` | 2 |
| `tune_vis.RUN_KW`: extra keyword arguments for `run_grasp.run` (`latency`, `calib`) | `{}` | 5 |

Some settings are not code changes: the new scripts set module values and model arrays at worker start.
- Exp. 4: `core.T_SELECT = core.T_CTRL`, so the target is refreshed every 20 ms tick.
- Exp. 5: `vision.FPS = 15`; `vision.LATENCY = 0.08` together with `RUN_KW`; camera at 2.5 m (`vision.CAM_H`, the
  model's overhead camera, `core.CAM`).
- Exp. 1, 85 mm only: the finger joint range and the gripper command range of the model (see the open question in
  Exp. 1).

**Outcomes.**
- `ok`: clean grasp (lifted, no unwanted contact; retries allowed).
- `ok1`: `ok` at the first attempt.
- The rule predicts `ok1` of a *triggered run*, i.e. a run with a grasp trigger (blind time recorded). The prediction
  uses the run's blind time T_b: the trigger time minus the capture time of the last accepted frame that had reached the
  filter.

**Rule, frozen** (`rule_model.py` on the current `results/`).

Success model C was fitted on `rule.csv` (non-oracle) plus `sweep.csv`, 1845 triggered runs: p_max 1.000, sigma 4.446 mm,
delta_perp 16.295 mm.

Error growth: the median e_trig is e0 + v T_b + a T_b^2 / 2, with log-normal spread s.

| Growth fit | CV: e0 [mm], v [mm/s], a [mm/s²], s | IMM: e0, v, a, s |
|---|---|---|
| natural occlusion (`rule.csv`) | 2.10, 15.69, 0.00, 1.16 | 1.30, 0.45, 13.76, 1.13 |
| 80 mm sweep (`sweep.csv`) | 2.23, 3.25, 31.19, 1.07 | 1.30, 0.00, 13.61, 1.03 |

A triggered run's prediction is `RM.p_success_tb(T_b, growth, delta, C)`. The sweep-type runs (Exp. 1 and 4b) use the
sweep growth, as test 4 does. The others use the natural-occlusion growth, as test 3 does.

**Two kinds of prediction.**
- *Pre-run*: the numbers in this file, computed from the blind times of the matching existing runs. Each experiment
  names the runs it uses.
- *Conditional*: the same frozen model applied to the blind times of the new runs.

Met or not met is judged on the conditional prediction, because the rule claims success *given* T_b and does not
predict T_b. The report also says whether each pre-run number falls inside the CI.

**Estimators** (one per number):
- *Rate* (`ok1` of triggered runs, or `ok` of all runs): pooled over the runs. 95% CI: percentile bootstrap over cases
  (`RM.case_boot`, 2000 resamples, seed 0).
- *Difference between two arms* (method, condition, filter or model):
  - paired per case: the case's mean over its runs in arm B minus that in arm A, then the mean over cases;
  - 95% CI: bootstrap over cases (`paper_numbers.boot_ci`, 20 000 resamples, seed 0);
  - test: Wilcoxon signed-rank with `zero_method="zsplit"` (pratt and wilcox printed alongside).

  For `ok1` of triggered runs, a case's value is the mean over its triggered runs. A case without a triggered run in
  one of the two arms is dropped, and the number dropped is reported.
- *Prediction quality*: as in tests 3 and 4. The Brier score of the rule is compared with a constant guess at the
  observed rate; AUC and mean predicted vs observed are also reported.

**Met criteria.**

| Prediction | Met when |
|---|---|
| a value | it lies inside the 95% CI of its estimate |
| zero | the CI contains 0 |
| "> 0" | the CI's lower bound is above 0 |
| "≤ 0" | not refuted, i.e. the CI does not lie entirely above 0 |
| Brier | the rule's Brier score is below the constant guess |

There are several dozen checks at 95%, so a few misses are expected by chance. The report gives the count of checks
met and not met.

**Cases.** "Paper cases" means the 37 cases of `tune_vis.HELD_CASES` (28 free balls including 5 at rest, plus 9
turntables). Runs on them use seeds 3-7, as `rule.csv` and the ablation do (185 runs per configuration), unless
another seed range is given.

## 1. Finger tolerance with the finger model matched (priority 1)

**Question.** When the opening changes, so does the tolerance delta = (opening − 60 mm) / 2. Does first-attempt success
then follow the rule, now that the controller's finger model matches the commanded opening? (`delta.csv` ran 70 mm
with the controller still modelling 80 mm.)

**Runs.** New script `delta_matched.py`, output in `results/delta_matched/`.
- Openings 70, 75 and 85 mm, i.e. delta 5, 7.5 and 12.5 mm. Gripper command 255 × opening / 80 mm; `core.FINGER` =
  opening / 2.
- The rest as `delta.py`:
  - baseline (DBPF) controller, REOBSERVE on;
  - see-through camera, blind below TCP height h ∈ {0, 0.03, 0.06, 0.10, 0.15} m;
  - CV and IMM filters;
  - the 37 paper cases, seeds 3-5.
- 1110 runs per opening, 3330 in all.
- 80 mm reference: the `sweep.csv` rows at the same h and seeds. Its finger model is already 40 mm.

**Analysis**, per opening × filter:
- a. `ok1` of triggered runs, over all runs and per T_b bin. The bins are `paper_numbers.T_BINS`: 0-0.4, 0.4-0.6,
  0.6-0.8, 0.8-1.0, 1.0-1.2 and >1.2 s. Observed (case CI) vs predicted (sweep growth, model C at the new delta).
- b. Headline test as in test 4: Brier vs a constant guess; AUC.
- c. Blind-time limit at the opening's own delta, fitted on the new runs (`RM.limit`), vs the sweep's prediction.
- d. 70 mm, matched vs `delta.csv` (unmatched), paired per case (mean over h and seeds). Compared on `ok1` of all runs
  and on `ok`, per filter.

The primary checks are a (all triggered runs), b and c for each opening × filter: 18 checks. The 36 per-bin checks
are secondary.

**Pre-run predictions.** First-attempt success of triggered runs, from the blind times of the 80 mm sweep at the same
heights and seeds (509 CV and 511 IMM triggered runs).

| Filter, delta (opening) | All | 0-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 | 1.0-1.2 | >1.2 s |
|---|---|---|---|---|---|---|---|
| CV, 5 mm (70) | 0.35 | 0.58 | 0.40 | 0.30 | 0.22 | 0.16 | 0.06 |
| CV, 7.5 mm (75) | 0.47 | 0.75 | 0.53 | 0.41 | 0.31 | 0.22 | 0.09 |
| CV, 10 mm (80, fit data) | 0.55 | 0.85 | 0.63 | 0.50 | 0.38 | 0.28 | 0.12 |
| CV, 10 mm (80), *observed* | 0.51 | 0.82 | 0.55 | 0.37 | 0.40 | 0.52 | 0.16 |
| CV, 12.5 mm (85) | 0.61 | 0.89 | 0.69 | 0.56 | 0.44 | 0.33 | 0.14 |
| IMM, 5 mm (70) | 0.54 | 0.68 | 0.59 | 0.52 | 0.44 | 0.37 | 0.18 |
| IMM, 7.5 mm (75) | 0.70 | 0.85 | 0.77 | 0.69 | 0.59 | 0.50 | 0.26 |
| IMM, 10 mm (80, fit data) | 0.80 | 0.94 | 0.86 | 0.79 | 0.69 | 0.60 | 0.32 |
| IMM, 10 mm (80), *observed* | 0.82 | 0.92 | 0.89 | 0.86 | 0.74 | 0.72 | 0.21 |
| IMM, 12.5 mm (85) | 0.84 | 0.97 | 0.91 | 0.84 | 0.75 | 0.66 | 0.37 |

- **Blind-time limits.** The limit is where the median error reaches delta. From the sweep growth, with 95% CI:

  | delta | CV | IMM |
  |---|---|---|
  | 5 mm | 0.33 s [0.18, 0.43] | 0.74 s [0.64, 0.85] |
  | 7.5 mm | 0.49 s [0.34, 0.61] | 0.95 s [0.83, 1.10] |
  | 12.5 mm | 0.71 s [0.58, 0.94] | 1.28 s [1.12, 1.47] |
  | 10 mm, for reference | 0.61 s | 1.13 s |

- **Check d.** The rule predicts 0, because success depends only on the error at the trigger and on delta.
- **Context.** `delta.csv` (70 mm, finger model 80 mm) observed 0.35 for CV and 0.62 for IMM, against 0.35 and 0.54
  predicted from its own blind times (test 4).

**Time.** 1.1 h per opening. 70 + 75 mm take 2.2 h; 85 mm adds 1.1 h.

**Open question, 85 mm.** The Franka Hand opens at most 80 mm:
- finger joint range 0-0.04 m (`panda.xml`:21);
- gripper command 0-255 = 0-40 mm per finger.

85 mm needs both ranges widened in the simulation: a hand that does not exist.
- Proposal: run it, labelled as such.
- Alternatives: drop it, or use 77.5 mm (delta 8.75 mm) instead.

## 2. Mechanism 2×2 (priority 2)

**Question.** With V1, the IMM helps. Is that because of its forecast during the blind phase (the rule's mechanism),
or because of the acceleration in the MPPI target model?

**Factors.**
- *F*, the filter whose estimate the controller uses: CV or IMM. That estimate sets the trigger, the grasp pose and the
  start of the MPPI target; during the blind phase it is a pure forecast.
- *M*, the motion model of the MPPI target over its horizon (`propagate_target`):
  - CV = straight line;
  - IMM = with the IMM's acceleration and its stop rule.
- Today M follows F.

**Runs.** V1 cost on, REOBSERVE on, the 37 paper cases × seeds 3-7: 185 runs per cell.

| Cell | Source |
|---|---|
| F = CV, M = CV | existing: ablation `V - R` (= `rule.csv` `V1 CV`) |
| F = IMM, M = IMM | existing: ablation `V I R` (= `rule.csv` `V1 IMM`) |
| F = CV, M = IMM | new (`mechanism.py`, `results/mechanism/`). An IMM runs on the same frames; only its acceleration is used. |
| F = IMM, M = CV | new (`mechanism.py`, `results/mechanism/`) |

The two new cells take 370 runs.

**Analysis.**
- `ok1` per cell (triggered runs and all runs), and `ok` per cell.
- Main effect of F: per case, the mean over M of IMM minus CV. Main effect of M and the interaction likewise, paired
  per case.
- Conditional rule prediction per cell.

**Pre-run predictions.** These use the natural-occlusion growth. The blind times for the F = CV cells come from
`V1 CV`, and those for the F = IMM cells from `V1 IMM`.

| Quantity | Predicted |
|---|---|
| `ok1` of triggered runs, F = CV (either M) | 0.51 |
| `ok1` of triggered runs, F = IMM (either M) | 0.76 |
| main effect of F | +25.7 points |
| main effect of M | 0 |
| interaction | 0 |

The observed diagonal, which is fit data: 0.44 (F = M = CV) and 0.78 (F = M = IMM).

**Time.** 0.6 h.

## 3. Acceleration near the threshold, and static balls (priority 3)

**Question.** The threshold rule says V1's gain over the baseline changes sign at a = 2 delta / T_b² = 0.0247 m/s²
(`fresh.py`). The probabilistic rule takes no acceleration input; it says the gain follows the blind-time reduction.
Which is right? And why does V1 lose on static balls?

**Runs.** New script `near_threshold.py`, output in `results/near_threshold/`.
- Baseline vs V1, IMM, REOBSERVE on, seeds 3-5.
- New generator seeds 4051-4053, never used before (tuning used 2027-2029, fresh 4041-4044).

| Group | Cases |
|---|---|
| Turntables | 40: 20 with a log-uniform in [0.005, 0.0247] m/s², 20 in [0.0247, 0.06] (one per equal-log stratum). Radius 0.15-0.30 m; speed sqrt(a r), i.e. 0.03-0.13 m/s; centre placed as in `strat_turn`. |
| Rolling balls | 40: a = 5/7 mu_r g in the same strata (mu_r 0.0007-0.0086). Start and direction as in `strat_free` (0.3-0.7 m from the base axis, path ≥ 0.25 m from it). Speed 0.1-0.3 m/s, at least 1 s in reach. |
| Static balls | 20: 0.3-0.7 m from the base axis, one per 18° sector. 10 free balls at rest (mu_r 0.002-0.02) and 10 kinematic balls. |

This gives 100 cases × 2 methods × 3 seeds = 600 runs. Each run also logs its first robot-ball contact: time,
controller state and robot body.

**Analysis.**
- Groups: static; 0.005-0.0247; 0.0247-0.06. Turntable and rolling are pooled, and also reported separately.
- V1 − baseline in `ok`, paired per case, with CI and zsplit.
- V1 − baseline in `ok1` of triggered runs, against the conditional prediction.
- Static balls: failures per method, by class:
  - *bump*: ball touched before the trigger, or by a non-finger link;
  - *other contact*: self or ground;
  - *timeout*: no trigger;
  - *miss*: trigger, no lift, no unwanted contact.

  For bumps, the controller state and the robot body at the first contact are also reported.

**Predictions.**

| Group | Threshold rule, gain in `ok` | Probabilistic rule, gain in `ok1` of triggered runs (pre-run) | Existing runs, `ok` gain [95% CI] (fit data) |
|---|---|---|---|
| static | ≤ 0 | +13.0 points | −15.3 [−26.2, −3.2], 34 cases |
| 0.005 ≤ a ≤ 0.0247 | ≤ 0 | +23.1 points | +0.0 [−27.3, +27.3], 11 cases |
| 0.0247 < a ≤ 0.06 | > 0 | +15.3 points | +31.4 [+20.7, +42.1], 60 cases |

- The probabilistic rule's pre-run numbers use the blind times of the existing paper and fresh runs in the same group.
- The two rules disagree on static balls. V1 shortens the median T_b on static balls from 1.04 to 0.70 s, so the
  probabilistic rule predicts a gain even though nothing moves.
- Static failures in the existing runs: every extra V1 failure was a bump. Paper: 6 bumps for V1 vs 0 for the baseline.
  Fresh: 17 vs 9 bumps, 4 vs 4 timeouts. There were no misses. Expected: the same pattern.

**Time.** 1.1 h.

## 4. Target refreshed every tick (priority 4)

**Question.** Today the target is refreshed at 25 Hz (`T_SELECT` 1/30 s on 20 ms ticks) and is not aged between
refreshes. Does that cost grasps, especially at delta = 5 mm?

**Runs.** `core.T_SELECT = T_CTRL`, so the target is refreshed every 20 ms.
- a. Baseline IMM and V1 IMM, 37 paper cases × seeds 3-7: 370 runs (`conditions.py`, `results/refresh/`). Reference:
  `rule.csv` `baseline IMM` and `V1 IMM`.
- b. The delta = 5 mm test with IMM: 70 mm, finger model matched as in Exp. 1, h and seeds as in Exp. 1: 555 runs
  (`delta_matched.py --refresh`). Reference: Exp. 1's 70 mm IMM runs.

**Analysis.**
- Paired change in `ok1` (triggered and all runs) and in `ok`, per method.
- Change in the V1 − baseline gain.
- Median e_trig.
- Conditional prediction.

**Prediction.** The rule has no refresh term: no change at equal blind time. Pre-run: 0 points for both methods and for
the gain in (a), and 0 in (b).

**Time.** 1.0 h, plus the extra posture-selector calls, measured in the smoke test.

## 5. Sensitivity (priority 5)

**Question.** Do V1's gain and the rule hold up under a calibration error, more latency, a slower camera and a lower
camera?

**Runs.** `conditions.py`, output in `results/sensitivity/`.
- Baseline IMM and V1 IMM, 37 paper cases × seeds 3-7, one condition at a time:
  - i. Camera calibration error: `calib = vision.draw_calib(rng(seed))`. The run seed is the `--calib-seed`, so both
    methods see the same error.
  - ii. Latency 0.08 s.
  - iii. Camera at 15 Hz.
  - iv. Camera at 2.5 m height.
- 4 × 370 = 1480 runs. Reference: the nominal rows of `rule.csv`.

**Analysis.** Per condition and method:
- `ok1` of triggered runs, and `ok`;
- change vs nominal, paired per case;
- V1 − baseline gain (paired per case, CI, zsplit);
- conditional prediction.

**Pre-run predictions.** These use the blind times of `rule.csv`. Nominal, fit data: predicted baseline 0.609, V1
0.762, gain +15.4; observed 0.549, 0.781, +23.2.

| Condition | Baseline | V1 | Gain |
|---|---|---|---|
| i. calibration error | −2.9 points | −6.2 points | +12.0 (−3.4) |
| ii. latency 0.08 s | 0 | 0 | +15.4 (0) |
| iii. 15 Hz | −0.8 points | −0.6 points | +15.5 (+0.1) |
| iv. 2.5 m | none | none | none |

- **i. Calibration error.** RMS bias at 0.5 m from the base axis for seeds 3-7: 5.0, 3.1, 2.4, 5.4 and 0.8 mm. The bias
  adds to the error at the trigger: the median error m becomes sqrt(m² + b²), with b at r = 0.5 m.
- **ii. Latency 0.08 s.** A triggered run's T_b is at least 0.08 s plus half a frame. Every nominal triggered run
  already has T_b ≥ 0.097 s, so the prediction is no change.
- **iii. 15 Hz.** The last frame is on average 1/60 s older.
- **iv. 2.5 m.** No pre-run number: the blind time can change either way with the view geometry. Judged on the
  conditional prediction only.

**Time.** 2.1 h.

## 6. Rerun of the 166 never-blind rows (priority 6)

**Question.** What are the correct blind times of the near-never-blind camera?

**Runs.** `neverblind_rerun.py`, output in `results/neverblind_rerun/`.
- The 166 `final.csv` rows with method never-blind and blind < 0.04 s. These were recorded before the blind-time fix.
- Same case, seed and settings (DBPF, IMM, `xray` 0.0): 166 runs.

**Analysis.**
- Every column except blind, e_p0, e_v0 and wall_s is compared with the original row.
- The corrected blind-time distribution of all 355 triggered never-blind runs (the 189 later rows plus the 166 new ones).

**Predictions.**
- The outcome columns are identical in all 166 runs (ok 148 of 166), because the fix changed only what is recorded.
- Every new blind time is ≥ 0.040 s.
- The median over the 355 runs rises from 0.059 s to about 0.13 s. (The 189 later rows: median 0.133 s, quartiles
  0.093-0.186 s.)

**Time.** 0.1 h.

## 7. Schedule and run time

**How the times are estimated.**
- The sum of `wall_s` of the matching existing runs (one worker per run) is divided by 4 workers.
- That is multiplied by 1.3. The ratio of README time to (sum of `wall_s` / 4) over the six paper experiments is
  1.08-1.78, median about 1.3; the upper bounds below use 1.8.
- `results/timing` (i7-6820HQ, 4 threads): MPPI median 11.4 ms and p99 15.4 ms per 20 ms tick. The experiments run numba
  with 1 thread per worker, so the CSV wall times are the better guide.

| Night | Content | Time (×1.3) | Upper bound (×1.8) |
|---|---|---|---|
| 1 | identity check (5 runs); smoke tests (a few runs per new script); Exp. 1 (70, 75 mm, then 85 mm if approved); Exp. 2; Exp. 3 | 5.0 h | 6.9 h |
| 2 | Exp. 4; Exp. 5; Exp. 6 | 3.1 h | 4.4 h |

Progress is logged in `results/PHASE2_LOG.md`.

**Analysis.** New sections in `paper_numbers.py` read the new folders. Figures that change are regenerated. The report
gives met or not met for every primary check, with numbers.
