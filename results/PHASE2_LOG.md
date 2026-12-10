# Phase 2 log

Plan: `results/PREREGISTRATION_phase2.md` (commit 43cc829). Below: changes to the plan, then progress, newest last.
The night runner (`code/phase2_run.sh`) appends its own lines to the progress list.

## Changes to the plan (all before any run)

- 2026-12-10, the user's answers to the open questions:
  - **Exp. 1, 85 mm.** Runs, labelled "simulated hand widened beyond the Franka Hand's 80 mm". Only the tolerance
    changes: finger geometry, gripper force and controller are those of the other openings. The closing travel grows
    with the opening, as it does at every opening.
  - **Paper cases.** The 37 `tune_vis.HELD_CASES`, seeds 3-7.
  - **Exp. 2.** F and M as defined. The analysis states that F also changes the estimate at the start of the blind
    phase (e_p0, e_v0), not only the forecast during it.
  - **Exp. 4b.** As proposed: matched finger model; reference: Exp. 1's 70 mm IMM runs.
  - **Report.** The width of every 95% CI is given next to each met or not met.
- **Identity check.** The column `placed` of the older CSVs is not compared, because the current code no longer
  writes it (README, code evolution). Every other column except `wall_s` is compared.
- **Exp. 3.** Rounding:
  - turntable speeds are rounded to 4 decimals and radii to 3;
  - rolling resistance mu_r is rounded to 6 decimals;
  - a case is redrawn until its rounded acceleration stays in its own stratum, so each stratum holds exactly one case.
- **Output folders.** The new scripts write straight into their `results/` folders. Quick smoke-test runs go elsewhere
  (`--out`).

## Progress

- 2026-12-10 14:17 **Options added, defaults unchanged.**
  - The options: `core.FINGER`; `run_grasp.TARGET`, with `vision.Vision(kf2=...)`; `tune_vis.RUN_KW`.
  - Identity check: 5 of 5 existing rows rerun identical in all 17-18 compared columns
    (`results/identity_check/comparison.txt`).
- 2026-12-10 by 14:23 **Checks in one process.**
  - The fingers hold 70.0, 80.0 and 85.0 mm for 0.5 s at the three settings.
  - `PandaFK`, the MPPI kernel and the posture selector all model the finger at opening / 2.
  - F CV, M IMM: the target carries an acceleration in 80 of 85 updates; the first 5 come before the parallel IMM is
    ready.
  - F IMM, M CV: no update carries an acceleration.
  - The parallel IMM gives accelerations of the same size as the default IMM (90th percentiles 0.049-0.067 m/s² on
    three paper cases).
- 2026-12-10 14:23 **Smoke tests** (`--quick`): `delta_matched.py` (4 runs), `mechanism.py` (4) and `near_threshold.py`
  (6) all ran without errors, and the first-contact columns are filled.
- 2026-12-10 14:24 night 1: start delta_matched.py
- 2026-12-10 16:46 night 1: end delta_matched.py (exit 0)
- 2026-12-10 16:46 night 1: start mechanism.py
- 2026-12-10 17:12 night 1: end mechanism.py (exit 0)
- 2026-12-10 17:12 night 1: start near_threshold.py
- 2026-12-10 17:50 night 1: end near_threshold.py (exit 0)
- 2026-12-10 by 18:35 **Night 1 complete.**
  - `delta_matched.csv` 3330 rows (30 cells × 111), `mechanism.csv` 370 (2 × 185), `near_threshold.csv` 600 (6 × 100).
    No run is duplicated or missing.
  - 38 runs ended with `RuntimeError('no IK goal')` (28, 7, 3). They are recorded as failures (ok 0, no grasp time).
    The same exception occurs in every earlier result set (e.g. 8 of 1110 runs in `delta.csv`, 12 of 925 in
    `rule.csv`); `paper_numbers.py` lists it under Limitations.
  - Run time 3 h 26 min (estimate 5.0 h, upper bound 6.9 h).
  - The results are in commit b4670a6 (on GitHub), together with the drafts `conditions.py` and `neverblind_rerun.py`,
    not yet tested at that point.
- 2026-12-10 18:34 **Night-2 checks in one process.** V1 IMM, `turn_c0.45,0_r0.25_s0.1_a90_1`, seed 3, a fresh worker
  per condition:
  - nominal: the `rule.csv` row is reproduced (blind 0.4459999999999509);
  - refresh: the target is refreshed every 20 ms (81 refreshes; nominal 42, every 40 ms). Time in `Target.update`
    0.58 s per run (nominal 0.31 s);
  - calib: the camera carries `draw_calib(default_rng(3))`;
  - latency: 0.08 s, both in the camera and in the blind time;
  - fps15: a frame every 67 ms (nominal 33 ms);
  - height2.5: the model camera, the MPPI, the posture selector and `vision.CAM_H` are all at 2.5 m; e_p0 1.5 mm;
  - Exp. 6: all 166 never-blind rows with blind < 0.04 s map to a case of `final.CASES` (166 distinct case × seed).
- 2026-12-10 18:37 **Smoke tests** (`--quick`, written outside `results/`):
  - `conditions.py` with all five conditions (20 runs), `delta_matched.py --refresh` (4) and `neverblind_rerun.py` (2)
    ran without errors or exceptions. The scripts are unchanged since b4670a6.
  - Night 2 added to `phase2_run.sh`: Exp. 4a, 4b, 5, 6, in priority order.
  - Expected run time about 2.5 h: the reference rows' `wall_s` sum to 2.43 h over 4 workers (night 1 took 1.02 times
    its sum), and the extra target refreshes add about 0.3 s per run.
- 2026-12-10 18:38 night 2: start conditions.py refresh
- 2026-12-10 19:01 night 2: end conditions.py refresh (exit 0)
- 2026-12-10 19:01 night 2: start delta_matched.py --refresh
- 2026-12-10 19:23 night 2: end delta_matched.py --refresh (exit 0)
- 2026-12-10 19:23 night 2: start conditions.py calib latency fps15 height2.5
- 2026-12-10 20:54 night 2: end conditions.py calib latency fps15 height2.5 (exit 0)
- 2026-12-10 20:54 night 2: start neverblind_rerun.py
- 2026-12-10 20:59 night 2: end neverblind_rerun.py (exit 0)
- 2026-12-10 21:12 **Night 2 complete.**
  - The four steps ended with exit 0; run time 2 h 21 min (estimate about 2.5 h).
  - `refresh.csv` 370 rows (2 cells × 185), `refresh_delta/delta_matched.csv` 555 (5 × 111), `sensitivity.csv` 1480
    (8 × 185), `neverblind_rerun.csv` 166. No run is duplicated, missing or unexpected.
  - 11 runs ended with `RuntimeError('no IK goal')`: 3 in `refresh_delta`, 8 in `sensitivity`, none in the other two.
  - One `RuntimeWarning` (divide by zero, `core.py:207`), printed during the latency baseline IMM cell. The division is
    reached only when the squared acceleration underflows to 0 while `av < 0`. Then `-av / 0` is +inf and `np.minimum`
    keeps tau, so the target is the zero-acceleration limit. The line is unchanged since ce9d787; night 1 printed no
    such warning.
