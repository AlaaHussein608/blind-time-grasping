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
