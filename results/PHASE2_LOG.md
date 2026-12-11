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

## Analysis definitions (Step 3), fixed 2026-12-10 21:19 before any check was computed

The runners printed only the ok counts per cell; no checked quantity had been computed. These fill the points the
preregistration leaves open.

1. **Primary checks.**
   - Exp. 1 names its 18. Exps. 2-6 name none, so every prediction with a stated criterion counts:
     - Exp. 2: 5 (`ok1` of the two new cells, main effects of F and M, interaction);
     - Exp. 3: 6 (threshold rule × 3 groups, probabilistic rule × 3);
     - Exp. 4: 4 (4a baseline, V1, change of the gain; 4b);
     - Exp. 5: 12 (4 conditions × baseline change, V1 change, gain);
     - Exp. 6: 3.
   - 48 in all.
   - Secondary (reported, not counted): Exp. 1 per-bin (36) and check d (4); the static failure pattern (Exp. 3);
     the other quantities of each Analysis list.
2. **Conditional prediction of a difference.** The same per-case contrast, computed with each triggered run's
   predicted probability in place of its outcome (same runs, same cases).
   - Growth: the sweep growth for Exp. 1 and 4b. Elsewhere, the natural-occlusion growth of the filter that makes the
     estimate (F in Exp. 2).
   - delta: (opening − 60) / 2 mm in Exp. 1, 5 mm in 4b, 10 mm elsewhere.
   - Exp. 5 i: each run's prediction adds its seed's calibration bias at r = 0.5 m in quadrature to the median
     error, as the pre-run number did.
   - Pre-run numbers are reported, with whether each lies inside the CI; they do not decide met / not met.
3. **Exp. 1b.** Met if the rule's Brier score is below that of a constant guess at the cell's own observed rate, as in
   test 4. The case-bootstrap CI (2000, seed 0) of the Brier difference is reported with its width.
4. **Exp. 1c.** Met if the sweep-growth limit at the opening's delta lies inside the 95% CI of the limit fitted on the
   new runs (`RM.limit`). It does not depend on the blind times, so the pre-run and conditional predictions are the
   same.
5. **Contrasts, paired per case** (`ok1` of triggered runs; a case needs a triggered run in every arm):
   - Exp. 2:
     - F = ½[(F IMM, M CV − F CV, M CV) + (F IMM, M IMM − F CV, M IMM)];
     - M likewise;
     - interaction = (F IMM, M IMM − F IMM, M CV) − (F CV, M IMM − F CV, M CV).
   - Exp. 4a, change of the gain: (V1 − baseline) with refresh minus (V1 − baseline) nominal.
   - Exp. 5, gain: V1 − baseline under the condition, against the predicted gain level.
6. **Exp. 6.**
   - i. Met if all 166 reruns equal their original rows in every column except blind, e_p0, e_v0, wall_s and
     placed. placed is not written by the current code, as in the identity check.
   - ii. Met if the smallest new blind time is ≥ 0.040 s − 1e-9 (float rounding).
   - iii. "About 0.13 s" is judged as a value: met if 0.13 lies inside the case-bootstrap 95% CI of the median of the
     355 corrected blind times.
7. **Static failure classes (Exp. 3)**, in this order:
   - no IK goal;
   - bump (ball_before_trigger or ball_other > 0);
   - other contact (self or ground);
   - timeout (no trigger);
   - miss.

   'no IK goal' is a class of its own because such a run records no trigger and would otherwise count as a timeout.
   "The same pattern" means: V1 has more bumps than the baseline, no more failures in any other class, and neither
   method has a miss.
8. **'no IK goal' (the user's request, 2026-12-10).**
   - Counted per arm of each comparison.
   - Where two arms differ by more than 2 such runs, the comparison is redone as a check. The redo leaves out every
     case × seed (× h) unit in which any arm ended with 'no IK goal'.
   - Such runs record no trigger, so comparisons on triggered runs already leave them out of their own arm.

## Analysis (Step 3)

- 2026-12-10 21:44 **Analysis done.**
  - `code/paper_numbers.py` has new Phase 2 sections at the end. They fill `results/paper_numbers.txt` lines
    252-517; lines 1-251 are unchanged. The table of all primary checks is at lines 459-507.
  - 48 primary checks: 40 met and 8 not met (3.2, 3.3, 3.6, 4.2, 4.3, 5.2, 5.4, 6.3). The pre-run number lies inside
    the CI in 29 of 34.
  - 'no IK goal' (definition 8): arms differ by more than 2 only in Exp. 2 (5, 5, 2 and 1 runs). The main effects of
    F and M and the interaction were redone without the 7 units; all three stay met (line 509).
  - Figures: none changes. No figure script reads a Phase 2 folder. `paper_figs.py`, rerun into a scratch folder,
    gives byte-identical PNGs.

### Deviations from the preregistration and the definitions

None in the 48 primary checks: each is computed as defined above. Changes and additions:

1. Exp. 6 i. The first scratch run of the analysis left `method` out of the compared columns. It is now compared, as
   definition 6 and the preregistration require. The result is unchanged: 166 of 166 identical.
2. Exp. 5. The change vs nominal in `ok` (all runs) is in the preregistration's Analysis list but was missing from the
   first scratch run; it is now reported. Exp. 5 states no prediction in `ok`, so these lines carry no verdict
   (lines 398, 402, 411, 415, 424, 428, 437, 441).
3. Added after the results were seen. These are labelled in the file and not counted:
   - Exp. 4a, outcome classes per method and the exact McNemar test, refresh vs nominal (lines 384-385). Added
     because 4.2 was not met, to see where V1 loses. With refresh, V1 IMM has 47 bumps vs 35; 4 runs were fixed and
     14 broken (p = 0.031).
   - Exp. 2, the median e_p0 next to e_v0 (line 318). The user asked for e_v0.
   - Exp. 6 iii, the median of the 189 later rows alone (line 454).
   - 'no IK goal' per Phase 2 run set (lines 510-517).

### Reading the verdicts (not deviations)

- 1b is judged on the point estimate, as definition 3 says. The CI of the Brier difference contains 0 in 5 of the 6
  cells; only at IMM 85 mm does it lie below 0.
- 5.4 misses by 0.1 points: the prediction is -1.6, the CI -1.5 to +9.3.
- 6.3: the 166 reruns have a median of 0.066 s, while the preregistration assumed they would resemble the 189 later
  rows (0.133 s).
- The static pattern (secondary) is not met only because V1 has one more timeout (4 vs 3). Every other extra V1
  failure is a bump, and there are no misses.
- The 48 checks are not corrected for multiplicity.

## Robustness analysis (the user's request), definitions fixed 2026-12-10 22:26 before any GEE or Holm number was computed

Added after the Step 3 analysis and not preregistered. The output goes after line 517 of `results/paper_numbers.txt`.

1. **GEE.** Logistic GEE (statsmodels 0.15.0):
   - logit link, clusters = case, exchangeable working correlation;
   - robust (sandwich) covariance, Wald 95% CI, odds ratio = exp(coefficient).

   Codes:
   - Two arms: one 0/1 term (V1 = 1).
   - 2x2 designs: ±1/2 codes for both factors and their product. A main effect is then the log odds ratio averaged
     over the other factor, and the product term is the ratio of the two simple odds ratios.

   Each GEE uses the same runs as the case-bootstrap comparison next to it: the same cases, and `ok1` of triggered
   runs where the bootstrap uses them.
2. **Comparisons.** V1 vs baseline in `ok` of all runs, unless stated otherwise:
   - paper cases (`final.csv`): all 74 cases, and each Fig. 6 group (`EFFECT_GROUPS`, paper rows);
   - fresh cases (`fresh.csv`): the groups accelerating (pooled), constant speed and static (`EFFECT_GROUPS`, fresh
     rows);
   - ablation 2x2 with REOBSERVE on (`- - R`, `V - R`, `- I R`, `V I R`): cost with CV, cost with IMM, and the
     interaction. Their case bootstrap (per-case means, `boot_ci`) is new and is printed with them;
   - Phase 2 Exp. 2: F, M and the interaction, in `ok1` of triggered runs (next to `paper_numbers.txt`:319, 321, 323);
   - Phase 2 Exp. 3, per group: `ok` of all runs and `ok1` of triggered runs (next to :330-350).
3. **Conclusion.** Read from each CI:
   - bootstrap: above 0, below 0, or containing 0 (an end at exactly 0 counts as containing it);
   - GEE: the odds ratio above 1, below 1, or containing 1.

   "Differs" means the two disagree. Under separation (an arm with no success or no failure) the odds ratio cannot be
   estimated, and it is reported as such.
4. **Holm.**
   - Each primary check with a bootstrap CI gets a two-sided bootstrap p-value, from the same draws as its CI:
     p = min(1, 2 min((#{θ* ≤ θ0} + 1)/(B + 1), (#{θ* ≥ θ0} + 1)/(B + 1))).
   - θ0 is the conditional prediction for value checks, and 0 for 1b, 3.1, 3.3 and 3.5.
   - B = 2000 for rates, Brier differences, limits and the median, and 20,000 for paired differences. With B = 2000 the
     smallest possible p is 2/2001, so after the adjustment such a check can only be significant at that minimum.
   - 6.1 and 6.2 are exact checks with no test, so the family is the other 46. Holm's step-down adjustment
     (statsmodels `multipletests`) runs over these 46.

   Verdicts at a family-wise 5%:
   - a value check is not met if its Holm p is below 0.05;
   - 3.1 and 3.3 are not met if the estimate is above 0 and the Holm p is below 0.05;
   - 3.5 is met if the estimate is above 0 and the Holm p is below 0.05;
   - 1b keeps its point-estimate rule.

- 2026-12-10 22:38 **Robustness analysis done.** It fills `paper_numbers.txt` lines 518-603; lines 1-517 are unchanged.
  - GEE vs case bootstrap: the conclusions agree in all 22 comparisons with an odds ratio. On the paper static balls the
    baseline succeeds in 50 of 50 runs, so the odds ratio cannot be estimated (separation, definition 3).
  - Holm over 46 checks: 2 of the 8 checks not met stay not met at a family-wise 5% (3.2, 6.3). The other six (3.3,
    3.6, 4.2, 4.3, 5.2, 5.4) do not.
    - 3.6 is borderline: Holm p 0.0504.
    - 6.3 passes only at the smallest p that 2000 draws allow (0.001 × 43 = 0.043).
  - In all 37 value checks, the unadjusted p is below 0.05 exactly where the 95% CI excludes the prediction.
  - No deviation from the definitions above. `requirements.txt` gains statsmodels==0.15.0, installed with numpy,
    pandas and scipy held at their versions.

- 2026-12-12 00:41 **The runner's exit code (found in Phase 3).** `code/phase2_run.sh` always exited 0, like `phase3_run.sh`
  before 20dae34. Its last command is the `echo` of the last step's end line, so the script's exit status was that of
  the echo, whatever the steps returned.
  - Each step's own exit code was captured (`rc=$?`) and logged above: all seven steps ended with exit 0.
  - Nothing used the runner's exit status. Each night was started by hand, and no step was chained to it.
  - Completeness was verified on the outputs instead (rechecked 2026-12-12):
    - Row counts as planned:
      - `delta_matched.csv` 3330 (30 cells × 111);
      - `mechanism.csv` 370 (2 × 185);
      - `near_threshold.csv` 600 (2 methods × 300);
      - `refresh.csv` 370 (2 × 185);
      - `refresh_delta/delta_matched.csv` 555 (5 × 111);
      - `sensitivity.csv` 1480 (8 × 185);
      - `neverblind_rerun.csv` 166.
    - No duplicated run key (case, seed and cell) in any of them.
    - The runner's stdout has no Traceback and no line with "error" or "exception":
      `~/Dynamic_Grasping/phase2_logs/night1.out` (62 lines) and `night2.out` (74 lines).
    - The only runs that ended in an exception are the 49 `no IK goal` runs listed above (28, 7, 3; 3, 8).

- 2026-12-12 02:35 **When the Phase 2 commits reached GitHub (found in the final check).** GitHub's push record
  (`gh api repos/AlaaHussein608/blind-time-grasping/activity`, converted from UTC to local time, UTC+3), against the
  local commit times and the run times logged above:
  - 43cc829, the preregistration: committed 14:00:58, on GitHub 14:08:56, before any run.
  - 508ff80 (the options and the identity check) and c5260d5 (the night-1 scripts, the runner, and this log with the
    changes to the plan): committed 14:24:29, on GitHub 14:34:36, about 10 min after night 1 started (14:24). The
    identity check ran at 14:17; its script and its result were committed together in 508ff80.
  - 890dab8, the night-2 runner entry and checks: committed 18:37:51, on GitHub 19:01:22, 23 min after night 2 started
    (18:38). The night-2 scripts themselves were already on GitHub: `conditions.py` and `neverblind_rerun.py` in
    b4670a6 (18:03:17), `delta_matched.py` in c5260d5. 890dab8 changed only `phase2_run.sh` (2 lines) and this log.
  - a6607a8, the analysis definitions: committed 21:19:33, on GitHub 21:47:59, in the same push as the analysis
    (99a3558, committed 21:47:57).
  - 02b7f04, the robustness definitions: committed 22:26:26, on GitHub 22:38:35, in the same push as the robustness
    results (2b7d7c2, committed 22:38:32).
  - For these steps GitHub does not show that the plan came before the runs or the analysis. The order rests on the
    local commit times and on this log; the commit dates that GitHub displays are set by this machine.
