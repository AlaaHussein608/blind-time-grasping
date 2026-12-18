# Phase 4 preregistration: the runs that complete the design

Written 2026-12-18, before any Phase 4 run.

## 0. Question and common rules

**Question.** Two parts of the design were never run (paper, Section VIII-A):
- VMC-like on the 37 kinematic cases of the final set (constant and varying speed);
- the never-blind camera and the oracle on the fresh set.

Phase 4 runs them with the settings of the existing runs. It then checks the predictions of §3 against them.

**Rules.**
- No existing CSV or summary in `results/` changes, and nor does any existing script in `code/`.
  - New scripts: `code/phase4.py` and `code/phase4_run.sh`.
  - New results: `results/phase4/` and `results/identity_check_phase4/`.
- Lines 1-980 of `paper_numbers.txt` do not change.
  - The analysis is a new last section of `paper_numbers.py`, and its output starts at line 981.
  - `cmp` compares lines 1-980 before and after.
- **Proof of no change.** Before the runs, the identity check reruns 8 existing rows. They must be identical in every
  column except `wall_s`; if any row differs, no run starts.
  - The 5 rows of `identity_check.py`, written to `results/identity_check_phase4/comparison.txt`.
  - 3 rows of `phase4.py --identity`, which rerun the three methods of Phase 4 with its worker and run function: the
    first VMC-like row of `vmc.csv`, the first row of `neverblind_rerun.csv` and the first oracle row of `final.csv`.
- **Order.** The runs start only after this file has reached GitHub (§5). Progress is logged in
  `results/PHASE4_LOG.md`.
- **Definitions.** Outcomes (`ok`, `ok1`, triggered run), the frozen rule and the estimators are those of
  `PREREGISTRATION_phase2.md` §0 and `PREREGISTRATION_phase3.md` §5, unless this file says otherwise.

## 1. Runs

| Part | Method | Cases | Seeds | Runs | Run function and settings | Compared with |
|---|---|---|---|---|---|---|
| 1 | VMC-like | the 37 kinematic cases of the final set (`final.CASES[:37]`): 23 at constant speed, 5 static, 9 at varying speed | 3-7 | 185 | `final.run_final`, as `vmc_test.py` ran the paper cases: IMM, REOBSERVE on, the Phase 3 winner (`tuning_vmc/best_params.json`, trial 9) | baseline and V1 of `final.csv`, same cases and seeds |
| 2 | never-blind | the 136 fresh cases (`fresh.CASES`) | 3-4 | 272 | `final.run_final` with `final.METHODS["never-blind"]`: baseline controller, IMM, a camera that sees through the arm; acceleration column `a` as in `fresh.run_fresh` | baseline and V1 of `fresh.csv`, VMC-like of `vmc.csv`, same cases and seeds |
| 2 | oracle | the 136 fresh cases | 3-4 | 272 | `final.METHODS["oracle"]`: baseline controller with the true ball state | as for never-blind |

- 729 runs in all, written to `results/phase4/phase4.csv` with the columns of `vmc.csv`.
  - The `set` column holds `final-line` or `fresh`.
- Each run also logs its first robot-ball contact (time, controller state, robot body) through `near_threshold.init`,
  as the Phase 3 test did.
  - The hook only reads the contacts; the identity check shows that the outcomes do not change.
- **Coverage afterwards.**
  - With Phase 3's 185 runs, VMC-like covers all 74 final cases × seeds 3-7, as the other methods of `final.csv` do.
  - The never-blind camera and the oracle cover the fresh set, as the baseline, V1 and VMC-like do.

## 2. Groups and estimators

**Groups.** The groups are those of `paper_numbers.groups`, assigned per run, as in Phase 3 §5.

| Set | Group | Cases |
|---|---|---|
| final, kinematic cases | constant speed | 23 |
| final, kinematic cases | varying speed | 9 |
| final, kinematic cases | static | 5 |
| fresh | accelerating, pooled (turntable 24; rolling with a > 0.0247 m/s², 58) | 82 |
| fresh | constant speed | 24 |
| fresh | static | 24 |
| fresh | rolling with 0 < a ≤ 0.0247 m/s² | 6 |

**Estimators.** As in Phase 3:
- per-case paired differences, `boot_ci` (20,000 draws, seed 0), and Wilcoxon zsplit (pratt and wilcox are also
  printed);
- the "no IK goal" rule of `paper_numbers.compare`.
- The CI width is printed next to each verdict.

**First attempts.** `ok1` counts triggered runs only. A case enters only if each arm has a triggered run there. The
oracle records no blind time, so it has no triggered runs and no first-attempt check.

**Fewer than 10 cases.** A judged comparison that keeps fewer than 10 cases is reported as descriptive and not judged.
This is the rule of the paper's Section V-D.

**Never-blind blind times on the final set.** 166 never-blind rows of `final.csv` predate the blind-time fix. Their
`blind`, `e_p0` and `e_v0` are taken from `neverblind_rerun.csv` (Phase 2 Exp. 6), which reproduced their outcomes. The
new runs record blind times with the fixed code.

## 3. Checks and predictions

Each check has a predicted value fixed now and a decision rule. `python3 code/phase4.py --predict` computes every
number in this section from the existing CSVs, without simulating. Its output is pasted below.

**Frozen rule** (the Phase 2 §0 rule, unchanged):
- model C: p_max 1.000, σ 4.446 mm, δ⊥ 16.295 mm, δ = 10 mm;
- IMM natural-occlusion growth: e0 1.30 mm, v 0.45 mm/s, a 13.76 mm/s², s 1.13.

### A. First attempt (`ok1`, triggered runs): the frozen rule. 4 checks.

*Predicted value: the conditional prediction, as in Phase 3 §5 A.*
- The frozen rule is applied to each triggered run's blind time.
- The predicted p is then contrasted per case, in the same way as the outcome.
- **Met** if the conditional prediction lies inside the 95% CI.

*Pre-run numbers.* These are stated now and reported, not judged.
- Each is the rule term of the source runs minus the rule term of the comparison arm's runs in the test set.
- The source runs are the same method's existing runs in the same group of the other set.
- The rule term is the mean over the cases of each case's mean predicted p over its triggered runs (`vmc_prerun.term`).

| ID | Comparison | Test set, group (cases) | Pre-run [pts] | Source runs: term (cases, runs) | Comparison arm: term (cases, runs) |
|---|---|---|---|---|---|
| A1 | VMC-like − baseline | final, constant speed (23) | +8.1 | VMC-like, fresh: 0.737 (19, 34) | baseline, final: 0.656 (22, 108) |
| A2 | VMC-like − V1 | final, constant speed (23) | −8.0 | VMC-like, fresh: 0.737 (19, 34) | V1, final: 0.817 (22, 107) |
| A3 | never-blind − baseline | fresh, accelerating, pooled (82) | +33.5 | never-blind, final: 0.928 (31, 142) | baseline, fresh: 0.594 (79, 155) |
| A4 | never-blind − baseline | fresh, constant speed (24) | +31.6 | never-blind, final: 0.933 (23, 113) | baseline, fresh: 0.617 (20, 40) |

*Known before the runs.* On the final set's own never-blind runs, never-blind − baseline for first attempts was:
- accelerating, pooled: observed +41.0 points [+27.9, +53.8] over 29 cases; conditional prediction +31.8;
- constant speed: observed +0.9 points [−1.8, +3.6] over 22 cases; conditional prediction +27.7.

These numbers are not in `paper_numbers.txt` lines 1-980; `phase4.py --predict` prints them.
- At constant speed the rule over-predicted the gain on the final set, so A1 and A4 may fail.
- They are kept because Phase 3 judged the rule at constant speed (A5 and A10).
- First attempts of the never-blind camera against V1 and VMC-like are reported, not judged (D). Phase 3 already
  judged the rule on VMC-like − V1 (A6-A10).

### B. Clean grasps (`ok`, all runs): the same contrast on the other case set. 8 checks.

*Predicted value:* the same contrast, in the same motion group, measured on the other case set by the existing runs.
- For B1 and B2 the source is the fresh set.
- For B3-B8 the source is the final set. For B8 that means its accelerating cases, where VMC-like ran in Phase 3.

**Met** if the predicted value lies inside the 95% CI.
- The rule treats the predicted value as a fixed number. Its own 95% CI, from the source runs, is listed for reference.
- So a check can fail even when the two sets' effects do not differ beyond chance. The rule is stricter than a test of
  equal effects.

| ID | Comparison | Test set, group (cases) | Predicted [pts] | Source: set, group, 95% CI, cases |
|---|---|---|---|---|
| B1 | VMC-like − baseline | final, constant speed (23) | +6.2 | fresh, constant speed, [−6.2, +20.8], 24 (`paper_numbers.txt:664`) |
| B2 | VMC-like − V1 | final, constant speed (23) | −2.1 | fresh, constant speed, [−18.8, +14.6], 24 (`paper_numbers.txt:684`) |
| B3 | never-blind − baseline | fresh, accelerating, pooled (82) | +40.9 | final, accelerating, pooled, [+29.4, +52.3], 32 |
| B4 | never-blind − baseline | fresh, constant speed (24) | +4.3 | final, constant speed, [−0.9, +13.0], 23 |
| B5 | never-blind − baseline | fresh, static (24) | −4.0 | final, static, [−10.0, +0.0], 10 |
| B6 | oracle − never-blind | fresh, accelerating, pooled (82) | +4.4 | final, accelerating, pooled, [−5.0, +14.4], 32 |
| B7 | oracle − never-blind | fresh, constant speed (24) | +2.6 | final, constant speed, [−1.7, +7.0], 23 |
| B8 | never-blind − VMC-like | fresh, accelerating, pooled (82) | +7.2 | final (paper cases), accelerating, pooled, [−5.3, +19.1], 32 |

### C. Equivalence. 1 check.

| ID | Comparison | Test set, group (cases) | Predicted | Source |
|---|---|---|---|---|
| C1 | oracle − never-blind, `ok` | fresh, all (136) | equivalent; +3.0 points | final, all, [−1.4, +7.6], 74 (`paper_numbers.txt:27`) |

- TOST with a margin of ±10 points, as in Phase 3 §5 C. The 90% CI is the 5th and 95th percentiles of the same
  bootstrap draws.
- **Met** if the 90% CI lies strictly inside (−10, +10). The label (equivalent, different, inconclusive) is printed as in
  Phase 3.
- The paper's claim is that the never-blind camera came within 3.0 points of the oracle. On the final set the 95% CI,
  and so the 90% CI, lies inside the margin.

### D. Reported, not judged (no prediction)

**Final set.**
- Kinematic cases at varying speed (9) and static (5): VMC-like − baseline and VMC-like − V1, `ok` and `ok1`;
  descriptive.
- All 74 cases, and static over 10 cases: VMC-like − baseline, VMC-like − V1 and never-blind − VMC-like (`ok`). Half
  of their VMC-like runs come from Phase 3.
- TOST labels (±10) for VMC-like − V1: constant speed (23) and all 74 cases, as in Phase 3 C.
- Clean-grasp rates per method and motion, as in Fig. 3 and Table 1, with VMC-like now in all four motions.
- First contact of the VMC-like bumps; failure classes per method at constant speed and on static balls (bump, other
  contact, timeout, miss), as in Phase 3 §5 B.

**Fresh set.**
- Over all 136 cases: never-blind − baseline, oracle − baseline, and the share of the baseline-oracle gap that the
  never-blind camera recovers. The final set gives 20.5 of 23.5 points (`paper_numbers.txt:28-29`).
- never-blind − V1 and never-blind − VMC-like, `ok` and `ok1`; oracle − never-blind on static balls.
- The other groups: turntable, rolling with a > 0.0247 m/s², rolling with 0 < a ≤ 0.0247 m/s².
- Clean-grasp rates per method and group, with Wilson CIs.
- Failure classes and first contacts on static balls, as above.

**Both sets.**
- Median blind time and median e_trig per arm and group; "no IK goal" runs per arm.
- Logistic GEE odds ratios for B and C1, as in the robustness section.
- Holm-adjusted p over the 12 checks of A and B.
  - θ0 is the check's predicted value: the conditional prediction for A, the value of the table for B.
  - A check is not met at family-wise 5% if its Holm p < 0.05.

## 4. Analysis code

A new last section of `paper_numbers.py`, written after the runs as defined in §2-3. Lines 1-980 of
`paper_numbers.txt` must not change.

## 5. Order and run time

1. **After the authors' OK.**
   - Commit this file with `code/phase4.py`, `code/phase4_run.sh` and `results/PHASE4_LOG.md`, and push.
   - Check GitHub's arrival time (`gh api repos/AlaaHussein608/blind-time-grasping/activity`) and log it.
   - If the push fails, nothing runs.
2. **`code/phase4_run.sh`.** Each step's start and end go to the log. The script stops at the first failed step, so no
   run starts after a failed identity check. The steps:
   - the identity check (§0);
   - a smoke test (`phase4.py --quick`, written outside `results/`, not used for any choice);
   - the 729 runs;
   - a commit of `results/phase4/`, `results/identity_check_phase4/` and the log, then a push. The push's exit code goes
     to the log.
3. **The analysis** (§4).

**Run time.** Estimated as in Phase 3 §6: Σ `wall_s` of matching existing runs / 4 workers × 1.3, with an upper bound
of × 1.8.

| Part | Matching existing runs | Σ `wall_s` | Time | Upper bound |
|---|---|---|---|---|
| 1 | V1 on the 37 kinematic final cases | 0.65 h | 0.21 h | 0.29 h |
| 2 | fresh baseline (1.49 h), scaled by never-blind / baseline (8.2 / 14.4 s) and oracle / baseline (7.1 / 14.4 s) on the final set | 1.58 h | 0.51 h | 0.71 h |
| all | | | about 0.7 h | 1.0 h |

The identity check and the smoke test add a few minutes.

**Report.**
- Met or not met for the 12 checks of A and B and for C1, with numbers and CI widths.
- The items of D.
