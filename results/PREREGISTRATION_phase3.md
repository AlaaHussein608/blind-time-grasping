# Phase 3 preregistration: a VMC-like baseline

Written 2026-12-10, before any Phase 3 code change or run.

## 0. Question and common rules

**Question.** The paper's "ungated line-of-sight cost" (`final.py`, method `VMC-style`) keeps V1's cost on at every
height. VMC itself scales the penalty on its occlusion slack by the distance between the end effector and the target
(eq. 17 below), so its line-of-sight term fades near the target. Phase 3 adds a baseline that follows VMC's Sec. IV-B
and IV-D. It is tuned with at least the tuning budget V1's family had, and compared with V1 and the baseline.

**Rules.**
- No existing CSV or summary in `results/` is changed. New scripts go in `code/`, new results in new folders of
  `results/`.
- Every code change sits behind an option whose default keeps the current behaviour.
- Proof of no change: after the code changes, the 5 rows of Phase 2's identity check (`identity_check.py`) are rerun
  with the defaults. They must be identical in every column except `wall_s`. The comparison is written to
  `results/identity_check_phase3/`, so Phase 2's file stays as it is.
- Each step is committed. Progress is logged in `results/PHASE3_LOG.md`.
- Outcomes (`ok`, `ok1`, triggered run), the frozen rule, the estimators and the met criteria are those of
  `PREREGISTRATION_phase2.md` §0, unless this file says otherwise.

## 1. The VMC-like term

**Source.** K. He, R. Newbury, T. Tran, J. Haviland, B. Burgess-Limerick, D. Kulić, P. Corke, A. Cosgun,
"Visibility Maximization Controller for Robotic Manipulation", arXiv:2202.12557v1 [cs.RO], 25 Feb 2022,
https://arxiv.org/abs/2202.12557. The equations and quotes below were checked against the v1 PDF (pp. 3-5 and 7).

**What VMC does.** VMC solves a QP over the joint velocities q̇ and slack variables ε. Its objective is
(4a) ½(q̇ᵀΛ_q q̇ + εᵀΛ_ε ε) − (J_e^m)ᵀq̇_e − θδ_θ. Its constraints include (4e) ḋ_l(q̇) − ε_v ≤ ζ(d_l − d_s)/(d_i − d_s),
l = 1, ..., n, and (4h) ε_v ≥ 0.

*Sec. IV-B, self-occlusion avoidance.* The line of sight (LoS) runs from the camera frame to the target frame and is
treated as an extra linkage. For each robot linkage, the critical points p_a (on the robot) and p_v (on the LoS) are
the points closest to each other.
- (7) d = ‖p_a − p_v‖.
- (8) ḋ = n̂_avᵀ(ṗ_a − ṗ_v). Here n̂_av is "the unit vector pointing from p_a to p_v", so ḋ > 0 when the gap closes.
- (9) ṗ_a = J_a^v q̇.
- (10) ṗ_v = κJ_c^v q̇ + (1 − κ)ṗ_t, with κ = ‖p_v − p_t‖/‖p_c − p_t‖.
- (11) The velocity damper ḋ_l ≤ ζ(d_l − d_s)/(d_i − d_s):
  - d_s is the stopping distance;
  - d_i is "the influence distance at which the velocity damper becomes active";
  - ζ ∈ ℝ+ "adjusts the aggressiveness of the velocity damper";
  - "A separate constraint exists for each linkage."
- (12) The same constraint with (8)-(10) substituted and the slack ε_v added. In the paper's words: "This inequality is
  formulated as a soft constraint using the slack variable ε_v ∈ ℝ+, as the end-effector will eventually need to enter
  the LoS to the object when grasping it." One slack ε_v serves all linkages.

*Sec. IV-D, objective weighting.* The diagonal elements of Λ_ε are (17) λ(α, γ) = α‖e‖^γ, where ‖e‖ is "the
translational error between the end-effector and the target". The paper says: "By choosing γ > 0 for the diagonal
element corresponding to ε_v, the self-occlusion avoidance task is prioritized when the robot is far away from the
target, and the end-effector control task is prioritized when the robot is close to the target."

*Values the paper gives.*
- d_s = 5 cm. This comes from Sec. VI-B, the moving-object tracking experiment with a Panda and a static camera
  above the robot: "the 5 cm minimum distance restriction (d_s in Eq. 11) imposed between the end-effector and the
  LoS".
- No values for ζ, d_i, α or γ. Sec. V says: "Parameters for VMC are tuned separately for each scenario."
- The paper gives a project page with code (rhys-newbury.github.io/projects/vmc/). Not checked.

**The term here.** For each MPPI rollout k and step t, the term is added to the step cost c[k, t] in
`fast_mppi.rollout_cost`, in place of V1's term.
- *LoS:* V1's segment, from the camera (`core.CAM`) to the top of the forecast ball, p_tar[t] + R_BALL ẑ.
- *Gap* d_l,t (eq. 7): for each sphere l, the distance from its centre to the LoS segment minus its radius. This is
  the gap between the robot's surface and the LoS.
  - The spheres and radii are V1's (approach `"vis"`: the collision spheres, `mppi.py:29`). They stand in for VMC's
    linkages.
  - For comparison, V1's term penalises a gap below R_BALL + m_vis = 0.04 m.
- *Approach speed* (eq. 8): ḋ_l,t = (d_l,t−1 − d_l,t)/Δt, so ḋ > 0 when the gap closes.
  - Step −1 is the current configuration with the current ball estimate.
  - With the camera fixed, (10) reduces to ṗ_v = (1 − κ)ṗ_t. The finite difference contains this term through the
    forecast ball positions.
- *Slack:* ε_t = max(0, max over the spheres with d_l,t < d_i of [ḋ_l,t − ζ(d_l,t − d_s)/(d_i − d_s)]). This is the
  smallest ε_v that satisfies (12) for every sphere.
- *Cost:* ½ λ_t ε_t², the ε_v part of (4a), with λ_t = α‖e_t‖^γ (17).
  - ‖e_t‖ is the distance from the TCP to the forecast ball p_tar[t], the MPPI's position target. This stands for
    VMC's end-effector-target error.
  - The search uses w = α·(0.1 m)^γ, the weight at ‖e‖ = 0.1 m, so λ_t = w(‖e_t‖/0.1 m)^γ. It is the same function,
    with α and γ less entangled for the search.
- *When:* the term is on in the same controller states as V1's (TRACK, APPROACH, REOBSERVE; `run_grasp.py:401`).
  There is no height gate and no posture-selector term.

**Deviations from VMC, and why.**
1. MPPI has no constraints, so a cost on the sampled rollouts replaces the QP's soft constraint. ε_t is the smallest
   slack the rollout's motion allows, so the cost equals (4a)'s slack penalty at that slack.
2. ḋ comes from finite differences of d along the rollout, not from the Jacobian form (9)-(12), because the rollout
   gives positions. To first order it is the same quantity.
3. Spheres replace linkages. There is one slack per step for all spheres, as (12) has one ε_v.
4. The LoS ends at the top of the ball, as V1's does, not at the target frame. V1 and VMC-like then differ only in
   the form and the weight of the term.
5. Sec. IV-A (camera field of view) and IV-C (end-effector cone) are not used.
   - The camera here is fixed. VMC's own experiments with a static camera (Sec. V-A, V-B) also remove the camera
     joints.
   - The controller keeps its own grasp-orientation cost.
   - The other terms of (4a), manipulability and base orientation, are not added; the MPPI's own costs stay as they
     are.
6. The term is on only in TRACK, APPROACH and REOBSERVE, as V1's is.

## 2. Code (every default keeps the current behaviour)

| Option | Default | Use |
|---|---|---|
| `fast_mppi.MPPI` / `mppi.MPPI`: `vmc` and its parameters (γ, ζ, d_s, d_i) | off: V1's term as now | the VMC-like term |
| `run_grasp` approach `"vmc"`: as `"vis"` (collision spheres, no selector term, `W_VIS` = w), with the MPPI's `vmc` on | `"dbpf"` | every VMC-like run |
| `tune_vis.py --family vmc`: the space, first trial and selection of §3; folder `results/tuning_vmc/` | `vis2`, as now | tuning |
| `identity_check.py --out` | `results/identity_check` | identity check |

New script: `code/vmc_test.py`, writing `results/vmc/` (§4). Nothing touches V1 or the baseline. Their existing runs
are reused, not rerun; the identity check shows the code still reproduces them.

## 3. Tuning (tuning cases only)

**Tool.** `tune_vis.py`, as for V1's family:
- Optuna TPE: multivariate, 10 startup trials, seeded as now.
- Score per run = `ok`·(1 − 0.01 t_grasp). The trial value is the sum over runs, maximised.
- The 104 tuning cases (generator seeds 2027-2029) × seeds 0-1.
- Pruning: `MedianPruner(n_startup_trials=8)`, checked after the first seed.
- 4 workers.

**Budget.**
- 64 trials in one study: `--trials 32` on each of two nights, the second run resuming the study.
- The trial count is the budget. `--hours` is set so that it does not stop the search; if a night ends first, the
  next run resumes until trial 64.

**Space.** 5 parameters; V1's family also had 5.

| Parameter | Range | Scale | First trial |
|---|---|---|---|
| w = λ at ‖e‖ = 0.1 m | 1 to 10⁵ | log | 316.2 (log middle) |
| γ (eq. 17) | 0 to 4 | linear | 2 (middle) |
| ζ [m/s] (eq. 11) | 0.02 to 2 | log | 0.2 (log middle) |
| d_s [m] (eq. 11) | 0 to 0.05 | linear | 0.05 (the paper's value) |
| d_i − d_s [m] | 0.02 to 0.30 | linear | 0.16 (middle), so d_i = 0.21 m |

- The first trial is enqueued, as V1's family's hand-picked trial was.
- The paper gives only d_s; the other values start at the middle of their ranges.
- The first trial's α is 316.2 / 0.1² = 3.16·10⁴.

**Selection.**
- 12 candidates: the 11 best complete trials and the first trial. If the first trial is among the 11 best, the 12th
  best is added.
- Each candidate runs on the 104 tuning cases × seeds 2-3, which are new seeds for these cases: 208 runs per
  candidate, 2,496 in all.
- The winner is the candidate with the highest mean score per run.
- No paper or fresh case is used in the search or the selection.
- The winner is written to `results/tuning_vmc/best_params.json` and committed before any test run.

**VMC-like gets at least the tuning budget V1's family had.** V1 itself was hand-picked. Its family (approach `vis2`,
5 parameters) was searched with the same tool in two studies (`results/tuning_vis_night1/`, `results/tuning_vis/`):

| | V1's family | VMC-like |
|---|---|---|
| search trials | 2 × 32 = 64 (40 full, 24 pruned; 10,816 runs) | 64, same pruning rule |
| cases × seeds of the search | 104 tuning × 0-1 | 104 tuning × 0-1 |
| candidates validated | 12 (per study, the 5 best + trial 0), plus V1 and the baseline as references | 12 |
| runs per candidate | 111 (37 paper cases × seeds 0-2) | 208 (104 tuning cases × seeds 2-3) |
| validation runs in all | 1,776 (1,332 on candidates) | 2,496 |

V1's family was validated on the paper cases; VMC-like's selection does not use them.

## 4. Test runs

New script `vmc_test.py`, writing `results/vmc/vmc.csv`. Method `VMC-like`, IMM filter, the winner's parameters.
Each run also logs its first robot-ball contact (time, controller state, robot body), as `near_threshold.py` does.
- **Paper cases:** the 37 paper cases (`tune_vis.HELD_CASES`) × seeds 3-7, 185 runs, with `final.py`'s run function
  and settings. They are compared with the V1 and baseline runs of `final.csv` on the same cases and seeds.
- **Fresh cases:** the 136 fresh cases (`fresh.py`, generator seeds 4041-4044) × seeds 3-4, 272 runs, with
  `fresh.py`'s run function and settings. They are compared with the V1 and baseline runs of `fresh.csv`.

## 5. Analysis and predictions

**Groups.** Groups are those of `paper_numbers.groups`, assigned per run. A paper-case run's acceleration depends on
its seed, so a case can be in two groups; a case counts in a group if at least one of its runs does.

| Set | Group | Cases |
|---|---|---|
| paper | accelerating, pooled (turntable + rolling with a > 0.0247 m/s²) | 32 |
| paper | turntable | 9 |
| paper | rolling, a > 0.0247 | 23 |
| paper | static | 5 |
| fresh | accelerating, pooled | 82 |
| fresh | constant speed | 24 |
| fresh | static | 24 |

The other rows of `paper_numbers.EFFECT_GROUPS` are reported, not judged:
- paper: rolling low, 5 cases;
- fresh: turntable, 24; rolling with a > 0.0247, 58; rolling low, 6.

**Estimators.** As in Phase 2 §0:
- per-case paired differences, `boot_ci` (20,000 draws, seed 0) and Wilcoxon zsplit;
- the "no IK goal" rule of `paper_numbers.compare`.

The CI width is printed next to each verdict.

**A. First attempt (`ok1` of triggered runs): the frozen probabilistic rule. 10 checks.**

| ID | Comparison | Set, group |
|---|---|---|
| A1 | VMC-like − baseline | paper, accelerating pooled |
| A2 | VMC-like − baseline | paper, turntable |
| A3 | VMC-like − baseline | paper, rolling a > 0.0247 |
| A4 | VMC-like − baseline | fresh, accelerating pooled |
| A5 | VMC-like − baseline | fresh, constant speed |
| A6-A10 | VMC-like − V1 | the same five groups, in the same order |

*Prediction: the conditional prediction.*
- The frozen rule (Phase 2 §0, IMM natural-occlusion growth) is applied to each run's blind time.
- The paired contrast of the predicted p is taken as in `paper_numbers.compare`.
- The check is met when this prediction lies inside the 95% CI.

*Pre-run numbers, reported but not judged.*
- Each is the rule on the blind times of the winner's selection runs in the same motion group, minus the rule on the
  blind times of the existing baseline (or V1) runs of the test set in that group.
- They are written to `results/PREREGISTRATION_phase3_prerun.md` after the selection and committed alone before any
  test run.
- The tuning cases have no constant-speed group, so A5 and A10 have no pre-run number.

*Static balls:* the rule's numbers are reported, not judged. In Phase 2 (check 3.2) the static-ball loss came from
bumps, which the rule does not model.

**B. Clean grasps (`ok`, all runs), VMC-like − baseline. 2 checks.**
- B1, paper, accelerating pooled: > 0.
- B2, fresh, accelerating pooled: > 0.
- A check is met when the 95% CI's lower bound is above 0.
- Constant speed: reported.
- Static balls: descriptive only.
  - Failures per method by class, as in Exp. 3: bump (ball touched before the trigger, or by a non-finger link),
    other contact, timeout, miss.
  - For bumps, the controller state and robot body at the first contact.

**C. VMC-like − V1, clean grasps (`ok`): equivalence test. 9 results.**
- *Margin:* ±10 points, fixed now. This is less than half of V1's gain over the baseline on accelerating balls:
  +23.8 points on the paper cases and +25.6 on the fresh cases (`paper_numbers.txt:43` and `:187`).
- *TOST:* the 90% CI is the 5th and 95th percentiles of the same bootstrap draws as the 95% CI.
- *Labels:*
  - "equivalent": the 90% CI lies strictly inside (−10, +10);
  - "different": not equivalent, and the 95% CI excludes 0;
  - "inconclusive": neither.
- If the 90% CI is inside the margin and the 95% CI also excludes 0, the label is "equivalent" and the line says so.
- *Results:*
  - C1: paper, all 37 cases. C2: fresh, all 136 cases.
  - C3-C6: paper accelerating pooled, turntable, rolling a > 0.0247, static.
  - C7-C9: fresh accelerating pooled, constant speed, static.

**D. Reported, not judged.**
- Blind time and e_trig medians per arm and group.
- "No IK goal" runs per arm.
- VMC-like against the existing ungated cost (`final.csv`, method `VMC-style`) on the paper cases.
- Logistic GEE odds ratios for B and C, as in the robustness section.
- Holm-adjusted p over the 12 checks of A and B, as in the robustness section.
  - θ0 is the conditional prediction for A and 0 for B.
  - A B check is met at family-wise 5% if the estimate is > 0 and its Holm p < 0.05.

**Analysis code.** A new last section of `paper_numbers.py`. Lines 1-603 of `paper_numbers.txt` must not change.

## 6. Schedule and run time

**How the times are estimated.**
- Search and selection: the run time measured in V1's family's search. Σ `wall_s` was 31.8 h and 32.3 h per 32
  trials, about 8 h each with 4 workers; the mean `wall_s` was 21.3 s per run. The upper bound for a search night
  assumes no trial is pruned: 32 × 208 runs × 21.3 s / 4.
- Test: as in Phase 2 §7. Σ `wall_s` of the matching V1 runs (2.41 h) / 4 × 1.3, with an upper bound of × 1.8.

| Night | Content | Time | Upper bound |
|---|---|---|---|
| 1 | identity check (5 runs); smoke tests (`tune_vis.py --quick --family vmc`, `vmc_test.py --quick`; not used for any choice); search trials 1-32 | about 8 h | 9.9 h |
| 2 | search trials 33-64 | about 8 h | 9.9 h |
| 3 | selection (2,496 runs); then the pre-run file, committed alone; then the test (457 runs) | 3.7 h + 0.8 h | 4.8 h + 1.1 h |

**Report.** Met or not met for the 12 checks of A and B, with numbers and CI widths; the 9 equivalence labels; the
static-ball failure classes.
