# Phase 3 log

Plan: `results/PREREGISTRATION_phase3.md` (commit b38cc81). Below are the changes to the plan, then the progress,
newest last. The night runner (`code/phase3_run.sh`) appends its own lines to the progress list.

## Changes to the plan (all before any run)

- 2026-12-10 23:26, the user's changes:
  - **d_s range.** 0 to 0.10 m (was 0 to 0.05), so that VMC's 0.05 m sits in the middle. The first trial stays at
    0.05 m.
  - **First trial from VMC's project code.** The paper says its code is at rhys-newbury.github.io/projects/vmc/. That
    page links to no repository. It has one code block, under the heading "Mobile Manipulation using VMC" (a Fetch
    robot), and does not label the block as one of the paper's experiments. The page was read through the web-fetch
    tool on 2026-12-10. The block's values for the line-of-sight term:
    - `vision_collision_damper(..., di=0.3, ds=0.2, xi=1.0, ...)`, with the comment "Create line of sight object
      between camera and object": damper gain 1.0 (zeta of eq. 11), influence distance 0.3 m, stopping distance 0.2 m.
    - `Q[-1, -1] *= w_lambda(et, 1000.0, 3.0)    # Slack self-occlusion`, with `w_lambda` returning
      `alpha * np.power(et, gamma)`: alpha = 1000, gamma = 3 (eq. 17).
    - `et = np.sum(np.abs(eTep[:3, -1]))`: the L1 norm of the end-effector-to-target translation. The paper writes
      ‖e‖.

    The new first trial uses these values; all of them lie inside the ranges:

    | Parameter | First trial | From |
    |---|---|---|
    | zeta | 1.0 m/s | the code's xi |
    | d_i | 0.30 m, so d_i − d_s = 0.25 m | the code's di |
    | gamma | 3 | the code's gamma |
    | w = alpha · 0.1^gamma | 1.0, the lower end of its range | the code's alpha 1000 |
    | d_s | 0.05 m | the paper; the code's 0.2 m lies outside the range |

    Two notes:
    - The code's alpha is relative to the other weights of its own QP, so it does not carry over to the scale of this
      cost. The search covers w from 1 to 10⁵.
    - ‖e‖ stays the Euclidean distance, as preregistered from the paper, not the code's L1 norm.
  - **Report.** The 95% CI is given next to every equivalence label (§5 C), together with the 90% CI the label rests on.
- **Output folders.** As in Phase 2: the new scripts write straight into their `results/` folders, and quick
  smoke-test runs go outside `results/`.

- **Night commands** (2026-12-10 23:40). The search nights run with `--until 32` and `--until 64`, not `--trials 32`. These stop
  when the study holds that many finished (complete or pruned) trials. In normal runs this is the same 32 trials per
  night, and an interrupted night can be resumed with the same command without going past 64.

## Progress

- 2026-12-10 23:40 **Options added, defaults unchanged.**
  - The options:
    - `fast_mppi.MPPI` / `mppi.MPPI`: `vmc`, `vmc_gamma`, `zeta`, `d_s`, `d_i`;
    - `run_grasp` approach `"vmc"`;
    - `tune_vis.py`: `--family vmc` and `--until`;
    - `identity_check.py --out`.
  - New scripts: `vmc_test.py` and `phase3_run.sh`.
  - Checks in one process:
    - With the term off, the new kernel equals the committed one bit for bit, in costs and states, at w_vis 0, 50
      and 127.7.
    - With the term on, the kernel matches a separate numpy implementation of the preregistered formula (largest
      relative difference 3.4e-14). This was tested on three parameter sets, each with 64 rollouts × 30 steps.
  - Identity check: 5 of 5 existing rows rerun identical in all 17-18 compared columns
    (`results/identity_check_phase3/comparison.txt`).
- 2026-12-10 23:40 **Smoke tests** (`--quick`, written outside `results/`, not used for any choice):
  - `tune_vis.py --family vmc` ran 2 trials × 4 cases, then the selection on seed 2: 16 runs, 185 s. The first trial
    ran with exactly the logged values (w 1, gamma 3, zeta 1, d_s 0.05, d_i − d_s 0.25).
  - `vmc_test.py` ran 2 runs. The first-contact columns are filled.
  - No errors or exceptions.
- 2026-12-10 23:40 step 1: start tune_vis.py --family vmc --until 32 --hours 24 --search-only
- 2026-12-11 11:24 step 1: end tune_vis.py --family vmc --until 32 --hours 24 --search-only (exit 0)
- 2026-12-11 12:11 step 2: start tune_vis.py --family vmc --until 64 --hours 24 --search-only
- 2026-12-11 19:47 step 2: end tune_vis.py --family vmc --until 64 --hours 24 --search-only (exit 0)
- 2026-12-11 20:01 **Rendering backend.** All of Phase 3 runs with `MUJOCO_GL=glfw`, inherited from `~/.bashrc` (line 122).
  Phases 1-2 ran with `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1`.
  - This covers the identity check, the smoke tests, tuning nights 1-2, and the selection and the test, which are
    started the same way.
  - The launch commands set no rendering variable. `tune_vis.py` sets egl only when `MUJOCO_GL` is unset
    (`os.environ.setdefault`).
  - Night 2's processes were checked directly: `/proc/<pid>/environ` shows `MUJOCO_GL=glfw` and `DISPLAY=:1`. The earlier
    steps were launched the same way, from the same profile.
  - Check, 2026-12-11 before night 2. Six night-1 runs (trial 0, seed 0) were rerun with the tuner's own worker code
    (`init_worker`, `run_one`):
    - 3 static balls and 3 moving balls (2 rolling, 1 turntable);
    - once with glfw and once with egl on device 1.
    - Under both, all 6 were identical to `results/tuning_vmc/runs.csv` in all 13 compared columns (every recorded
      column except `wall_s` and `error`).
- 2026-12-11 20:05 **Night 3 runner** (`code/phase3_night3.sh`), in the preregistered order (§3, §5 A, §6):
  1. the selection (`phase3_run.sh 3`);
  2. a commit of `selection.csv`, `summary.txt`, `best_params.json` and this log, so the winner is committed before any
     test run;
  3. the pre-run numbers (`code/vmc_prerun.py`), committed alone;
  4. the test (`phase3_run.sh 4`);
  5. a commit of `results/vmc/vmc.csv`, `night3.out` and this log.
  - Every commit is pushed, and its hash and the push's exit code are logged here.
  - The chain stops at the first failed step or commit, so the test cannot start before both commits.
  - `phase3_run.sh` now exits with its script's exit code (before, it always exited 0).
  - **Pre-run term: a detail §5 A leaves open.**
    - The frozen rule's p is computed for each triggered run from its blind time.
    - It is averaged over each case's triggered runs, then over the cases, as one arm of `paper_numbers.contrast`.
    - The frozen rule is fitted as in `paper_numbers.main`. Checked against `paper_numbers.txt`: model C p_max 1.000,
      sigma 4.446 mm, delta_perp 16.295 mm; IMM growth e0 1.30 mm, v 0.45 mm/s, a 13.76 mm/s², s 1.13.
  - Motion groups of the tuning cases, from `paper_numbers.groups`:
    - acceleration: a = 5/7 μ_r g with each case's fixed μ_r; turntable v²/r;
    - counts: 16 static, 57 rolling a > 0.0247, 7 rolling low, 24 turntable.
  - Tested before the launch, outside `results/` and not used for anything:
    - `vmc_prerun.py` on stand-in data (night 2's runs of one trial);
    - the commit function, in a throwaway repository.
- 2026-12-11 20:05 step 3: start tune_vis.py --family vmc --validate-only
- 2026-12-11 23:21 step 3: end tune_vis.py --family vmc --validate-only (exit 0)
- 2026-12-11 23:21 night 3: commit 61309ec, Phase 3 selection: 12 candidates x 208 runs; best_params.json, before any test run (push exit 128)
- 2026-12-11 23:22 night 3: commit b4377ee, Phase 3 pre-run numbers, before any test run (push exit 128)
- 2026-12-11 23:22 step 4: start vmc_test.py
- 2026-12-11 23:51 step 4: end vmc_test.py (exit 0)
- 2026-12-11 23:51 night 3: commit 21f718c, Phase 3 test runs: 185 paper and 272 fresh runs (push exit 128)
- 2026-12-12 00:41 **Night 3: the pushes failed; when the commits reached GitHub.**
  - The three night-3 commits were made locally, in order: 61309ec, the selection (2026-12-11 23:21:50); b4377ee, the
    pre-run numbers (23:22:06); 21f718c, the test (23:51:35). The test started at 23:22, after both earlier commits.
  - All three pushes failed: "Could not resolve host: github.com" (exit 128, `tuning_vmc/night3.out`). The machine had
    no internet connection.
  - The three commits reached GitHub together, in one push from this clone, at 2026-12-12 00:13:16 (20dae34 -> 21f718c).
    Source: GitHub's push record (`gh api repos/AlaaHussein608/blind-time-grasping/activity`: 21:13:16 UTC), which
    agrees with the local reflog of origin/main.
  - So GitHub's timestamps do not show that the selection and the pre-run numbers came before the test. The commit
    dates GitHub displays are set by this machine, and GitHub received all three commits 22 min after the test ended.
    The order rests on the local commits only.
  - The preregistration itself (b38cc81) reached GitHub at 2026-12-10 23:06:17, before any Phase 3 run. The identity
    check wrote its `comparison.txt` at 23:36:08. The smoke tests used the plan change of 23:26. The first search trial
    started at 23:40:44 (`tuning_vmc/vmc.db`, which stores UTC).
    - The user's changes to the plan (03e4b1c, committed 23:26:30) reached GitHub at 23:40:25, with 6d3c43b. That was
      after the identity check and the smoke tests, and 19 s before the first search trial.
  - **Deviation: the chain went on after each failed push.** The runner entry above says that every commit is pushed
    and that the chain stops at the first failed step or commit. `commit()` in `phase3_night3.sh` stopped only on a
    failed commit. A failed push was logged, and the chain continued.
- 2026-12-12 01:44 **Exploratory analyses (not preregistered), asked for after the Phase 3 report.** `phase3_explore()` in
  `paper_numbers.py`; `paper_numbers.txt` lines 830-896, lines 1-829 unchanged. The data block of `phase3()` moved into
  `p3_runs()`, and its output is unchanged.
  1. First-attempt success given the measured error at the trigger, frozen model C, per set and method. The paper
     baseline and V1 runs are in sample: they equal rule.csv's 'baseline IMM' and 'V1 IMM' runs, which model C was fitted
     on.
  2. e_p0, e_v0, blind time, e_trig and e_trig − e_p0 per method, accelerating balls, paired per case. TCP speed and ball
     distance at the start of the blind phase are not logged in the test CSVs, so they are not reported.
