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

## Progress

