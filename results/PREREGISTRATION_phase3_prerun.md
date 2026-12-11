# Phase 3 pre-run numbers

Written 2026-12-11 23:22 by `code/vmc_prerun.py`, after the selection and before any test run (`PREREGISTRATION_phase3.md` §5 A). Reported, not judged.

- Winner (`results/tuning_vmc/best_params.json`): trial 9; w 62.74, γ 1.748, ζ 0.4969 m/s, d_s 0.006023 m, d_i 0.2127 m; mean score per run 0.7609 on the tuning cases × seeds 2-3.
- Frozen rule, fitted as in `paper_numbers.main`: model C p_max 1.000, sigma 4.446 mm, delta_perp 16.295 mm, delta 10 mm; IMM natural-occlusion growth e0 1.30 mm, v 0.45 mm/s, a 13.76 mm/s², s 1.13.
- Each number: the rule term of the winner's 208 selection runs in the motion group, minus the rule term of the existing baseline (A1-A4) or V1 (A6-A9) runs of the test set in that group (`final.csv`: 37 paper cases × seeds 3-7; `fresh.csv`: 136 fresh cases × seeds 3-4).
- Rule term: the frozen rule's predicted first-attempt success from each triggered run's blind time; the mean over each case's triggered runs, then over the cases.
- Groups: `paper_numbers.groups`. Tuning cases: rolling friction a = 5/7 μ_r g with the case's fixed μ_r; turntable v²/r.

| ID | Comparison | Set, group | Pre-run [pts] | Selection runs: term (cases, runs) | Test-set runs: term (cases, runs) |
|---|---|---|---|---|---|
| A1 | VMC-like − baseline | paper, accelerating, pooled | +14.7 | 0.758 (75, 148) | 0.611 (29, 132) |
| A2 | VMC-like − baseline | paper, turntable | +12.7 | 0.716 (24, 48) | 0.589 (9, 42) |
| A3 | VMC-like − baseline | paper, rolling, a > 0.0247 | +15.7 | 0.778 (51, 100) | 0.621 (20, 90) |
| A4 | VMC-like − baseline | fresh, accelerating, pooled | +16.4 | 0.758 (75, 148) | 0.594 (79, 155) |
| A5 | VMC-like − baseline | fresh, constant speed | none | no constant speed tuning cases | |
| A6 | VMC-like − V1 | paper, accelerating, pooled | -0.8 | 0.758 (75, 148) | 0.766 (28, 130) |
| A7 | VMC-like − V1 | paper, turntable | -3.9 | 0.716 (24, 48) | 0.755 (8, 40) |
| A8 | VMC-like − V1 | paper, rolling, a > 0.0247 | +0.8 | 0.778 (51, 100) | 0.770 (20, 90) |
| A9 | VMC-like − V1 | fresh, accelerating, pooled | -0.3 | 0.758 (75, 148) | 0.761 (79, 156) |
| A10 | VMC-like − V1 | fresh, constant speed | none | no constant speed tuning cases | |
