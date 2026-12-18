# Phase 4 log

Plan: `results/PREREGISTRATION_phase4.md`. Below are the changes to the plan, then the progress, newest last.
`code/phase4_run.sh` appends its own lines to the progress list.

## Changes to the plan

None so far.

## Progress

- 2026-12-18 Preregistration written. The predicted values and pre-run numbers come from `phase4.py --predict`, which
  only reads existing CSVs. No Phase 4 run has started.
- 2026-12-18 11:50 Preregistration committed as 6b413c3 and pushed (exit 0). GitHub's push record (`gh api repos/AlaaHussein608/blind-time-grasping/activity`) shows a2ee3d2 -> 6b413c3 at 2026-12-18T08:50:18Z (11:50:18 local), before any Phase 4 run.
- 2026-12-18 11:50:33 start: python3 identity_check.py --out ../results/identity_check_phase4
- 2026-12-18 11:50:50 end (exit 0): python3 identity_check.py --out ../results/identity_check_phase4
- 2026-12-18 11:50:50 start: grep -q ^5 of 5 rows identical ../results/identity_check_phase4/comparison.txt
- 2026-12-18 11:50:50 end (exit 0): grep -q ^5 of 5 rows identical ../results/identity_check_phase4/comparison.txt
- 2026-12-18 11:50:50 start: python3 phase4.py --identity
- 2026-12-18 11:51:01 end (exit 0): python3 phase4.py --identity
- 2026-12-18 11:51:01 start: python3 phase4.py --quick --workers 2 --out /tmp/claude-1000/s/775838558838/scratchpad/p4/smoke
- 2026-12-18 11:51:15 end (exit 0): python3 phase4.py --quick --workers 2 --out /tmp/claude-1000/s/775838558838/scratchpad/p4/smoke
- 2026-12-18 11:51:15 start: python3 phase4.py
- 2026-12-18 12:21:23 end (exit 0): python3 phase4.py
- 2026-12-18 12:21:28 results: commit 860a9bd, push exit 0
- 2026-12-18 12:22 GitHub's push record shows 6b413c3 -> 860a9bd at 2026-12-18T09:21:27Z (12:21:27 local). 729 runs, no duplicates; 3 runs with 'no IK goal'. Analysis waits for the authors' OK.
- 2026-12-18 Analysis, as §2-3 of the preregistration define it: `phase4()` in `paper_numbers.py`, a new last section
  whose output fills lines 981-1260 of `paper_numbers.txt`. Before the change, the unchanged script reproduced the old
  `paper_numbers.txt` byte for byte. After it, lines 1-980 are identical (`cmp`).
  - Every check: A 2 of 4 met (A2 and A4 not met), B 5 of 8 met (B2, B5 and B8 not met), C1 equivalent (met). The
    pre-run number lay inside the CI in 2 of 4.
  - At family-wise 5% (Holm), B2, B5 and B8 become met; A2 and A4 stay not met.
  - Exploratory, not preregistered (asked for after the runs): oracle − VMC-like on the fresh set, clean grasps, paired
    per case, in `phase4_explore()`.
- 2026-12-18 Fig. 3 redrawn with the Phase 4 runs, at the authors' request: (a) VMC-like on all four motions of the final
  set, (b) a fresh-set panel with the never-blind camera and the oracle. `fig3_p4_rates()` and `figure_values_p4()` in
  `paper_numbers.py` print its values in a new last section, lines 1261-1322 of `paper_numbers.txt`; lines 1-1260 are
  identical (`cmp`). The other figures are unchanged (md5).
