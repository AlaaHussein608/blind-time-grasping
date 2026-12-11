#!/bin/bash
# Phase 3 night 3 (results/PREREGISTRATION_phase3.md, sections 3, 5 A and 6), in the preregistered order:
#   the selection (phase3_run.sh 3); its results committed, so best_params.json is committed before any test run;
#   the pre-run numbers (vmc_prerun.py), committed alone; the test (phase3_run.sh 4); its results committed.
# Each commit holds only the files listed and is pushed; its hash and the push's exit code go to results/PHASE3_LOG.md.
# Stops at the first failed step or commit, so the test never starts before the two commits.
#   setsid nohup ./phase3_night3.sh > ../results/tuning_vmc/night3.out 2>&1 < /dev/null &
cd "$(dirname "$0")"
LOG=../results/PHASE3_LOG.md
commit() {
  msg=$1
  shift
  git add -- "$@" && git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@" || exit 1
  git push -q origin main
  p=$?
  echo "- $(date '+%Y-%m-%d %H:%M') night 3: commit $(git rev-parse --short HEAD), $msg (push exit $p)" >> $LOG
}
./phase3_run.sh 3 || exit 1
commit "Phase 3 selection: 12 candidates x 208 runs; best_params.json, before any test run" \
  ../results/tuning_vmc/selection.csv ../results/tuning_vmc/summary.txt ../results/tuning_vmc/best_params.json $LOG
python3 vmc_prerun.py || exit 1
commit "Phase 3 pre-run numbers, before any test run" ../results/PREREGISTRATION_phase3_prerun.md
./phase3_run.sh 4 || exit 1
commit "Phase 3 test runs: 185 paper and 272 fresh runs" ../results/vmc/vmc.csv ../results/tuning_vmc/night3.out $LOG
