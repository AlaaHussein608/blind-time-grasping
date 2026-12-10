#!/bin/bash
# Phase 2 runs (results/PREREGISTRATION_phase2.md), one night per call, experiments in priority order. The start and end
# of each script are appended to results/PHASE2_LOG.md; the scripts' own output goes to stdout. Calling it again resumes:
# cells already complete are skipped.
#   nohup ./phase2_run.sh 1 > night1.out 2>&1 &
cd "$(dirname "$0")"
case $1 in
  1) steps=("delta_matched.py" "mechanism.py" "near_threshold.py") ;;
  2) steps=("conditions.py refresh" "delta_matched.py --refresh" "conditions.py calib latency fps15 height2.5"
            "neverblind_rerun.py") ;;
esac
for s in "${steps[@]}"; do
  echo "- $(date '+%Y-%m-%d %H:%M') night $1: start $s" >> ../results/PHASE2_LOG.md
  python3 $s
  rc=$?
  echo "- $(date '+%Y-%m-%d %H:%M') night $1: end $s (exit $rc)" >> ../results/PHASE2_LOG.md
done
