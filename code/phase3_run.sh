#!/bin/bash
# Phase 3 runs (results/PREREGISTRATION_phase3.md), one step per call. The start and end of each step are appended to
# results/PHASE3_LOG.md; the scripts' own output goes to stdout; the exit code is the script's. Calling step 1, 2 or 4
# again resumes it; step 3 starts over.
#   1, 2: search nights (the study grows to 32, then 64 trials); 3: the selection; 4: the test (after the pre-run file)
#   mkdir -p ../results/tuning_vmc && nohup ./phase3_run.sh 1 > ../results/tuning_vmc/night1.out 2>&1 &
cd "$(dirname "$0")"
case $1 in
  1) s="tune_vis.py --family vmc --until 32 --hours 24 --search-only" ;;
  2) s="tune_vis.py --family vmc --until 64 --hours 24 --search-only" ;;
  3) s="tune_vis.py --family vmc --validate-only" ;;
  4) s="vmc_test.py" ;;
esac
echo "- $(date '+%Y-%m-%d %H:%M') step $1: start $s" >> ../results/PHASE3_LOG.md
python3 $s
rc=$?
echo "- $(date '+%Y-%m-%d %H:%M') step $1: end $s (exit $rc)" >> ../results/PHASE3_LOG.md
exit $rc
