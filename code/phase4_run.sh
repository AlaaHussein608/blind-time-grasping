#!/bin/bash
# Phase 4 runs (results/PREREGISTRATION_phase4.md, section 5), in the preregistered order. Started only after the commit
# of the preregistration has reached GitHub. Stops at the first failed step:
#   1. identity check: the 5 rows of identity_check.py (all 5 identical) and the 3 rows of phase4.py --identity;
#   2. smoke test (phase4.py --quick, written to the folder given as $1; not used for any choice);
#   3. the 729 runs (phase4.py);
#   4. commit of the results (only the files listed) and push; the hash and the push's exit code go to the log.
# Each step's start and end go to results/PHASE4_LOG.md.
#   mkdir -p ../results/phase4 && ./phase4_run.sh SMOKE_DIR > ../results/phase4/run.out 2>&1
cd "$(dirname "$0")"
LOG=../results/PHASE4_LOG.md
step() {
  echo "- $(date '+%Y-%m-%d %H:%M:%S') start: $*" >> $LOG
  "$@"
  rc=$?
  echo "- $(date '+%Y-%m-%d %H:%M:%S') end (exit $rc): $*" >> $LOG
  [ $rc -eq 0 ] || exit $rc
}
step python3 identity_check.py --out ../results/identity_check_phase4
step grep -q "^5 of 5 rows identical" ../results/identity_check_phase4/comparison.txt
step python3 phase4.py --identity
step python3 phase4.py --quick --workers 2 --out "$1"
step python3 phase4.py
FILES="../results/phase4/phase4.csv ../results/phase4/run.out ../results/identity_check_phase4 $LOG"
git add -- $FILES && git commit -q -m "Phase 4 runs: VMC-like on the 37 kinematic final cases (185), never-blind and oracle on the fresh set (544)" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || exit 1
git push -q origin main
p=$?
echo "- $(date '+%Y-%m-%d %H:%M:%S') results: commit $(git rev-parse --short HEAD), push exit $p" >> $LOG
exit $p
