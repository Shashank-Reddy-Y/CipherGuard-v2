#!/usr/bin/env bash
# Phase 5 local CPU chain (sequential; each step logs to results/logs/)
set -u
cd "$(dirname "$0")/../.."
source CipherGuard/Scripts/activate
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
run() { echo "=== $(date) START $*"; python "$@"; echo "=== $(date) END rc=$? $*"; }
run scripts/sanity_phase45.py                                        > results/logs/sanity_phase45.log 2>&1
run scripts/phase5_attribution.py notinject                          > results/logs/phase5_notinject.log 2>&1
run scripts/phase5_attribution.py batching --n 30                    > results/logs/phase5_batching.log 2>&1
run scripts/phase5_attribution.py downstream-pairs --n-attack 150 --n-benign 100 > results/logs/phase5_downstream_pairs.log 2>&1
run scripts/phase5_attribution.py pareto --model piguard --n-bipia 4  > results/logs/phase5_pareto_piguard.log 2>&1
run scripts/phase5_attribution.py qualitative                        > results/logs/phase5_qualitative.log 2>&1
echo CHAIN_DONE
