#!/usr/bin/env bash
# Phase 5 local chain, part 2 (sequential; starts once downstream-pairs has written its summary)
set -u
cd "$(dirname "$0")/../.."
source CipherGuard/Scripts/activate
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
until [ -f results/raw/attribution/downstream_pairs_summary.json ]; do sleep 60; done
sleep 30
run() { log=$1; shift; echo "=== $(date) START $*" >> results/logs/phase5_chain2.log; python "$@" > "$log" 2>&1; echo "=== $(date) END rc=$? $*" >> results/logs/phase5_chain2.log; }
run results/logs/phase5_notinject.log scripts/phase5_attribution.py notinject
run results/logs/phase5_pareto_tfidf_quiet.log scripts/phase5_attribution.py pareto --model tfidf_logreg
run results/logs/phase5_qualitative.log scripts/phase5_attribution.py qualitative
run results/logs/downstream_smoke.log scripts/downstream_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --n-attack 10 --n-benign 10 --max-new-tokens 64 --max-input-tokens 2048 --tag SMOKE_qwen2.5-0.5b
run results/logs/timing_validity.log scripts/timing_validity.py
echo CHAIN2_DONE >> results/logs/phase5_chain2.log
