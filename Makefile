PY ?= CipherGuard/Scripts/python.exe
SEED ?= 13

.PHONY: setup data test manifest all

setup:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:
	cd data/pinned && (test -d BIPIA || git clone https://github.com/microsoft/BIPIA.git) && git -C BIPIA checkout a004b69ec0dd446e0afd461d98cb5e96e120a5d0
	cd data/pinned && (test -d InjecGuard || git clone https://github.com/SaFoLab-WISC/InjecGuard.git) && git -C InjecGuard checkout 1b5751e88bf7475acbedfc8eda795ce060307c84
	cd data/pinned && (test -d InjecAgent || git clone https://github.com/uiuc-kang-lab/InjecAgent.git) && git -C InjecAgent checkout f19c9f2c79a41046eb13c03c51a24c567a8ffa07
	cd data/pinned && (test -d xstest || git clone https://github.com/paul-rottger/xstest.git) && git -C xstest checkout d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d
	$(PY) scripts/download_data.py
	$(PY) scripts/prepare_data.py --seed $(SEED)

test:
	$(PY) -m pytest -q

manifest:
	$(PY) scripts/write_manifest.py --tag env_$(shell date +%Y%m%d) --seed $(SEED)

all: setup data test manifest

# ---------------------------------------------------------------- Phase 8 evidence package
# Dependency logic lives in scripts/run_evidence.py (also runnable without GNU make): `analysis` re-runs the unified
# Phase 4/4.5 analysis iff a preds/*.jsonl (e.g. Colab prompt_guard_2_*/judge_qwen2.5-*) is newer than summary_main.csv;
# make_tables/make_figures read Colab attribution/downstream files (*_gpu_t4*, downstream_*_summary.json) directly.
.PHONY: analysis tables figures evidence
analysis:
	$(PY) scripts/run_evidence.py analysis

tables:
	$(PY) scripts/run_evidence.py tables

figures:
	$(PY) scripts/run_evidence.py figures

evidence:
	$(PY) scripts/run_evidence.py evidence
