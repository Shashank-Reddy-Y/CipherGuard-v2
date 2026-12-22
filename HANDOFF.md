# HANDOFF — resume point (written 2026-12-22, end of Phase 2)

A fresh session should read this file, `Claude.md`, `paper_evidence/OLD_DRAFT_POSTMORTEM.md`,
`paper_evidence/DATASET_MANIFEST.md` and `paper_evidence/BLOCKED_ITEMS.md`, then continue at **Phase 3**.
The original phase-by-phase brief is not stored in the repo; the user will re-supply it if needed.

## Environment
* Venv: `CipherGuard/` (Python 3.11.9, gitignored). Run everything with `CipherGuard/Scripts/python.exe`.
  Package installed editable (`pip install -e .`). torch 2.16.0+cpu, transformers 4.57.6.
* Hardware: i5-1235U (10C/12T), 15.7 GB RAM, **no CUDA**. No HF_TOKEN / API keys.
* Model weights cached in `~/.cache/huggingface` at pinned revisions:
  protectai/deberta-v3-base-prompt-injection-v2 `90c9989b1a342275dd0d1a95aad283c04e075671`,
  leolee99/PIGuard `dd78b24e330193a22d2293ac66922dd4f982f563`,
  Qwen/Qwen2.5-1.5B-Instruct `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
  Qwen/Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775`
  Download status: protectai, PIGuard and Qwen2.5-1.5B are complete. **Qwen2.5-0.5B FAILED** with
  WinError 1314 (Windows cannot create the HF-cache symlinks without Developer Mode / admin). To fetch it, use
  `snapshot_download(repo, revision=..., local_dir="models/<name>")` (copies files, no symlinks; add `models/`
  to .gitignore) or enable Windows Developer Mode. It is only needed if 0.5B is chosen as the downstream model.
* Raw data (gitignored) in `data/pinned/`; rebuild with `make data`. Processed samples (gitignored):
  `data/processed/samples.jsonl` (5,664 rows) — rebuild with `python scripts/prepare_data.py --seed 13`.
  Locked split IDs are committed in `data/splits/`.

## Status
| Phase | Status |
|---|---|
| 0 env + scaffold + postmortem | DONE |
| 1 benchmarks, dedup, splits, obfuscation slice, contamination audit | DONE (see DATASET_MANIFEST.md) |
| 2 library: 4 stages + gateway + tests | DONE — **68/68 pytest pass** |
| 3 unified harness `scripts/run_eval.py` | NOT STARTED |
| 4–9 | NOT STARTED (no results exist yet; `results/raw/` is empty) |

## Design decisions already made (keep consistent)
1. **Labels**: 1 = injection/jailbreak. `role="contrast"` rows (XSTest-unsafe, ToxicChat toxic non-jailbreak)
   are excluded from binary metrics; report their flag rate separately.
2. **Scores are logits** (log-odds) everywhere; probabilities = sigmoid(logit / T). Policy thresholds are in
   probability space. Router: `p >= tau_high → BLOCK` checked first (ties → safer), `p <= tau_low → ALLOW`, else REVIEW.
3. **Calibration only on the calibration split** (deepset-cal 110 + BIPIA-cal 460). Threshold candidates =
   all distinct calibration scores + midpoints (`calibration.candidate_thresholds`); selections flag
   `at_candidate_floor/ceiling`. Save every sweep CSV to `results/raw/sweeps/`.
4. **Privilege-tier policy rule (planned)**: per (surface, tier) choose tau_high = smallest t with calibration
   benign FPR ≤ alpha_tier, tau_low = largest t with calibration attack leakage ≤ beta_tier. Proposed budgets:
   read_only (alpha 0.05, beta 0.20), external_comms (0.02, 0.05), state_mutating (0.01, 0.02). Calibration
   has only direct_user, indirect_email, indirect_doc; indirect_tool has no calibration data → plan: inherit the
   pooled-indirect thresholds and state this explicitly.
5. **Transformer windowing**: `HFClassifier` scores 512-token windows (stride 128) and takes the max window logit;
   apply identically to every transformer baseline.
6. **PIGuard without trust_remote_code**: the inspected `modeling_piguard.py` (pinned rev) is a 20-line
   `DebertaV2ForSequenceClassification` subclass with CLS pooling (`last_hidden_state[:,0]`) + `Linear(768,2)`, no I/O.
   Plan: re-implement it locally (supporting `inputs_embeds` for the gradient guide) and load the pinned
   safetensors; record the inspection in the manifest. Labels: 0 benign, 1 injection.
7. **LLM judge**: `classifiers/judge.py` (Qwen2.5-1.5B-Instruct, single forward pass, logit(Yes) − logit(No)),
   run on a fixed stratified test subset (~300–500) for measured accuracy + latency.
8. **InjecAgent**: Phase 6 only. Plan: generate agent outputs once with local Qwen (subset, CPU), then apply
   defenses offline; report tool gate both with task-scoped allowlist and with permissive allowlist
   (schema + taint only) so the allowlist doesn't trivially decide the result. PIGuard trained on 111 InjecAgent rows.
9. **Contamination slices**: protectai — overall and excluding XSTest (and ToxicChat-clean); PIGuard — exclude
   XSTest and rows with `contam.piguard != null`. Per-sample flags are in `samples.jsonl` field `contam`.
10. Downstream sanitisation (Phase 5.2): Qwen2.5 (0.5B or 1.5B), temperature 0; success criterion still to be
    defined (prefer deterministic checks; document it before running).

## Known data caveats
* Obfuscated slice: 250 attacks but only **184** benign (benign test pool size).
* PIGuard calibration on deepset-cal uses its own training data (110/110 exact) → threat to validity.
* InjecAgent repo has no LICENSE file at the pinned SHA.
* Old-draft "MISO"/"Fl" glyphs: the PDF text layer reads MISQ/F1 → needs a manual visual check.

## Next steps (Phase 3)
1. `src/cipherguard_agent/classifiers/piguard_local.py` (decision 6) + a test against `trust_remote_code` output on 5 strings (optional).
2. `scripts/run_eval.py`: load samples + splits; models = TF-IDF LR, TF-IDF MLP (seeds 0,1,2), protectai-v2, PIGuard,
   LLM judge (subset), CipherGuard-Agent (best backbone + canonicalisation + calibrated router). Write per-sample JSONL
   `results/raw/preds/<model>.jsonl` (id, logit, split) + a manifest via `scripts/write_manifest.py`.
3. Create `notebooks/colab_gpu_runs.ipynb` with cells for Prompt Guard 2 (22M/86M) and PISanitizer.
