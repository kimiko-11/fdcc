# Pre-registration addendum A1: seeds, clean-aware v2, one-shot confirmation, planned analyses
Date: 2026-11-26. **Commit this file to GitHub before any new experiment (training, extraction or analysis) is run.** It extends, and does not replace, `experimental_protocol_v1_2026-10-26.md`.

## 1. What was already known when this was written (3 models, v1)
Primary endpoint (H+d_global over entropy-only, unseen types): NLL gain +0.0112, t-interval [0.0026, 0.0197], permutation p about 0.001. Known failures: clean-validation ECE rose from 0.030 to 0.087; at severities 1-2 v1 is worse than clean-fit TS. v2 below is motivated by the second failure and is therefore **post-hoc**.

## 2. Pre-specified additions
**2.1 Seeds.** Add models with seeds 44 and 55 (both or neither; same recipe). The 5-model v1 result becomes the reported primary result; the 3-model analysis is reported as interim.

**2.2 v2 (clean-aware variant).** Same bounded map, signals, bounds [0.5, 5] and ridge grid as v1. Changes only: the fit set is Dev shifted data (5 dev types x severities 1,3,5 x Dev IDs) **plus the 5,000 clean-validation images**; weights make each severity level {0,1,3,5} carry equal total weight (clean weight = 25,000/5,000 = 5); lambda is chosen by leave-one-dev-type-out CV on Dev only, with clean-validation split into 5 stratified folds aligned to the 5 types. Variants: `v2_entropy_only` (H), `v2_proposed` (H, d_global, primary), and a scalar `v2_ts` baseline fit on the same weighted set. No Eval ID, final-holdout type or CIFAR-10.1 image may influence any v2 decision (`scripts/fit_v2.py`).

**2.3 One-shot confirmatory evaluation** (`scripts/evaluate_final.py`, lock file, run once after v2 is frozen): (A) the 4 final-holdout types (speckle_noise, gaussian_blur, spatter, saturate) at Eval IDs, severities 1-5; (B) CIFAR-10.1 (v6, 2,000 images); (C) clean test images at Eval IDs. Report v1 and v2, whatever happens. Confirmatory endpoints: C1 NLL gain of v1_proposed over v1_entropy_only on (A); C2 the same for v2; C3 clean-test ECE of v1 vs v2.
**Predictions written before seeing these data:** P1 v1 does **not** beat clean-fit TS in NLL on CIFAR-10.1. P2 v2 has lower clean-test ECE than v1 in every model. P3 v2_proposed beats v2_entropy_only in NLL on (A) in at least 80% of models. Failed predictions are reported as failed.

**2.4 Pre-planned descriptive analyses** (`scripts/analyze_extra.py`, `scripts/benchmark_latency.py`): ten re-draws of the Dev/Eval split (seeds 5000+r, same lambda); leave-one-category-out over the 4 CIFAR-10-C categories; selective prediction (AURC, risk at 80% coverage, AUROC) using uncalibrated, entropy-only and H+d confidences; AUROC of each signal within uncalibrated-confidence >= 0.9; latency and memory of each added computation. With saved raw features: norm-vs-angular decomposition of the distance, and matched-pair mechanism tests (same entropy decile, type and severity; different distance). Mechanism hypotheses: **M1** distance tracks a change in feature norm; **M2** distance tracks proximity to a class boundary (top-2 margin); **M3** among correctly classified inputs at fixed entropy, larger distance still goes with a larger required temperature. "Supported" means a positive Spearman correlation whose bootstrap interval (over corruption types) excludes zero.

**2.5 Extra baselines** (same data, same protocol, implemented after reading the original papers; deviations logged): kNN-distance adaptive temperature (our own density-style baseline, **not** a reproduction of density-aware calibration unless implemented from the paper), parameterised TS (small network on sorted logits), entropy-based adaptive TS.

**2.6 Second dataset.** CIFAR-100 with CIFAR-100-C under the same protocol and 3 models; its split manifests and corruption roles are committed before any run.

## 3. Rules
No code or setting may change after the one-shot evaluation is unlocked, except documented crash fixes (commit hash recorded). Everything run after seeing the one-shot results is post-hoc and labelled so. All deviations go in `docs/deviations.md`. All negative results are reported.
