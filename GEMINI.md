# gaze_aad Project Rules — Scientific, Causal & Systems Rigor

## 1. Controlled Ablations & Honest Naming
- **One factor at a time**: Never attribute a performance gap to a single mechanism (e.g., causal vs. non-causal filtering) when input channels, normalization scope, pupil merging, or model capacity also changed. Run factorized controls before making mechanistic claims.
- **Zero spatial leakage in "non-spatial" controls**: Never label a feature set or model `no_spatial` / `spatial_free` if it retains position or directional kinematics (e.g., `fix_x_mean`, `fix_y_mean`, `sacc_dir_asym`, `sacc_net_dx`, or uncentered coordinates).
- **Accurate modality attribution**: Never report a multimodal ensemble score as standalone single-modality accuracy, and never label gravity-referenced features (e.g., `omega_up` using accelerometer gravity) as strictly `gyro_only`.

## 2. Deployment Parity & Probing Hygiene
- **Match deployed transforms in mechanistic probes**: Any secondary probe (e.g., TRF speech-tracking) testing whether the deployed model uses a signal must apply the exact inference-time audio/sensor transforms (4–8 Hz modulation equalization, cross-speaker quantile matching) and appropriate onset/nuisance controls.
- **Strict causality check**: Do not label a model "prefix-causal" if any layer (e.g., `GroupNorm` over time or global temporal pooling) reads across the full window. State clearly when a model is causal-padding / window-level vs. streaming step-by-step causal.
- **Null-result discipline**: Report statistically non-significant findings strictly as *no evidence under the tested configuration*, never as proof that the effect does not exist.

## 3. Statistical & Coverage Integrity
- **Clustered inference over overlapping windows**: On MAESTRO (5 overlapping 10 s windows per 30 s trial, shared content across subjects), treat window-level McNemar p-values as nominal only. Base primary claims on content- and subject-clustered bootstrap CIs.
- **Distinguish file presence from window validity**: Track and audit missingness (`has_gaze_w` / `has_imu`) by subject, trial, window index, attended speaker, and split—not just file existence.

## 4. Code-to-Documentation & Kaggle Sync
- **Single source of truth**: Whenever channel tuples (e.g., `CAUSAL_GAZE_CHANNELS`), coverage counts, or split invariants change in code, immediately update variable names, docstrings, validation assertions, and Kaggle guide cells in the same commit.
- **Kaggle resilience & speed (HARD RULE — ALWAYS MAXIMIZE SPEED)**:
  - **Multi-GPU + CUDA streams**: Never hardcode `cuda:0` or run folds/seeds sequentially when multiple GPUs exist. Always enumerate `torch.cuda.device_count()` and dispatch independent fold/seed jobs across all available GPUs (`cuda:0`, `cuda:1`, ...) with multiple CUDA streams per GPU (e.g., `s88._run_jobs_dynamic`).
  - **Zero Python inner loops over hops/windows/segments on GPU**: Never dispatch thousands of tiny per-hop/per-segment CUDA kernels in Python loops (`for hop in ...: for win in ...:`). Vectorize temporal windowing/scoring via prefix sums (`cumsum`), `unfold`, or batched tensor ops with `torch.amp.autocast("cuda")` and keep tensors resident on GPU without unnecessary CPU↔GPU round-trips.
  - **Fast-Gate First (HARD RULE)**: Never launch a multi-hour full LOTO+LOSO sweep for a new idea without first running a `--fast-gate` (1 fold, ~2–4 min) check. Only promote to full `--regime both` if the fast gate shows clear improvement over the frozen baseline.
  - **Resilience & caching**: Always guard `UserSecretsClient().get_secret("HF_TOKEN")` with a `getpass` fallback for HTTP 429s, prefetch HF assets in parallel, and cache preprocessed `.npz` datasets.

## 5. Reuse Pre-Existing Code & Verified APIs (HARD RULE)
- **Inspect and reuse existing implementations first**: Before writing any new data loader, DSP preprocessor, feature extractor, model wrapper, or evaluation loop, search the repository (and referenced sibling repos) for existing verified implementations (e.g., `preprocess_gaze_causal`, `build_trial_causal_imu_sequences`, `apply_causal_window_candidate_transforms`, `compute_candidate_relative_features`) and reuse them directly. Never re-implement existing pipelines from scratch.
- **Verify exact signatures and return schemas before calling**: Always read the target function's signature, return type (e.g., dict vs. DataFrame, tensor tuple vs. tensor), and buffer capacity limits (`ring_capacity_sec`) before writing callers or pushing code to Kaggle.
- **Preserve required anti-shortcut transforms**: When building or evaluating candidate-speaker pairs, always apply the repository's existing candidate-balancing transforms (`equalize_modulation_4_8_hz` + `quantile_match_multiband_candidates`) and verify negative controls (`ctrl_time_shuffle`, `ctrl_audio_mismatch`) stay near chance.
