# Frozen Model Snapshot: `v3-steady-exp01-v2` + `v3-exp05-suite-v3`

- **Git Branch & Commit**: `feature/live-room-audio-sep` @ `270dacd`
- **Training & Evaluation Scripts**:
  - Steady-State V3 (`110,242` params): [scripts/99_v3_unified_multimodal_train.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/99_v3_unified_multimodal_train.py) (`--steady-only`, `--regime both`)
  - Transition Evidence & Step-Response Suite: [scripts/104_exp05_transition_suite.py](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/104_exp05_transition_suite.py)
- **Kaggle Freeze Artifacts**:
  - `/kaggle/working/v3_steady_exp01_v2/` (`checkpoints/` LOTO 5 folds × 3 seeds + LOSO 4 folds × 3 seeds, `v3_calibration.json`)
  - `/kaggle/working/v3_exp05_suite_v3/exp05_transition_suite.json`

---

## 1. Frozen Steady-State V3 Decoder (`EXP-01`, Calibrated)

| Regime | Hop `4w` | Hop `2w` | `30s 4w` | `30s 2w` | Mean `T` | NLL (`raw -> cal`) | ECE (`raw -> cal`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOTO** (seen subj, unseen trials) | `0.5565` | `0.7747` | `0.6206` | `0.8219` | `0.742` | `1.0470 -> 1.0271` | `0.0745 -> 0.0090` |
| **LOSO** (unseen subjects) | `0.4287` | `0.6554` | `0.5312` | `0.7438` | `0.634` | `1.2758 -> 1.2634` | `0.0723 -> 0.0164` |

---

## 2. `EXP-05A`: Multi-Timescale Prefix-Causal EEG Step Response (`4w`)

Verified strictly prefix-causal (`< 1e-6`, `0.00e+00` future leakage) and `EEG == 0 -> 0.0` neutral:

| Signal | LOTO Steady | LOTO `P50_xover` (Miss) | LOSO Steady | LOSO `P50_xover` (Miss) |
| :--- | :---: | :---: | :---: | :---: |
| `eeg_0.5s` | `0.2623` | `4.50s` (`22.2%`) | `0.2719` | `4.50s` (`21.3%`) |
| `eeg_1.0s` | `0.2636` | `3.50s` (`11.8%`) | `0.2831` | `3.00s` (`9.6%`) |
| `eeg_2.0s` | `0.2683` | `3.50s` (`18.6%`) | `0.2901` | `3.50s` (`14.2%`) |
| `eeg_5.0s` | `0.2782` | `3.50s` (`17.3%`) | `0.3175` | `4.00s` (`19.6%`) |
| `eeg_10.0s` | `0.2907` | `3.50s` (`22.6%`) | `0.3450` | `4.50s` (`27.0%`) |
| `frozen_v3` | `0.5820` | `4.00s` (`46.8%`) | `0.4457` | `4.00s` (`32.9%`) |

---

## 3. `EXP-05B/C`: Transition Evidence Network (`TEN`) Modality Ablation

Both LOTO and LOSO passed `TEN zero_all spread = 0.00e+00`.

| Modality Arm | LOTO AUROC | LOTO `DestAcc` | LOSO AUROC | LOSO `DestAcc` |
| :--- | :---: | :---: | :---: | :---: |
| `eeg_only` | `0.7186` | `0.4968` | `0.7071` | `0.5034` |
| `gaze_only` | `0.6586` | `0.3394` | `0.6271` | `0.3179` |
| `gaze_stationary_head` | `0.6595` | `0.3369` | `0.6285` | `0.3158` |
| `imu_only` | `0.5793` | `0.2468` | `0.5805` | `0.2536` |
| `eeg_plus_gaze` | `0.7543` | `0.4978` | `0.7469` | `0.5168` |
| `all_modalities` | `0.7558` | `0.4980` | `0.7467` | `0.5180` |

---

## 4. `EXP-05D`: Equalized Controller Comparison (Raw 64 Hz Splices, Zero Synthetic Turns)

| Controller | LOTO `30s [CI95]` | LOTO `DebFA/hr` | LOTO `P50` (`Miss%`) | LOSO `30s [CI95]` | LOSO `DebFA/hr` | LOSO `P50` (`Miss%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3_argmax` | `0.607 [0.55,0.66]` | `293.3` | `4.00s` (`46.8%`) | `0.519 [0.47,0.57]` | `289.3` | `4.00s` (`32.9%`) |
| `shared_sticky_hmm` | `0.604 [0.55,0.66]` | `164.8` | `5.50s` (`57.8%`) | `0.480 [0.44,0.52]` | `207.1` | `6.00s` (`44.4%`) |
| `transition_hmm` | `0.611 [0.56,0.67]` | `202.6` | `5.50s` (`53.2%`) | `0.483 [0.44,0.53]` | `241.6` | `5.00s` (`39.5%`) |
| `ten_dest_hmm_5state` | `0.609 [0.56,0.66]` | `194.5` | `5.00s` (`54.0%`) | **`0.593 [0.55,0.64]`** | `221.3` | `6.00s` (`43.6%`) |

---

## 5. Next-Stage Plan to Solve Real-Time Attention Switching

1. **Product / Live Cockpit Integration**: Integrate `TransitionEvidenceNet` + `DestinationAwareHMMController` (`ten_dest_hmm_5state`) into `maestro_live_runner.py` / `stage3_6_streaming_runtime.py` (using the frozen `v3_steady_exp01_v2` weights) and save `TEN` checkpoints in `scripts/104`.
2. **Natural-Switch Dataset (`docs/EXP02_NATURAL_SWITCH_PROTOCOL.md`)**: Collect 12–16 participant cued/natural attention-switch recordings with synchronized ear-EEG + gaze + IMU to capture real pre-switch eye saccades, head turns, and neural overlap absent in MAESTRO 30s trial splices.
3. **Short-Window EEG Distillation**: Distill V2 `GammatoneOnsetAADNet` + `causal_whiten_batch_64hz` into `PrefixCausalMultiScaleEEGNet` so `1s–2s` causal EEG improves beyond `26–29%` 4-way without future leakage.
