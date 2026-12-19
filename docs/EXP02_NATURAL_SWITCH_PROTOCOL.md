# EXP-02: Natural Auditory Attention-Switch Acquisition Protocol

## 1. Purpose
MAESTRO contains 30 s steady-attention trials only. While splicing two independent 30 s trials (`A -> B`) tests abrupt input distribution shifts and false-alarm robustness, it cannot validate genuine human attention switches (which involve overlapping cortical tracking of old & new talkers, pre-switch/peri-switch saccades, and head orientation lag).

`EXP-02` specifies a synchronized wearable recording protocol to train and validate `TransitionEvidenceNet` (TEN) and the 5-state `DestinationAwareHMMController` on real human attention changes.

---

## 2. Experimental Design & Pilot Cohort
- **Cohort**: `12–16` normal-hearing participants (`4` continuous sessions of `6–8 min` per participant, unseen-subject LOSO splits).
- **Geometry**: `4` spatially separated loudspeakers at `[-67.5, -22.5, +22.5, +67.5]` deg (matching headset-relative candidate geometry, plus optional moving-talker block).
- **Conditions (all within each participant, balanced across speaker pairs)**:
  1. **Sustained steady attention**: `30–60 s` uninterrupted listening (establishes true steady `FA/hr`).
  2. **Instructed visual-cue switches**: brief auditory/LED cue indicates target switch (`t_switch` known to `<= 20 ms`).
  3. **Spontaneous / self-initiated switches**: participant switches freely and presses a silent handheld micro-switch or gives post-trial probe timestamp (marked with temporal uncertainty `delta_t` rather than hard step labels).
  4. **Covert attention switches (gaze-locked)**: participant switches auditory attention while maintaining fixation on a central marker (`|eye_vel| < 5 deg/s`, `|omega_yaw| < 5 deg/s`).
  5. **Gaze-decoy shifts (no attention switch)**: participant glances toward a distractor talker without switching auditory attention.
  6. **Head-decoy turns (no attention switch)**: participant turns head while maintaining auditory attention to original talker.
  7. **Natural conversational turn-taking**: two-person conversation among 4 talkers (testing conversation-level persistence vs turn-level jitter).

> [!IMPORTANT]
> Ground-truth attention labels MUST come exclusively from experimental cues, behavioral probes, or participant switch markers — **never** from gaze or head direction.

---

## 3. Synchronized Sensor & `.npz` Data Contract
All streams must be hardware/PTP/LSL-synchronized (`<= 20 ms` clock drift) and resampled causally to `64 Hz` (`16 kHz` / `48 kHz` for raw audio):

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `eeg_6ch_64hz` | `(N_sess, T_64, 6)` | `float32` | Causal-whitened 6-ch ear-EEG (`FC5, T7, CP5, FC6, T8, CP6`) |
| `aud_gam_64hz` | `(N_sess, K, 8, T_64)` | `float32` | 8-band ERB Gammatone envelopes per source |
| `gaze_dir_head` | `(N_sess, T_64, 3)` | `float32` | Unit gaze vector in headset frame |
| `gaze_valid` | `(N_sess, T_64)` | `bool` | Blink / tracking-loss mask |
| `imu_gyro_head` | `(N_sess, T_64, 3)` | `float32` | Head angular velocity (`rad/s`) |
| `imu_rel_yaw` | `(N_sess, T_64)` | `float32` | Causal VQF6D relative yaw (`rad`) |
| `imu_valid` | `(N_sess, T_64)` | `bool` | IMU validity mask |
| `y_attended_hop` | `(N_sess, T_hops)` | `int64` | Ground-truth attended speaker `{0..K-1}` per `0.5 s` hop |
| `switch_events_sec` | variable list | `float32` | Annotated switch timestamps `(t_sec, src, dst, condition_id, unc_sec)` |
