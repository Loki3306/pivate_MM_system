"""Causal 4-state attention controller and event-level switch evaluation utilities.

Decouples steady-state AAD posterior estimation (frozen calibrated backbone)
from event-driven candidate switching and bounded audio gain adaptation:

  - ``STEADY``: maintain ``current_candidate`` cleanly without ping-ponging.
  - ``SUSPECTED``: fast evidence disagrees with ``current_candidate``; gather
    confirmation hops before committing an audio change.
  - ``CONFIRMED``: sustained multi-hop evidence confirms a new target; emit
    ``change=True`` and restart the minimum dwell cooldown.
  - ``UNCERTAIN``: high neural uncertainty holds the previous safe candidate.

Also provides ``HysteresisBaselineController``, ``CausalHMMController``,
``TransitionModulatedHMMController``, ``compute_bounded_gain_update``, and
``compute_event_switch_metrics``
(reporting event-level ``false_switches_per_hour``, ``P50/P90/P95`` latency,
``expected_switch_duration_sec``, and ``SW2.5s/5.0s/10.0s`` accuracy).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from typing import Any

import numpy as np


class ControllerMode(Enum):
    """Operational states of the causal audio-attention controller."""

    STEADY = auto()
    SUSPECTED = auto()
    CONFIRMED = auto()
    UNCERTAIN = auto()


@dataclass
class AttentionControllerConfig:
    """Configuration for ``CausalAttentionController``."""

    enter_threshold: float = 0.55
    confirm_threshold: float = 0.65
    margin_threshold: float = 0.03
    min_confirm_hops: int = 2
    max_evidence_gap: int = 2
    dwell_hops: int = 4
    anchor_hops: int = 4
    warmup_hops: int | None = None
    slow_override_margin: float = 0.10
    max_uncertainty: float = 0.985

    @property
    def effective_anchor_hops(self) -> int:
        return max(1, int(self.warmup_hops if self.warmup_hops is not None else self.anchor_hops))

    @classmethod
    def preset(cls, name: str) -> "AttentionControllerConfig":
        """Return a named controller operating preset (`low_fa`, `balanced`, `fast`)."""
        key = str(name).strip().lower()
        if key == "low_fa":
            return cls(
                enter_threshold=0.60,
                confirm_threshold=0.70,
                margin_threshold=0.05,
                min_confirm_hops=6,
                max_evidence_gap=2,
                dwell_hops=8,
                anchor_hops=4,
                slow_override_margin=0.18,
                max_uncertainty=0.985,
            )
        if key == "balanced":
            return cls(
                enter_threshold=0.55,
                confirm_threshold=0.65,
                margin_threshold=0.04,
                min_confirm_hops=4,
                max_evidence_gap=2,
                dwell_hops=6,
                anchor_hops=4,
                slow_override_margin=0.14,
                max_uncertainty=0.985,
            )
        if key == "fast":
            return cls()
        raise ValueError(f"Unknown AttentionControllerConfig preset: {name}")


class CausalAttentionController:
    """Strictly causal 4-state event controller over calibrated AAD posteriors."""

    def __init__(self, config: AttentionControllerConfig | None = None) -> None:
        self.cfg = config or AttentionControllerConfig()
        self.reset()

    def reset(self) -> None:
        self.mode = ControllerMode.UNCERTAIN
        self.current_candidate: int | None = None
        self.proposed_candidate: int | None = None
        self.confirm_hops = 0
        self.evidence_gap = 0
        self.hops_since_switch = 0
        self.hop_count = 0
        self._anchor_sum: np.ndarray | None = None

    def update(
        self,
        probabilities: np.ndarray,
        switch_confidence: float,
        gaze_confidence: float = 1.0,
        eeg_uncertainty: float = 0.0,
    ) -> dict[str, Any]:
        """Process one 0.5 s hop causally and return controller decision."""
        p = np.asarray(probabilities, dtype=np.float64)
        if p.ndim != 1 or p.shape[0] < 2:
            raise ValueError(f"Expected 1D candidate probabilities with K>=2, got {p.shape}")
        if not np.all(np.isfinite(p)) or np.any(p < 0.0):
            raise ValueError("Candidate probabilities must be finite and non-negative")
        total = float(p.sum())
        if total <= 0.0:
            raise ValueError("Probability mass must be positive")
        p = p / total

        if not np.all(np.isfinite([switch_confidence, gaze_confidence, eeg_uncertainty])):
            raise ValueError("Confidence and uncertainty inputs must be finite")
        sw_conf = float(np.clip(switch_confidence, 0.0, 1.0))
        _g_conf = float(np.clip(gaze_confidence, 0.0, 1.0))
        unc = float(np.clip(eeg_uncertainty, 0.0, 1.0))
        is_uncertain = (unc > self.cfg.max_uncertainty) and (sw_conf < self.cfg.enter_threshold)

        if self.current_candidate is None:
            self.current_candidate = int(np.argmax(p))
            self.mode = ControllerMode.UNCERTAIN if is_uncertain else ControllerMode.STEADY
            self.hops_since_switch = self.cfg.dwell_hops
            self.hop_count = 1
            self._anchor_sum = p.copy()
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": None,
                "change": False,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        self.hop_count += 1
        self.hops_since_switch += 1
        candidate = int(np.argmax(p))
        eff_anchor = self.cfg.effective_anchor_hops

        # Quiet anchor accumulation: avoid flipping every 0.5s during initial hops
        if self.hop_count < eff_anchor:
            self._anchor_sum = p.copy() if self._anchor_sum is None else (self._anchor_sum + p)
            self.mode = ControllerMode.UNCERTAIN if is_uncertain else ControllerMode.STEADY
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": None,
                "change": False,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }
        if self.hop_count == eff_anchor and eff_anchor > 1:
            self._anchor_sum = p.copy() if self._anchor_sum is None else (self._anchor_sum + p)
            settled = int(np.argmax(self._anchor_sum))
            prev = self.current_candidate
            changed = (settled != prev) and not is_uncertain
            if changed:
                self.current_candidate = settled
                self.hops_since_switch = 0
            self.mode = ControllerMode.UNCERTAIN if is_uncertain else ControllerMode.STEADY
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": prev if changed else None,
                "change": changed,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        # Safety condition: hold previous candidate under high uncertainty without switch evidence
        if is_uncertain:
            self.mode = ControllerMode.UNCERTAIN
            self.confirm_hops = 0
            self.proposed_candidate = None
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": None,
                "change": False,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        if candidate == self.current_candidate or self.hops_since_switch < self.cfg.dwell_hops:
            self.evidence_gap += 1
            if self.evidence_gap > self.cfg.max_evidence_gap or candidate == self.current_candidate:
                self.proposed_candidate = None
                self.confirm_hops = 0
                self.mode = ControllerMode.STEADY
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": None,
                "change": False,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        self.evidence_gap = 0
        margin = float(p[candidate] - p[self.current_candidate])
        slow_override = margin >= self.cfg.slow_override_margin
        fast_support = ((sw_conf >= self.cfg.enter_threshold) and (margin >= self.cfg.margin_threshold)) or slow_override
        if not fast_support:
            self.mode = ControllerMode.STEADY
            self.proposed_candidate = None
            self.confirm_hops = 0
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": None,
                "change": False,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        if candidate != self.proposed_candidate:
            self.proposed_candidate = candidate
            self.confirm_hops = 0
        self.confirm_hops += 1
        self.mode = ControllerMode.SUSPECTED

        req_hops = self.cfg.min_confirm_hops if (sw_conf >= self.cfg.confirm_threshold) else max(self.cfg.min_confirm_hops + 1, 3)
        if ((sw_conf >= self.cfg.confirm_threshold) or slow_override) and (self.confirm_hops >= req_hops):
            old_candidate = self.current_candidate
            self.current_candidate = int(self.proposed_candidate)
            self.mode = ControllerMode.CONFIRMED
            self.proposed_candidate = None
            self.confirm_hops = 0
            self.hops_since_switch = 0
            return {
                "mode": self.mode.name,
                "selected": self.current_candidate,
                "previous": old_candidate,
                "change": True,
                "switch_confidence": sw_conf,
                "gaze_confidence": _g_conf,
                "eeg_uncertainty": unc,
            }

        return {
            "mode": self.mode.name,
            "selected": self.current_candidate,
            "previous": None,
            "change": False,
            "switch_confidence": sw_conf,
            "gaze_confidence": _g_conf,
            "eeg_uncertainty": unc,
        }


class HysteresisBaselineController:
    """Simple margin + persistence hysteresis comparator."""

    def __init__(self, margin: float = 0.08, min_hops: int = 3) -> None:
        self.margin = float(margin)
        self.min_hops = int(min_hops)
        self.reset()

    def reset(self) -> None:
        self.current_candidate: int | None = None
        self.proposed: int | None = None
        self.streak = 0

    def update(self, probabilities: np.ndarray) -> tuple[int, bool]:
        p = np.asarray(probabilities, dtype=np.float64)
        p = p / max(float(p.sum()), 1e-12)
        if self.current_candidate is None:
            self.current_candidate = int(np.argmax(p))
            return self.current_candidate, False
        cand = int(np.argmax(p))
        if cand != self.current_candidate and (p[cand] - p[self.current_candidate]) >= self.margin:
            if cand == self.proposed:
                self.streak += 1
            else:
                self.proposed = cand
                self.streak = 1
            if self.streak >= self.min_hops:
                self.current_candidate = cand
                self.proposed = None
                self.streak = 0
                return self.current_candidate, True
        else:
            self.proposed = None
            self.streak = 0
        return self.current_candidate, False


class CausalHMMController:
    """Causal sticky HMM filter over ``K`` candidates."""

    def __init__(self, k_cand: int = 4, hazard: float = 0.03) -> None:
        self.k_cand = int(k_cand)
        self.hazard = float(np.clip(hazard, 1e-5, 0.5))
        self.reset()

    def reset(self) -> None:
        self.post = np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)
        self.prev_sel: int | None = None

    def update(self, probabilities: np.ndarray, hazard_boost: float = 0.0) -> tuple[int, bool]:
        p_obs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-8, 1.0)
        p_obs = p_obs / float(p_obs.sum())
        h_t = float(np.clip(self.hazard + hazard_boost, 1e-5, 0.8))
        stay = 1.0 - h_t
        sw = h_t / max(1, self.k_cand - 1)
        prior = stay * self.post + sw * (1.0 - self.post)
        post = prior * p_obs
        s = float(post.sum())
        self.post = post / s if s > 0.0 else np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)
        sel = int(np.argmax(self.post))
        changed = self.prev_sel is not None and sel != self.prev_sel
        self.prev_sel = sel
        return sel, changed


class TransitionModulatedHMMController:
    """Causal sticky HMM filter with transition-confidence-modulated hazard and hold."""

    def __init__(
        self,
        k_cand: int = 4,
        base_hazard: float = 0.005,
        hazard_gain: float = 0.35,
        max_hazard: float = 0.45,
        min_hold_hops: int = 2,
        warmup_hops: int | None = None,
        anchor_hops: int = 4,
    ) -> None:
        self.k_cand = int(k_cand)
        if self.k_cand < 2:
            raise ValueError(f"Expected k_cand >= 2, got {k_cand}")
        self.base_hazard = float(np.clip(base_hazard, 0.0, 0.99))
        self.hazard_gain = float(max(0.0, hazard_gain))
        self.max_hazard = float(np.clip(max_hazard, self.base_hazard, 0.99))
        self.min_hold_hops = max(0, int(min_hold_hops))
        eff_a = warmup_hops if warmup_hops is not None else anchor_hops
        self.anchor_hops = max(1, int(eff_a))
        self.warmup_hops = self.anchor_hops
        self.reset()

    def reset(self) -> None:
        """Reset posterior to uniform prior and clear hop counters."""
        self.post = np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)
        self.prev_sel: int | None = None
        self.hop_count = 0
        self.hops_since_switch = 0

    def update(self, probabilities: np.ndarray, switch_confidence: float = 0.0) -> tuple[int, bool]:
        """Run one causal transition-modulated sticky HMM update step."""
        p_raw = np.asarray(probabilities, dtype=np.float64)
        if p_raw.ndim != 1 or p_raw.shape[0] != self.k_cand:
            raise ValueError(f"Expected 1D probabilities of length {self.k_cand}, got {p_raw.shape}")
        if not np.all(np.isfinite(p_raw)) or np.any(p_raw < 0.0):
            raise ValueError("Candidate probabilities must be finite and non-negative")
        total = float(p_raw.sum())
        if total <= 0.0:
            raise ValueError("Probability mass must be positive")
        if not np.isfinite(switch_confidence):
            raise ValueError("switch_confidence must be finite")

        p_obs = np.clip(p_raw / total, 1e-8, 1.0)
        p_obs = p_obs / float(p_obs.sum())

        sw_conf = float(np.clip(switch_confidence, 0.0, 1.0))
        h_t = float(np.clip(self.base_hazard + self.hazard_gain * sw_conf, self.base_hazard, self.max_hazard))
        stay = 1.0 - h_t
        sw = h_t / max(1, self.k_cand - 1)
        prior = stay * self.post + sw * (1.0 - self.post)
        post = prior * p_obs
        s = float(post.sum())
        self.post = post / s if s > 0.0 else np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)

        cand = int(np.argmax(self.post))
        if self.prev_sel is None:
            self.prev_sel = cand
            self.hop_count = 1
            self.hops_since_switch = self.min_hold_hops
            return cand, False

        self.hop_count += 1
        self.hops_since_switch += 1

        # Quiet anchor accumulation during initial hops (settle at most once at anchor_hops)
        if self.hop_count < self.anchor_hops:
            return self.prev_sel, False
        if self.hop_count == self.anchor_hops and self.anchor_hops > 1:
            changed = cand != self.prev_sel
            if changed:
                self.prev_sel = cand
                self.hops_since_switch = 0
            return self.prev_sel, changed

        if cand == self.prev_sel:
            return self.prev_sel, False

        if self.hops_since_switch < self.min_hold_hops:
            return self.prev_sel, False

        self.prev_sel = cand
        self.hops_since_switch = 0
        return cand, True


class TransitionState(Enum):
    """Operational states for `DestinationAwareHMMController`."""

    STEADY = auto()
    SUSPECTED = auto()
    IN_PROGRESS = auto()
    CONFIRMED = auto()
    UNCERTAIN = auto()


class DestinationAwareHMMController:
    """5-state causal HMM receiving steady `p_v3`, TEN `hazard_t`, and TEN `q_dest`."""

    def __init__(
        self,
        k_cand: int = 4,
        *,
        base_hazard: float = 0.005,
        hazard_gain: float = 0.45,
        max_hazard: float = 0.65,
        suspect_threshold: float = 0.35,
        progress_threshold: float = 0.55,
        min_hold_hops: int = 3,
        anchor_hops: int = 4,
        max_uncertainty: float = 0.985,
        use_seq_llr: bool = False,
        seq_only: bool = False,
        rho_llr: float = 0.85,
        beta_q: float = 0.50,
        llr_thresh: float = 2.2,
    ) -> None:
        self.k_cand = int(k_cand)
        self.base_hazard = float(np.clip(base_hazard, 0.0, 0.99))
        self.hazard_gain = float(max(0.0, hazard_gain))
        self.max_hazard = float(np.clip(max_hazard, self.base_hazard, 0.99))
        self.suspect_threshold = float(suspect_threshold)
        self.progress_threshold = float(progress_threshold)
        self.min_hold_hops = max(0, int(min_hold_hops))
        self.anchor_hops = max(1, int(anchor_hops))
        self.max_uncertainty = float(max_uncertainty)
        self.use_seq_llr = bool(use_seq_llr)
        self.seq_only = bool(seq_only)
        self.rho_llr = float(np.clip(rho_llr, 0.0, 0.999))
        self.beta_q = float(max(0.0, beta_q))
        self.llr_thresh = float(max(0.1, llr_thresh))
        self.reset()

    def reset(self) -> None:
        self.post = np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)
        self.llr = np.zeros(self.k_cand, dtype=np.float64)
        self.state = TransitionState.UNCERTAIN
        self.current_candidate: int | None = None
        self.hop_count = 0
        self.hops_since_switch = 0

    def update(
        self,
        p_steady: np.ndarray,
        hazard_t: float,
        q_dest: np.ndarray,
    ) -> dict[str, Any]:
        """Run one causal step with steady posterior, TEN hazard, and TEN destination."""
        ps = np.asarray(p_steady, dtype=np.float64)
        qd = np.asarray(q_dest, dtype=np.float64)
        if ps.shape != (self.k_cand,) or qd.shape != (self.k_cand,):
            raise ValueError(f"Expected length {self.k_cand}, got {ps.shape} and {qd.shape}")
        if not (np.all(np.isfinite(ps)) and np.all(np.isfinite(qd)) and np.isfinite(hazard_t)):
            raise ValueError("Inputs must be finite")
        ps = np.clip(ps / max(float(ps.sum()), 1e-12), 1e-8, 1.0)
        ps /= float(ps.sum())
        qd = np.clip(qd / max(float(qd.sum()), 1e-12), 1e-8, 1.0)
        qd /= float(qd.sum())

        hz = float(np.clip(hazard_t, 0.0, 1.0))
        h_eff = float(np.clip(self.base_hazard + self.hazard_gain * hz, self.base_hazard, self.max_hazard))

        # Route transition mass directly toward TEN destination distribution q_dest
        prior = (1.0 - h_eff) * self.post + h_eff * qd
        w_q = float(np.clip(0.50 * hz, 0.0, 0.50))
        obs = (1.0 - w_q) * ps + w_q * qd
        post = prior * obs
        s = float(post.sum())
        self.post = post / s if s > 0.0 else np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)

        unc = compute_normalized_entropy(self.post)
        cand = int(np.argmax(self.post))
        if self.current_candidate is None:
            self.current_candidate = cand
            self.hop_count = 1
            self.hops_since_switch = self.min_hold_hops
            self.state = TransitionState.UNCERTAIN if unc > self.max_uncertainty else TransitionState.STEADY
            return {"state": self.state.name, "selected": self.current_candidate, "change": False}

        self.hop_count += 1
        self.hops_since_switch += 1

        if unc > self.max_uncertainty and hz < self.suspect_threshold:
            self.state = TransitionState.UNCERTAIN
            return {"state": self.state.name, "selected": self.current_candidate, "change": False}

        if self.hop_count < self.anchor_hops:
            self.state = TransitionState.STEADY
            return {"state": self.state.name, "selected": self.current_candidate, "change": False}
        if self.hop_count == self.anchor_hops and self.anchor_hops > 1:
            changed = cand != self.current_candidate
            if changed:
                self.current_candidate = cand
                self.hops_since_switch = 0
            self.state = TransitionState.STEADY
            return {"state": self.state.name, "selected": self.current_candidate, "change": changed}

        if cand != self.current_candidate:
            if self.use_seq_llr:
                cur = self.current_candidate
                step_llr = np.log(ps / ps[cur]) + self.beta_q * np.log(qd / qd[cur])
                self.llr = np.clip(self.rho_llr * self.llr + step_llr, -4.0, 8.0)
                self.llr[cur] = 0.0
            hmm_confirm = (not self.seq_only) and (
                hz >= self.progress_threshold or self.post[cand] > self.post[self.current_candidate] + 0.08
            )
            llr_confirm = self.use_seq_llr and (self.llr[cand] >= self.llr_thresh)
            if self.hops_since_switch >= self.min_hold_hops and (hmm_confirm or llr_confirm):
                self.current_candidate = cand
                self.hops_since_switch = 0
                self.llr[:] = 0.0
                self.state = TransitionState.CONFIRMED
                return {"state": self.state.name, "selected": self.current_candidate, "suspect": cand, "change": True}
            self.state = TransitionState.IN_PROGRESS if hz >= self.progress_threshold else TransitionState.SUSPECTED
            return {"state": self.state.name, "selected": self.current_candidate, "suspect": cand, "change": False}

        if self.use_seq_llr:
            cur = self.current_candidate
            step_llr = np.log(ps / ps[cur]) + self.beta_q * np.log(qd / qd[cur])
            self.llr = np.clip(self.rho_llr * self.llr + step_llr, -4.0, 8.0)
            self.llr[cur] = 0.0
            best_other = int(np.argmax(self.llr))
            if best_other != cur and self.hops_since_switch >= self.min_hold_hops and self.llr[best_other] >= self.llr_thresh:
                self.current_candidate = best_other
                self.hops_since_switch = 0
                self.llr[:] = 0.0
                self.state = TransitionState.CONFIRMED
                return {"state": self.state.name, "selected": self.current_candidate, "suspect": best_other, "change": True}
        else:
            best_other = int(np.argmax(np.where(np.arange(self.k_cand) == self.current_candidate, -1.0, qd)))

        self.state = TransitionState.SUSPECTED if hz >= self.suspect_threshold else TransitionState.STEADY
        return {"state": self.state.name, "selected": self.current_candidate, "suspect": best_other, "change": False}


def compute_normalized_entropy(probabilities: np.ndarray) -> float:
    """Return Shannon entropy normalized to ``[0, 1]`` for ``K`` candidates."""
    p = np.asarray(probabilities, dtype=np.float64)
    p = np.clip(p / max(float(p.sum()), 1e-12), 1e-12, 1.0)
    k = len(p)
    if k <= 1:
        return 0.0
    h = -float(np.sum(p * np.log(p)))
    return float(np.clip(h / math.log(k), 0.0, 1.0))


def compute_bounded_gain_update(
    current_gains_db: np.ndarray,
    selected_candidate: int,
    *,
    lam: float = 0.35,
    target_db: float = 0.0,
    suppress_db: float = -8.0,
    max_step_db: float = 2.0,
) -> np.ndarray:
    """Apply bounded, smoothed per-speaker gain adaptation preserving ambient audibility."""
    cur = np.asarray(current_gains_db, dtype=np.float64)
    desired = np.full_like(cur, float(suppress_db))
    desired[int(selected_candidate)] = float(target_db)
    delta = np.clip(float(lam) * (desired - cur), -float(max_step_db), float(max_step_db))
    return np.clip(cur + delta, float(suppress_db), float(target_db))


def simulate_gain_trajectory(
    preds: np.ndarray,
    k_cand: int = 4,
    *,
    lam: float = 0.35,
    target_db: float = 0.0,
    suppress_db: float = -8.0,
    max_step_db: float = 2.0,
) -> dict[str, float]:
    """Run identical bounded gain smoothing over `(N, T)` predicted speaker indices."""
    arr = np.asarray(preds, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return {
            "mean_max_channel_gain_step_db_per_hop": 0.0,
            "mean_abs_channel_gain_step_db_per_hop": 0.0,
        }
    max_steps: list[float] = []
    mean_steps: list[float] = []
    for i in range(arr.shape[0]):
        gains = np.zeros(int(k_cand), dtype=np.float64)
        for t in range(arr.shape[1]):
            ng = compute_bounded_gain_update(
                gains,
                int(arr[i, t]),
                lam=lam,
                target_db=target_db,
                suppress_db=suppress_db,
                max_step_db=max_step_db,
            )
            diff = np.abs(ng - gains)
            max_steps.append(float(np.max(diff)))
            mean_steps.append(float(np.mean(diff)))
            gains = ng
    return {
        "mean_max_channel_gain_step_db_per_hop": float(np.mean(max_steps)),
        "mean_abs_channel_gain_step_db_per_hop": float(np.mean(mean_steps)),
    }


def simulate_asymmetric_gain_trajectory(
    selected: np.ndarray,
    states: np.ndarray,
    suspects: np.ndarray,
    y_post: np.ndarray | None = None,
    h_switch: np.ndarray | None = None,
    k_cand: int = 4,
    *,
    lam_release: float = 0.65,
    lam_suppress: float = 0.25,
    target_db: float = 0.0,
    suspect_release_db: float = -2.5,
    suppress_db: float = -8.0,
    max_step_db: float = 3.0,
    hop_sec: float = 0.5,
) -> dict[str, float]:
    """Asymmetric dual-stage gain controller: fast suspect release, slow confirmed suppression."""
    sel = np.asarray(selected, dtype=np.int64)
    if sel.ndim != 2 or sel.shape[0] == 0 or sel.shape[1] == 0:
        return {
            "mean_max_channel_gain_step_db_per_hop": 0.0,
            "new_target_gain_release_p50_sec": float("nan"),
            "release_miss_rate": 0.0,
        }
    max_steps: list[float] = []
    rel_lats: list[float] = []
    rel_misses = 0
    for i in range(sel.shape[0]):
        gains = np.zeros(int(k_cand), dtype=np.float64)
        g_hist = np.zeros((sel.shape[1], int(k_cand)), dtype=np.float64)
        for t in range(sel.shape[1]):
            cur_s = int(sel[i, t])
            st_name = str(states[i, t])
            susp = int(suspects[i, t])
            desired = np.full(int(k_cand), float(suppress_db), dtype=np.float64)
            desired[cur_s] = float(target_db)
            if st_name in ("SUSPECTED", "IN_PROGRESS") and 0 <= susp < int(k_cand) and susp != cur_s:
                desired[susp] = float(suspect_release_db)
            lam_vec = np.where(desired > gains, float(lam_release), float(lam_suppress))
            delta = np.clip(lam_vec * (desired - gains), -float(max_step_db), float(max_step_db))
            ng = np.clip(gains + delta, float(suppress_db), float(target_db))
            max_steps.append(float(np.max(np.abs(ng - gains))))
            gains = ng
            g_hist[t] = ng
        if y_post is not None and h_switch is not None:
            h0 = int(h_switch[i])
            yt = int(y_post[i])
            hits = np.where(g_hist[h0:, yt] >= -3.0)[0]
            if len(hits) > 0:
                rel_lats.append(float(hits[0] + 1) * float(hop_sec))
            else:
                rel_misses += 1
    return {
        "mean_max_channel_gain_step_db_per_hop": float(np.mean(max_steps)),
        "new_target_gain_release_p50_sec": float(np.median(rel_lats)) if rel_lats else float("nan"),
        "release_miss_rate": float(rel_misses / max(1, sel.shape[0])) if y_post is not None else 0.0,
    }


def _count_debounced_events(seq: np.ndarray, min_run_hops: int = 2) -> int:
    """Count distinct speaker changes where each new speaker persists `>= min_run_hops` hops."""
    if len(seq) < min_run_hops:
        return 0
    stable_curr: int | None = None
    run_cand: int | None = None
    run_len = 0
    events = 0
    for val in seq:
        c = int(val)
        if c == run_cand:
            run_len += 1
        else:
            run_cand = c
            run_len = 1
        if run_len >= min_run_hops:
            if stable_curr is None:
                stable_curr = c
            elif c != stable_curr:
                events += 1
                stable_curr = c
    return events


def compute_event_switch_metrics(
    steady_preds: np.ndarray,
    steady_targets: np.ndarray,
    sw_preds: np.ndarray,
    sw_target_post: np.ndarray,
    h_switch: np.ndarray,
    *,
    hop_sec: float = 0.5,
) -> dict[str, float]:
    """Compute product-level steady, debounced/undebounced FA/hr, latency, ESD, and recovery metrics."""
    n_st, t_hops = steady_preds.shape
    y_st_exp = np.broadcast_to(np.asarray(steady_targets, dtype=np.int64)[:, None], (n_st, t_hops))
    acc_hop = float(np.mean(steady_preds == y_st_exp))

    # Trial-level mode vote over 30s steady trial + undebounced vs debounced steady changes
    acc_30s_hits = []
    false_flips = 0
    debounced_events = 0
    post_anchor_events = 0
    anchor_h = min(4, max(0, t_hops - 1))
    for i in range(n_st):
        vals, cnts = np.unique(steady_preds[i], return_counts=True)
        acc_30s_hits.append(float(vals[int(np.argmax(cnts))] == int(steady_targets[i])))
        flips = steady_preds[i, 1:] != steady_preds[i, :-1]
        false_flips += int(np.sum(flips))
        post_anchor_events += int(np.sum(flips[anchor_h:]))
        debounced_events += _count_debounced_events(steady_preds[i], min_run_hops=2)

    total_steady_hours = max(1e-9, (n_st * t_hops * float(hop_sec)) / 3600.0)
    post_anchor_hours = max(1e-9, (n_st * max(1, t_hops - anchor_h) * float(hop_sec)) / 3600.0)
    undebounced_flips_per_hour = float(false_flips / total_steady_hours)
    debounced_events_per_hour = float(debounced_events / total_steady_hours)
    post_anchor_fa_per_hour = float(post_anchor_events / post_anchor_hours)

    # Event latency, miss rate, Expected Switch Duration (Geirnaert et al. 2019), and post-switch accuracy
    latencies: list[float] = []
    esd_list: list[float] = []
    misses = 0
    hits_by_win: dict[str, list[np.ndarray]] = {"2_5s": [], "5_0s": [], "10_0s": []}
    per_trans_by_win: dict[str, list[float]] = {"2_5s": [], "5_0s": [], "10_0s": []}
    for i in range(sw_preds.shape[0]):
        h0 = int(h_switch[i])
        yt_b = int(sw_target_post[i])
        post_seq = sw_preds[i, h0:]
        max_post_sec = len(post_seq) * float(hop_sec)

        for label, n_p in (("2_5s", 5), ("5_0s", 10), ("10_0s", 20)):
            h1 = min(t_hops, h0 + n_p)
            if h1 > h0:
                seg = (sw_preds[i, h0:h1] == yt_b).astype(np.float32)
                hits_by_win[label].append(seg)
                per_trans_by_win[label].append(float(np.mean(seg)))

        # Strictly require >= 2 consecutive correct hops inside post_seq (no final-hop relaxation)
        det_hop = None
        for idx in range(len(post_seq) - 1):
            if int(post_seq[idx]) == yt_b and int(post_seq[idx + 1]) == yt_b:
                det_hop = idx
                break
        if det_hop is not None:
            lat = float((det_hop + 1) * hop_sec)
            latencies.append(lat)
            esd_list.append(lat)
        else:
            misses += 1
            esd_list.append(max_post_sec)

    miss_rate = float(misses / max(1, sw_preds.shape[0]))
    p50_lat = float(np.percentile(latencies, 50)) if latencies else float("nan")
    p90_lat = float(np.percentile(latencies, 90)) if latencies else float("nan")
    p95_lat = float(np.percentile(latencies, 95)) if latencies else float("nan")

    return {
        "steady_acc_hop": acc_hop,
        "steady_acc_30s": float(np.mean(acc_30s_hits)) if acc_30s_hits else 0.0,
        "false_switches_per_hour": undebounced_flips_per_hour,
        "undebounced_flips_per_hour": undebounced_flips_per_hour,
        "debounced_events_per_hour": debounced_events_per_hour,
        "post_anchor_fa_per_hour": post_anchor_fa_per_hour,
        "miss_rate": miss_rate,
        "p50_latency_sec": p50_lat,
        "p90_latency_sec": p90_lat,
        "p95_latency_sec": p95_lat,
        "expected_switch_duration_sec": float(np.mean(esd_list)) if esd_list else float("nan"),
        "sw_2_5s_4way": float(np.mean(np.concatenate(hits_by_win["2_5s"]))) if hits_by_win["2_5s"] else 0.0,
        "sw_5_0s_4way": float(np.mean(np.concatenate(hits_by_win["5_0s"]))) if hits_by_win["5_0s"] else 0.0,
        "sw_10_0s_4way": float(np.mean(np.concatenate(hits_by_win["10_0s"]))) if hits_by_win["10_0s"] else 0.0,
        "sw_2_5s_per_trans_mean": float(np.mean(per_trans_by_win["2_5s"])) if per_trans_by_win["2_5s"] else 0.0,
        "sw_5_0s_per_trans_mean": float(np.mean(per_trans_by_win["5_0s"])) if per_trans_by_win["5_0s"] else 0.0,
        "sw_10_0s_per_trans_mean": float(np.mean(per_trans_by_win["10_0s"])) if per_trans_by_win["10_0s"] else 0.0,
    }


@dataclass
class ProductControllerConfig:
    """Configuration for ``ProductTriggerVerifyController``."""

    kin_trigger_thresh: float = 0.35
    imu_trig_weight: float = 0.40
    eog_trig_weight: float = 0.50
    gaze_dropout_thresh: float = 0.25
    min_switch_vad: float = 0.15
    vad_prior_gain: float = 0.80
    turntaking_prior_gain: float = 0.55
    covert_veto_margin: float = 0.15
    veto_min_sqi: float = 0.55
    veto_min_hops: int = 2
    clean_eeg_veto_hops: int = 7
    max_suspect_hops: int = 10
    sustain_confirm_hops: int = 4
    confirm_llr_thresh: float = 1.25
    slow_confirm_llr_thresh: float = 1.60
    rho_llr: float = 0.90
    base_hazard: float = 0.015
    hazard_gain: float = 0.35
    dwell_hops: int = 5
    anchor_hops: int = 4
    max_uncertainty: float = 0.985
    enable_ten_suspect: bool = False
    ten_hazard_thresh: float = 0.45
    hmm_confirm_margin: float = 0.07
    slow_hmm_margin: float = 0.12


class ProductTriggerVerifyController:
    """Strictly causal Trigger-and-Verify product controller with noisy-EEG priors.

    Combines:
      - Stage A (Fast Kinematic Trigger, 0.25-0.5s): Head turn + Gaze (or `EarEOG` fallback
        when optical gaze drops out) transitions into `SUSPECTED` for immediate asymmetric
        partial audio release (`-8 dB -> -2.5 dB`) and emits `kinematic_hazard`.
      - Stage B (Cortical Verification / Covert-Attention Veto): Accumulates `SQI_t`-weighted
        cortical LLR to confirm switches or veto casual glances when clean stationary EEG still
        tracks `current_candidate`.
      - Stage C (Noisy-EEG Context Priors): Active-speaker `VAD` competition masking and
        conversational turn-taking handoff priors stabilize decisions when `SQI_t` drops.
    """

    def __init__(self, k_cand: int = 4, config: ProductControllerConfig | None = None) -> None:
        self.k_cand = int(k_cand)
        if self.k_cand < 2:
            raise ValueError(f"Expected k_cand >= 2, got {k_cand}")
        self.cfg = config or ProductControllerConfig()
        self.reset()

    def reset(self) -> None:
        """Reset all causal controller, sticky posterior, LLR, VAD, and anchor states."""
        self.state = TransitionState.UNCERTAIN
        self.current_candidate: int | None = None
        self.proposed_candidate: int | None = None
        self.suspect_hops = 0
        self.hops_since_switch = 0
        self.hop_count = 0
        self.post = np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)
        self.llr = np.zeros(self.k_cand, dtype=np.float64)
        self._anchor_sum = np.zeros(self.k_cand, dtype=np.float64)
        self._prev_vad: np.ndarray | None = None

    def update(
        self,
        p_steady: np.ndarray,
        *,
        eeg_probs: np.ndarray | None = None,
        sqi: float = 1.0,
        gaze_scores: np.ndarray | None = None,
        gaze_conf: float = 0.0,
        imu_turn_toward: np.ndarray | None = None,
        vad: np.ndarray | None = None,
        ear_eog_scores: np.ndarray | None = None,
        ten_dest: np.ndarray | None = None,
        ten_hazard: float | None = None,
    ) -> dict[str, Any]:
        """Process one 0.5 s hop causally and emit state, target, suspect, hazard, and veto flag."""
        ps = np.asarray(p_steady, dtype=np.float64)
        if ps.shape != (self.k_cand,) or not np.all(np.isfinite(ps)) or np.any(ps < 0.0) or float(ps.sum()) <= 0.0:
            raise ValueError(f"Invalid p_steady: expected finite non-negative length {self.k_cand}")
        ps = np.clip(ps / float(ps.sum()), 1e-8, 1.0)
        ps /= float(ps.sum())

        if eeg_probs is None:
            pe = ps.copy()
        else:
            pe = np.asarray(eeg_probs, dtype=np.float64)
            pe = np.clip(pe / max(float(pe.sum()), 1e-12), 1e-8, 1.0)
            pe /= float(pe.sum())

        sqi_val = float(np.clip(sqi if np.isfinite(sqi) else 0.0, 0.0, 1.0))
        g_conf = float(np.clip(gaze_conf if np.isfinite(gaze_conf) else 0.0, 0.0, 1.0))
        g_sc = np.zeros(self.k_cand, dtype=np.float64) if gaze_scores is None else np.nan_to_num(np.asarray(gaze_scores, dtype=np.float64))
        imu_sc = np.zeros(self.k_cand, dtype=np.float64) if imu_turn_toward is None else np.nan_to_num(np.asarray(imu_turn_toward, dtype=np.float64))
        eog_sc = np.zeros(self.k_cand, dtype=np.float64) if ear_eog_scores is None else np.nan_to_num(np.asarray(ear_eog_scores, dtype=np.float64))

        # Contextual Active-Speaker VAD Competition + Conversational Turn-Taking Priors
        vad_vec: np.ndarray | None = None
        any_speech = False
        vad_log_prior = np.zeros(self.k_cand, dtype=np.float64)
        handoff_bonus = np.zeros(self.k_cand, dtype=np.float64)
        if vad is not None:
            vad_vec = np.clip(np.nan_to_num(np.asarray(vad, dtype=np.float64)), 0.0, 1.0)
            any_speech = bool(np.max(vad_vec) > 0.10)
            noise_scale = 0.25 + 0.75 * (1.0 - sqi_val)
            vad_log_prior = self.cfg.vad_prior_gain * noise_scale * (vad_vec - float(np.mean(vad_vec)))
            if self._prev_vad is not None and self.current_candidate is not None:
                cur_drop = (self._prev_vad[self.current_candidate] > 0.45) and (vad_vec[self.current_candidate] < 0.25)
                if cur_drop:
                    rising = (self._prev_vad < 0.35) & (vad_vec > 0.50)
                    handoff_bonus = np.where(rising, self.cfg.turntaking_prior_gain * noise_scale, 0.0)
            self._prev_vad = vad_vec.copy()

        # Kinematic trigger score: Optical Gaze + Head IMU, or EarEOG + Head IMU on optical dropout
        using_optical = g_conf >= self.cfg.gaze_dropout_thresh
        if using_optical:
            kin_vec = g_conf * g_sc + self.cfg.imu_trig_weight * imu_sc
        else:
            kin_vec = self.cfg.eog_trig_weight * eog_sc + self.cfg.imu_trig_weight * imu_sc

        unc = compute_normalized_entropy(ps)
        kin_energy = float(np.max(kin_vec) - np.min(kin_vec)) if self.k_cand >= 2 else 0.0

        # Warmup / initial selection
        if self.current_candidate is None:
            self.post = ps.copy()
            score0 = np.log(ps) + vad_log_prior + 0.35 * kin_vec
            self.current_candidate = int(np.argmax(score0))
            self.hop_count = 1
            self.hops_since_switch = self.cfg.dwell_hops
            self._anchor_sum = ps.copy()
            is_unc = (unc > self.cfg.max_uncertainty) and (kin_energy < self.cfg.kin_trigger_thresh)
            self.state = TransitionState.UNCERTAIN if is_unc else TransitionState.STEADY
            return {
                "state": self.state.name,
                "selected": self.current_candidate,
                "suspect": self.current_candidate,
                "change": False,
                "kinematic_hazard": 0.0,
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        self.hop_count += 1
        self.hops_since_switch += 1
        cur = int(self.current_candidate)

        if self.hop_count <= self.cfg.anchor_hops:
            self._anchor_sum += ps
            self.post = self._anchor_sum / float(self._anchor_sum.sum())
            if self.hop_count == self.cfg.anchor_hops and self.cfg.anchor_hops > 1:
                settled = int(np.argmax(self._anchor_sum))
                changed = (settled != cur) and not (unc > self.cfg.max_uncertainty and kin_energy < self.cfg.kin_trigger_thresh)
                if changed:
                    self.current_candidate = settled
                    self.hops_since_switch = 0
                cur = int(self.current_candidate)
            self.state = TransitionState.UNCERTAIN if (unc > self.cfg.max_uncertainty and kin_energy < self.cfg.kin_trigger_thresh) else TransitionState.STEADY
            return {
                "state": self.state.name,
                "selected": cur,
                "suspect": cur,
                "change": False,
                "kinematic_hazard": 0.0,
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        # Exact zero / pure-noise deadzone: never hallucinate switches without signal
        ten_hz_pre = float(np.clip(ten_hazard, 0.0, 1.0)) if (ten_hazard is not None and np.isfinite(ten_hazard)) else 0.0
        if unc > self.cfg.max_uncertainty and kin_energy < self.cfg.kin_trigger_thresh and sqi_val < 0.05 and ten_hz_pre < 0.20:
            self.state = TransitionState.UNCERTAIN
            self.proposed_candidate = None
            self.suspect_hops = 0
            self.llr[:] = 0.0
            return {
                "state": self.state.name,
                "selected": cur,
                "suspect": cur,
                "change": False,
                "kinematic_hazard": 0.0,
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        # Kinematic alternative relative to current candidate
        kin_margins = kin_vec - kin_vec[cur]
        kin_margins[cur] = -1e9
        if vad_vec is not None and any_speech:
            # VAD competition masking: never trigger kinematic switch to a silent speaker
            silent = vad_vec < self.cfg.min_switch_vad
            kin_margins = np.where(silent, -1e9, kin_margins)
        kin_cand = int(np.argmax(kin_margins))
        best_kin_margin = float(kin_margins[kin_cand])

        kin_triggered = best_kin_margin >= self.cfg.kin_trigger_thresh
        kin_hazard = float(np.clip(best_kin_margin / max(1e-6, self.cfg.kin_trigger_thresh), 0.0, 1.0)) if kin_triggered else 0.0
        ten_hz = float(np.clip(ten_hazard, 0.0, 1.0)) if (ten_hazard is not None and np.isfinite(ten_hazard)) else 0.0
        comb_hazard = max(kin_hazard, ten_hz)
        if ten_dest is not None:
            qd = np.asarray(ten_dest, dtype=np.float64)
            qd = np.clip(qd / max(float(qd.sum()), 1e-12), 1e-8, 1.0)
            qd /= float(qd.sum())
        else:
            qd = None

        # Update sticky Bayesian HMM posterior alongside SQI-weighted LLR
        h_eff = float(np.clip(self.cfg.base_hazard + self.cfg.hazard_gain * comb_hazard, self.cfg.base_hazard, 0.55))
        prior = (1.0 - h_eff) * self.post + (h_eff / max(1, self.k_cand - 1)) * (1.0 - self.post)
        log_obs = 0.65 * np.log(ps) + 0.35 * max(0.15, sqi_val) * np.log(pe) + vad_log_prior + handoff_bonus
        if qd is not None:
            log_obs = log_obs + 0.45 * np.log(qd)
        obs_blend = np.exp(log_obs)
        if vad_vec is not None and any_speech:
            obs_blend = np.where(vad_vec < self.cfg.min_switch_vad, obs_blend * 0.25, obs_blend)
        post_raw = prior * obs_blend
        p_sum = float(post_raw.sum())
        self.post = post_raw / p_sum if p_sum > 0.0 else np.full(self.k_cand, 1.0 / self.k_cand, dtype=np.float64)

        # Accumulate SQI-weighted neural + context LLR relative to current speaker
        w_eeg = 0.55 * max(0.15, sqi_val)
        w_steady = 0.85
        step_llr = (
            w_eeg * np.log(pe / pe[cur])
            + w_steady * np.log(ps / ps[cur])
            + vad_log_prior
            - vad_log_prior[cur]
            + handoff_bonus
            - handoff_bonus[cur]
            + 0.30 * np.maximum(0.0, kin_vec - kin_vec[cur])
        )
        if qd is not None:
            step_llr = step_llr + 0.45 * np.log(qd / qd[cur])
        if vad_vec is not None and any_speech:
            step_llr = np.where(vad_vec < self.cfg.min_switch_vad, step_llr - 1.5, step_llr)
        self.llr = np.clip(self.cfg.rho_llr * self.llr + step_llr, -3.0, 8.0)
        self.llr[cur] = 0.0

        # Active SUSPECTED state: fast partial release + cortical verify / covert-attention veto
        if self.proposed_candidate is not None:
            prop = int(self.proposed_candidate)
            self.suspect_hops += 1
            prop_kin_margin = float(kin_vec[prop] - kin_vec[cur])
            prop_kin_active = prop_kin_margin >= 0.45 * self.cfg.kin_trigger_thresh
            prop_ten_active = bool(
                self.cfg.enable_ten_suspect
                and (ten_hz >= 0.5 * self.cfg.ten_hazard_thresh)
                and (qd is not None and qd[prop] > qd[cur] or pe[prop] > pe[cur])
            )
            prop_hazard_active = prop_kin_active or prop_ten_active

            # Covert-Attention Veto:
            # 1) Immediate veto if casual glance returned before cortical confirmation (`glance_dropped`)
            # 2) Delayed cortical veto after `clean_eeg_veto_hops` (3.5s) if sustained gaze still clashes
            #    with clean EEG tracking `current` (prevents killing genuine switches during 1-3s EEG lag).
            glance_dropped = (
                (not prop_hazard_active)
                and (self.suspect_hops >= self.cfg.veto_min_hops)
                and (self.llr[prop] < 0.6 * self.cfg.confirm_llr_thresh)
            )
            clean_eeg_veto = (
                (sqi_val >= self.cfg.veto_min_sqi)
                and (self.suspect_hops >= self.cfg.clean_eeg_veto_hops)
                and ((pe[cur] - pe[prop]) >= self.cfg.covert_veto_margin)
                and (self.llr[prop] < 0.8 * self.cfg.confirm_llr_thresh)
            )
            timed_out = self.suspect_hops > self.cfg.max_suspect_hops
            if clean_eeg_veto or glance_dropped or timed_out:
                self.proposed_candidate = None
                self.suspect_hops = 0
                self.llr[prop] = min(0.0, self.llr[prop])
                self.state = TransitionState.STEADY
                return {
                    "state": self.state.name,
                    "selected": cur,
                    "suspect": cur,
                    "change": False,
                    "kinematic_hazard": 0.0,
                    "vetoed": bool(clean_eeg_veto or glance_dropped),
                    "used_eog_fallback": not using_optical,
                }

            # If a different candidate clearly took over kinematics, retarget proposal
            if kin_triggered and kin_cand != prop and best_kin_margin > prop_kin_margin + 0.10:
                self.proposed_candidate = kin_cand
                self.suspect_hops = 1
                prop = kin_cand
                prop_kin_active = True

            # Confirmation criteria: SQI-weighted LLR, sticky HMM posterior margin, or noisy-EEG kinematic sustain
            hmm_agree = (self.post[prop] > self.post[cur] + self.cfg.hmm_confirm_margin) and (pe[prop] >= pe[cur] - 0.08)
            sustain_noisy_ok = (
                prop_kin_active
                and (self.suspect_hops >= self.cfg.sustain_confirm_hops)
                and (sqi_val < 0.35 or (ps[prop] >= ps[cur] and pe[prop] >= pe[cur] - 0.04))
            )
            if self.hops_since_switch >= self.cfg.dwell_hops and (
                self.llr[prop] >= self.cfg.confirm_llr_thresh or hmm_agree or sustain_noisy_ok
            ):
                self.current_candidate = prop
                self.proposed_candidate = None
                self.suspect_hops = 0
                self.hops_since_switch = 0
                self.llr[:] = 0.0
                self.state = TransitionState.CONFIRMED
                return {
                    "state": self.state.name,
                    "selected": prop,
                    "suspect": prop,
                    "change": True,
                    "kinematic_hazard": kin_hazard,
                    "vetoed": False,
                    "used_eog_fallback": not using_optical,
                }

            self.state = TransitionState.IN_PROGRESS if self.suspect_hops >= 2 else TransitionState.SUSPECTED
            return {
                "state": self.state.name,
                "selected": cur,
                "suspect": prop,
                "change": False,
                "kinematic_hazard": max(kin_hazard, 0.5),
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        # Enter SUSPECTED on fast kinematic trigger or (when enabled) TEN hazard + separate destination evidence
        ten_triggered = False
        ten_dest_cand = cur
        if self.cfg.enable_ten_suspect and ten_hz >= self.cfg.ten_hazard_thresh:
            dest_score = 0.45 * np.log(pe) + 0.35 * np.log(ps) + (0.55 * np.log(qd) if qd is not None else 0.0)
            if vad_vec is not None and any_speech:
                dest_score = np.where(vad_vec < self.cfg.min_switch_vad, -1e9, dest_score)
            dest_score[cur] = -1e9
            ten_dest_cand = int(np.argmax(dest_score))
            if dest_score[ten_dest_cand] > -1e8:
                ten_triggered = True

        if (kin_triggered or ten_triggered) and self.hops_since_switch >= self.cfg.dwell_hops:
            prop_cand = kin_cand if kin_triggered else ten_dest_cand
            self.proposed_candidate = prop_cand
            self.suspect_hops = 1
            self.llr[prop_cand] = max(0.0, self.llr[prop_cand])
            self.state = TransitionState.SUSPECTED
            return {
                "state": self.state.name,
                "selected": cur,
                "suspect": prop_cand,
                "change": False,
                "kinematic_hazard": max(kin_hazard, ten_hz if ten_triggered else 0.0),
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        # Stationary-head covert attention confirmation via clean neural LLR or sticky HMM posterior
        hmm_cand = int(np.argmax(self.post))
        best_other = hmm_cand if (hmm_cand != cur and self.post[hmm_cand] > self.post[cur] + max(0.05, self.cfg.slow_hmm_margin - 0.02)) else int(np.argmax(self.llr))
        slow_ok = (self.llr[best_other] >= self.cfg.slow_confirm_llr_thresh) or (self.post[best_other] > self.post[cur] + self.cfg.slow_hmm_margin)
        if (
            best_other != cur
            and self.hops_since_switch >= self.cfg.dwell_hops
            and slow_ok
            and (sqi_val >= 0.35 or (vad_vec is not None and vad_vec[best_other] >= self.cfg.min_switch_vad))
        ):
            self.current_candidate = best_other
            self.proposed_candidate = None
            self.suspect_hops = 0
            self.hops_since_switch = 0
            self.llr[:] = 0.0
            self.state = TransitionState.CONFIRMED
            return {
                "state": self.state.name,
                "selected": best_other,
                "suspect": best_other,
                "change": True,
                "kinematic_hazard": 0.5,
                "vetoed": False,
                "used_eog_fallback": not using_optical,
            }

        self.state = TransitionState.STEADY
        return {
            "state": self.state.name,
            "selected": cur,
            "suspect": cur,
            "change": False,
            "kinematic_hazard": 0.0,
            "vetoed": False,
            "used_eog_fallback": not using_optical,
        }


class CalibratedLogLinearFusion:
    """Validation-calibrated log-linear fusion over M probability streams `(N, T, K)`."""

    def __init__(self, n_streams: int) -> None:
        self.n_streams = int(n_streams)
        self.weights = np.full(self.n_streams, 1.0 / max(1, self.n_streams), dtype=np.float64)
        self.inv_temp = 1.0

    def fit(self, probs_list: list[np.ndarray], y_true: np.ndarray, *, steps: int = 120, lr: float = 0.08) -> "CalibratedLogLinearFusion":
        """Fit simplex weights + inverse temperature on held-out validation subjects."""
        if len(probs_list) != self.n_streams:
            raise ValueError(f"Expected {self.n_streams} streams, got {len(probs_list)}")
        logs = [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0)) for p in probs_list]
        lp_stack = np.stack(logs, axis=0)  # (M, N, T, K)
        n_b, n_t, k_c = lp_stack.shape[1:]
        y_exp = np.broadcast_to(np.asarray(y_true, dtype=np.int64)[:, None], (n_b, n_t)).reshape(-1)
        lp_flat = lp_stack.reshape(self.n_streams, n_b * n_t, k_c)

        u = np.zeros(self.n_streams, dtype=np.float64)
        log_it = 0.0
        m_u, v_u = np.zeros_like(u), np.zeros_like(u)
        m_t, v_t = 0.0, 0.0
        for step_i in range(1, int(steps) + 1):
            eu = np.exp(u - np.max(u))
            w = eu / np.sum(eu)
            it = math.exp(float(np.clip(log_it, -2.0, 2.0)))
            z = it * np.tensordot(w, lp_flat, axes=(0, 0))  # (N*T, K)
            z = z - np.max(z, axis=-1, keepdims=True)
            ez = np.exp(z)
            pr = ez / np.maximum(np.sum(ez, axis=-1, keepdims=True), 1e-12)
            diff = pr.copy()
            diff[np.arange(len(y_exp)), y_exp] -= 1.0
            diff /= float(len(y_exp))

            g_w = it * np.einsum("nk,mnk->m", diff, lp_flat)
            g_u = w * (g_w - float(np.sum(w * g_w)))
            g_it = float(np.sum(diff * np.tensordot(w, lp_flat, axes=(0, 0)))) * it

            b1, b2, eps = 0.9, 0.999, 1e-8
            m_u = b1 * m_u + (1.0 - b1) * g_u
            v_u = b2 * v_u + (1.0 - b2) * (g_u * g_u)
            m_t = b1 * m_t + (1.0 - b1) * g_it
            v_t = b2 * v_t + (1.0 - b2) * (g_it * g_it)
            u -= lr * (m_u / (1.0 - b1 ** step_i)) / (np.sqrt(v_u / (1.0 - b2 ** step_i)) + eps)
            log_it -= lr * (m_t / (1.0 - b1 ** step_i)) / (math.sqrt(v_t / (1.0 - b2 ** step_i)) + eps)

        eu = np.exp(u - np.max(u))
        self.weights = eu / np.sum(eu)
        self.inv_temp = math.exp(float(np.clip(log_it, -2.0, 2.0)))
        return self

    def predict(self, probs_list: list[np.ndarray]) -> np.ndarray:
        logs = [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0)) for p in probs_list]
        z = np.zeros_like(logs[0])
        for w, lp in zip(self.weights, logs):
            z = z + float(w) * lp
        z = self.inv_temp * z
        z = z - np.max(z, axis=-1, keepdims=True)
        ez = np.exp(z)
        return (ez / np.maximum(np.sum(ez, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def rollout_product_controller(
    p_steady: np.ndarray,
    *,
    eeg_probs: np.ndarray,
    sqi_hop: np.ndarray,
    gaze_scores: np.ndarray,
    gaze_conf: np.ndarray,
    imu_turn: np.ndarray,
    vad: np.ndarray,
    ear_eog: np.ndarray,
    ten_dest: np.ndarray,
    ten_hazard: np.ndarray,
    config: ProductControllerConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out ``ProductTriggerVerifyController`` over `(N, T, K)` streams."""
    n_b, n_t, k_c = p_steady.shape
    preds = np.zeros((n_b, n_t), dtype=np.int64)
    states = np.empty((n_b, n_t), dtype=object)
    suspects = np.zeros((n_b, n_t), dtype=np.int64)
    ctrl = ProductTriggerVerifyController(k_cand=k_c, config=config)
    for bi in range(n_b):
        ctrl.reset()
        for ti in range(n_t):
            res = ctrl.update(
                p_steady[bi, ti],
                eeg_probs=eeg_probs[bi, ti],
                sqi=float(sqi_hop[bi, ti]),
                gaze_scores=gaze_scores[bi, ti],
                gaze_conf=float(gaze_conf[bi, ti]),
                imu_turn_toward=imu_turn[bi, ti],
                vad=vad[bi, ti],
                ear_eog_scores=ear_eog[bi, ti],
                ten_dest=ten_dest[bi, ti],
                ten_hazard=float(ten_hazard[bi, ti]),
            )
            preds[bi, ti] = int(res["selected"])
            states[bi, ti] = res["state"]
            suspects[bi, ti] = int(res["suspect"])
    return preds, states, suspects


def calibrate_trigger_verify_pareto(
    val_st: dict[str, np.ndarray],
    val_sw: dict[str, np.ndarray],
    y_st: np.ndarray,
    y_post: np.ndarray,
    h_sw: np.ndarray,
    *,
    enable_ten_suspect: bool = True,
    acc_floor: float = 0.65,
    rel_p50_ceil: float = 4.0,
    fast_grid: bool = False,
    max_val_trials: int = 400,
) -> tuple[ProductControllerConfig, dict[str, Any], list[dict[str, Any]]]:
    """Constrained validation-only Pareto calibration for ``ProductControllerConfig``.

    Minimizes ``(FA/hr / 100.0) + 2.0 * Miss + 0.15 * ESD + 0.20 * P50`` subject to
    ``steady_acc_30s >= acc_floor`` and ``rel_p50_sec <= rel_p50_ceil``, with graceful
    minimum-violation fallback if no candidate satisfies both constraints on a fold.
    """
    n_val = int(len(y_st))
    if max_val_trials > 0 and n_val > max_val_trials:
        sub_idx = np.linspace(0, n_val - 1, int(max_val_trials), dtype=np.int64)
        val_st = {k: v[sub_idx] for k, v in val_st.items()}
        val_sw = {k: v[sub_idx] for k, v in val_sw.items()}
        y_st = y_st[sub_idx]
        y_post = y_post[sub_idx]
        h_sw = h_sw[sub_idx]

    # 12-point (8 in fast_grid) grid spanning fast-switch to low-FA (<100/hr) regimes
    regime_pts = (
        (0.015, 0.95, 1.30, 0.07, 0.12),
        (0.008, 1.45, 1.95, 0.16, 0.24),
        (0.004, 1.95, 2.60, 0.26, 0.36),
    )
    if fast_grid:
        regime_pts = (regime_pts[0], regime_pts[2])
    candidates: list[ProductControllerConfig] = []
    for dwell in (5, 9):
        for ten_th in (0.35, 0.55):
            for b_haz, c_llr, s_llr, h_m, sh_m in regime_pts:
                candidates.append(
                    ProductControllerConfig(
                        dwell_hops=dwell,
                        base_hazard=b_haz,
                        ten_hazard_thresh=ten_th,
                        confirm_llr_thresh=c_llr,
                        slow_confirm_llr_thresh=s_llr,
                        hmm_confirm_margin=h_m,
                        slow_hmm_margin=sh_m,
                        enable_ten_suspect=enable_ten_suspect,
                    )
                )

    frontier: list[dict[str, Any]] = []
    best_feas: tuple[float, ProductControllerConfig, dict[str, Any]] | None = None
    best_fallback: tuple[float, ProductControllerConfig, dict[str, Any]] | None = None

    for cfg in candidates:
        st_p, st_s, st_u = rollout_product_controller(
            val_st["p_steady"], eeg_probs=val_st["eeg_probs"], sqi_hop=val_st["sqi_hop"],
            gaze_scores=val_st["gaze_scores"], gaze_conf=val_st["gaze_conf"], imu_turn=val_st["imu_turn"],
            vad=val_st["vad"], ear_eog=val_st["ear_eog"], ten_dest=val_st["ten_dest"], ten_hazard=val_st["ten_hazard"],
            config=cfg,
        )
        sw_p, sw_s, sw_u = rollout_product_controller(
            val_sw["p_steady"], eeg_probs=val_sw["eeg_probs"], sqi_hop=val_sw["sqi_hop"],
            gaze_scores=val_sw["gaze_scores"], gaze_conf=val_sw["gaze_conf"], imu_turn=val_sw["imu_turn"],
            vad=val_sw["vad"], ear_eog=val_sw["ear_eog"], ten_dest=val_sw["ten_dest"], ten_hazard=val_sw["ten_hazard"],
            config=cfg,
        )
        m = compute_event_switch_metrics(st_p, y_st, sw_p, y_post, h_sw)
        g_asym = simulate_asymmetric_gain_trajectory(sw_p, sw_s, sw_u, y_post=y_post, h_switch=h_sw, k_cand=val_st["p_steady"].shape[-1])
        rel_p50 = float(g_asym["new_target_gain_release_p50_sec"])
        p50 = float(m["p50_latency_sec"]) if np.isfinite(m["p50_latency_sec"]) else 20.0
        esd = float(m["expected_switch_duration_sec"]) if np.isfinite(m["expected_switch_duration_sec"]) else 20.0
        debfa = float(m["debounced_events_per_hour"])
        miss = float(m["miss_rate"])
        acc30 = float(m["steady_acc_30s"])

        obj = (debfa / 100.0) + 2.0 * miss + 0.15 * esd + 0.20 * p50
        viol = max(0.0, acc_floor - acc30) * 10.0 + (max(0.0, rel_p50 - rel_p50_ceil) if np.isfinite(rel_p50) else 5.0)
        feasible = (acc30 >= acc_floor) and np.isfinite(rel_p50) and (rel_p50 <= rel_p50_ceil)
        rec = {
            "dwell_hops": cfg.dwell_hops,
            "ten_hazard_thresh": cfg.ten_hazard_thresh,
            "confirm_llr_thresh": cfg.confirm_llr_thresh,
            "slow_confirm_llr_thresh": cfg.slow_confirm_llr_thresh,
            "steady_acc_30s": acc30,
            "debounced_events_per_hour": debfa,
            "miss_rate": miss,
            "p50_latency_sec": p50,
            "rel_p50_sec": rel_p50,
            "expected_switch_duration_sec": esd,
            "feasible": feasible,
            "objective": float(obj),
        }
        frontier.append(rec)
        if feasible and (best_feas is None or obj < best_feas[0]):
            best_feas = (obj, cfg, rec)
        fb_score = viol * 100.0 + obj
        if best_fallback is None or fb_score < best_fallback[0]:
            best_fallback = (fb_score, cfg, rec)

    chosen = best_feas if best_feas is not None else best_fallback
    assert chosen is not None
    return chosen[1], chosen[2], frontier
