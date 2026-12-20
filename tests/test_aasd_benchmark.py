"""Smoke test for AASD real-switch benchmark script."""

from __future__ import annotations

import importlib

import numpy as np

s107 = importlib.import_module("scripts.107_aasd_real_switch_benchmark")


def test_aasd_real_switch_benchmark_smoke() -> None:
    rng = np.random.default_rng(7)
    n_trials = 24
    n_hops = 120
    eeg = rng.normal(0.0, 1.0, size=(n_trials, 3840, 8)).astype(np.float32)
    aud = rng.uniform(0.0, 1.0, size=(n_trials, 2, 8, 3840)).astype(np.float32)
    y_seq = np.zeros((n_trials, n_hops), dtype=np.int64)
    haz_seq = np.zeros((n_trials, n_hops), dtype=np.float32)
    soft_seq = np.zeros((n_trials, n_hops, 2), dtype=np.float32)
    for i in range(n_trials):
        y_seq[i, 60:] = 1
        haz_seq[i, 59:64] = 1.0
        soft_seq[i, :60, 0] = 1.0
        soft_seq[i, 60:, 1] = 1.0
    subjects = np.repeat(np.arange(6) + 1, 4).astype(np.int64)

    res = s107.run_aasd_benchmark(
        {"eeg": eeg, "aud": aud, "y_seq": y_seq, "haz_seq": haz_seq, "soft_seq": soft_seq, "subjects": subjects},
        fast_gate=True, eeg_epochs=1, ten_epochs=2,
    )
    assert "base_ten" in res and "carta_crf_llr" in res
    assert 0.0 <= res["carta_crf_llr"]["auroc"] <= 1.0
