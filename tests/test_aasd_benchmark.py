"""Smoke test for AASD real-switch dual-path multiband benchmark script."""

from __future__ import annotations

import importlib

import numpy as np

s107 = importlib.import_module("scripts.107_aasd_real_switch_benchmark")


def test_aasd_real_switch_benchmark_smoke() -> None:
    rng = np.random.default_rng(7)
    n_trials = 18
    n_t = 640  # 10s @ 64 Hz for fast CPU smoke
    n_hops = n_t // 32
    ear_mb = rng.normal(0.0, 1.0, size=(n_trials, n_t, 6, 4)).astype(np.float32)
    ear_env = rng.normal(0.0, 1.0, size=(n_trials, n_t, 6)).astype(np.float32)
    mot_mb = rng.normal(0.0, 1.0, size=(n_trials, n_t, 6, 4)).astype(np.float32)
    mot_env = rng.normal(0.0, 1.0, size=(n_trials, n_t, 6)).astype(np.float32)
    aud = rng.uniform(0.0, 1.0, size=(n_trials, 2, 8, n_t)).astype(np.float32)
    y_seq = np.zeros((n_trials, n_hops), dtype=np.int64)
    haz_seq = np.zeros((n_trials, n_hops), dtype=np.float32)
    soft_seq = np.zeros((n_trials, n_hops, 2), dtype=np.float32)
    motor_blank = np.ones((n_trials, n_hops), dtype=bool)
    for i in range(n_trials):
        y_seq[i, 10:] = 1
        haz_seq[i, 9:13] = 1.0
        soft_seq[i, :10, 0] = 1.0
        soft_seq[i, 10:, 1] = 1.0
        motor_blank[i, 6:15] = False
    subjects = np.repeat(np.arange(6) + 1, 3).astype(np.int64)

    res = s107.run_aasd_dualpath_benchmark(
        {
            "ear_mb": ear_mb, "ear_env": ear_env, "mot_mb": mot_mb, "mot_env": mot_env,
            "aud": aud, "y_seq": y_seq, "haz_seq": haz_seq, "soft_seq": soft_seq,
            "motor_blank": motor_blank, "subjects": subjects,
        },
        eval_mode="loto", fast_gate=True, epochs=1,
    )
    assert len(res["arms"]) == 5
    for av in res["arms"].values():
        assert av["zero_eeg_spread"] < 1e-5
        for k in ("motor_blanked_2w", "all_steady_2w", "switch_auroc", "shuffled_doa_mb_2w"):
            assert k in av
