"""Regression (FIX.md 2026-12-08): zero norms of unsampled clients must not
drive the norm bound towards 0."""
import numpy as np

from fl.norm_rule import compute_threshold, update_threshold_ema, update_threshold_from_sampled


def _round_norms(rng, n=50, p=0.25):
    sampled = rng.random(n) < p
    return np.where(sampled, rng.normal(10_000, 1_000, n).clip(1), 0.0)


def test_bound_tracks_honest_norms_with_zero_updates_present():
    rng = np.random.default_rng(0)
    th = compute_threshold(rng.normal(10_000, 1_000, 10))
    for _ in range(30):
        th = update_threshold_from_sampled(th, _round_norms(rng))
    assert 10_000 < th.B_t < 20_000


def test_old_update_collapses_with_zero_updates_present():
    rng = np.random.default_rng(0)
    th = compute_threshold(rng.normal(10_000, 1_000, 10))
    for _ in range(30):
        th = update_threshold_ema(th, _round_norms(rng))
    assert th.B_t < 10_000 * 0.7 ** 20  # what the runs did


def test_no_sampled_norm_keeps_previous_bound():
    th = compute_threshold(np.array([1.0, 2.0, 3.0]))
    assert update_threshold_from_sampled(th, np.zeros(50)) is th


def test_sketch_slack_widens_once_and_does_not_compound():
    from fl.norm_rule import with_sketch_slack
    th = compute_threshold(np.array([100.0, 101.0, 102.0, 99.0, 98.0]))
    once = with_sketch_slack(th, 0.05)
    twice = with_sketch_slack(once, 0.05)
    assert abs(once.B_t / th.B_t - np.sqrt(1.05)) < 1e-12
    assert twice.B_t == once.B_t
    assert with_sketch_slack(th, 0.0) is th
