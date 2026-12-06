"""Regression (FIX.md 2026-12-07): baseline attacks that craft a float update
against the norm bound must use B_t in update units, B_t / 2**quant_bits.
B_t is a norm of the quantized update, so passing raw B_t made
scale-to-threshold land 2**16 times past the bound."""
import numpy as np

from attacks.baseline_norm_attacks import craft_scale_to_threshold, craft_low_and_slow
from fl.client import quantize, center_mod_p_mask, bound_in_update_units


def _quantized_norm(delta, bits=16):
    return float(np.linalg.norm(center_mod_p_mask(quantize(delta, bits=bits)).astype(np.float64)))


def test_scale_to_threshold_lands_just_under_the_quantized_bound():
    rng = np.random.default_rng(0)
    delta = rng.normal(0, 1e-3, size=5000)
    B_t = 3.0e5  # a quantized-unit bound
    q_norm = _quantized_norm(craft_scale_to_threshold(delta, bound_in_update_units(B_t), rng=rng))
    assert 0.93 * B_t < q_norm < 0.97 * B_t


def test_low_and_slow_lands_at_its_target_ratio():
    rng = np.random.default_rng(1)
    delta = rng.normal(0, 1e-3, size=5000)
    B_t = 3.0e5
    q_norm = _quantized_norm(craft_low_and_slow(delta, bound_in_update_units(B_t), rng=rng))
    assert 0.28 * B_t < q_norm < 0.32 * B_t


def test_raw_bound_overshoots_by_two_to_the_bits():
    rng = np.random.default_rng(2)
    delta = rng.normal(0, 1e-3, size=5000)
    B_t = 3.0e5
    ratio = _quantized_norm(craft_scale_to_threshold(delta, B_t, rng=rng)) / B_t
    assert ratio > 1e4  # what the 2026-11 grid runs did
