"""FIX.md F7 (V3 norm-check redesign) -- crypto/norm_proof.py and its
wiring into fl/server.py::check_V3_norm_bound.

Runs under the test-only pure-Python ristretto255 backend
(JANUS_ALLOW_PURE_PYTHON_GROUP=1), same as tests/test_ristretto_pure.py.
Skips cleanly if that env var is unset (no real rbcl in this sandbox,
see crypto/ristretto.py).
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest

# Gate on whether ANY group backend is live, not on which one. With rbcl
# installed (Colab) these run against real libsodium; in a network-less
# sandbox they run against the pure-Python backend when
# JANUS_ALLOW_PURE_PYTHON_GROUP=1 selects it; with neither they skip.
#
# Gating on the env var alone -- as the first version of these files did --
# meant the whole F7 suite SKIPPED on Colab, which is the one place it most
# needs to run: the pure-Python backend proves the algebra, only rbcl proves
# the bindings.
from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip(
        "no ristretto255 backend available: install rbcl, or set "
        "JANUS_ALLOW_PURE_PYTHON_GROUP=1 to use the test-only pure-Python "
        "backend (crypto/_ristretto_py.py)",
        allow_module_level=True,
    )

from crypto import norm_proof as NP
from crypto.rangeproof import prove_range, verify_range, recompose_commitment
from crypto.ristretto import Point, Scalar
from crypto.pedersen import commit as pedersen_commit, commit_sum, verify_opening
from crypto.ristretto import Scalar, backend_name
from crypto.sketch import int_sketch_norm_sq_bound


def test_a_group_backend_is_live():
    """Which backend is live is printed by the notebooks; what matters
    here is that one IS, since every assertion below is meaningless
    against a stub."""
    assert backend_name() in ("rbcl", "pure-python (TEST ONLY)")


# --------------------------------------------------------------------
# F7c: square proof
# --------------------------------------------------------------------

def test_square_proof_honest():
    y = Scalar.from_int(37)
    r_y, r_c = Scalar.random(), Scalar.random()
    C_y = pedersen_commit(y, r_y)
    C_c = pedersen_commit(Scalar.from_int(37 * 37), r_c)
    pf = NP.prove_square(y, r_y, r_c, b"tx")
    assert NP.verify_square(pf, C_y.point, C_c.point, b"tx")


def test_square_proof_rejects_wrong_square():
    y = Scalar.from_int(37)
    r_y, r_c = Scalar.random(), Scalar.random()
    C_y = pedersen_commit(y, r_y)
    pf = NP.prove_square(y, r_y, r_c, b"tx")
    C_c_bad = pedersen_commit(Scalar.from_int(37 * 37 + 1), r_c)
    assert not NP.verify_square(pf, C_y.point, C_c_bad.point, b"tx")


def test_square_proof_rejects_wrong_base_value():
    y = Scalar.from_int(37)
    r_y, r_c = Scalar.random(), Scalar.random()
    C_c = pedersen_commit(Scalar.from_int(37 * 37), r_c)
    pf = NP.prove_square(y, r_y, r_c, b"tx")
    C_y_bad = pedersen_commit(Scalar.from_int(38), r_y)
    assert not NP.verify_square(pf, C_y_bad.point, C_c.point, b"tx")


# --------------------------------------------------------------------
# F7b/c: full per-coordinate sketch commitment
# --------------------------------------------------------------------

Y_VEC = [5, -3, 0, 12, -7]


def test_sketch_commitment_honest():
    sc, y_bl, sq_bl = NP.commit_sketch(Y_VEC, b"client0:round0")
    assert sc.v == sum(v * v for v in Y_VEC)
    assert NP.verify_sketch_commitment(sc, b"client0:round0", norm_bound_sq=10 ** 9)


def test_sketch_commitment_rejects_over_bound():
    sc, _, _ = NP.commit_sketch(Y_VEC, b"client0:round0")
    assert not NP.verify_sketch_commitment(sc, b"client0:round0", norm_bound_sq=10)


def test_sketch_commitment_rejects_swapped_proofs():
    sc, _, _ = NP.commit_sketch(Y_VEC, b"client0:round0")
    sc_bad = copy.deepcopy(sc)
    sc_bad.square_proofs[0], sc_bad.square_proofs[1] = sc_bad.square_proofs[1], sc_bad.square_proofs[0]
    assert not NP.verify_sketch_commitment(sc_bad, b"client0:round0", norm_bound_sq=10 ** 9)


def test_sketch_commitment_rejects_mismatched_v():
    sc, _, _ = NP.commit_sketch(Y_VEC, b"client0:round0")
    sc_bad = copy.deepcopy(sc)
    sc_bad.v = sc.v + 1
    assert not NP.verify_sketch_commitment(sc_bad, b"client0:round0", norm_bound_sq=10 ** 9)


def test_sketch_commitment_wrong_transcript_rejected():
    sc, _, _ = NP.commit_sketch(Y_VEC, b"client0:round0")
    assert not NP.verify_sketch_commitment(sc, b"client0:round1", norm_bound_sq=10 ** 9)


# --------------------------------------------------------------------
# F7e: cross-client aggregate check
# --------------------------------------------------------------------

def test_aggregate_sketch_check_honest_and_isolates_bad_coordinate():
    y1, y2 = [1, 2, 3], [4, -2, 1]
    sc1, y_bl1, _ = NP.commit_sketch(y1, b"c1")
    sc2, y_bl2, _ = NP.commit_sketch(y2, b"c2")
    true_agg = [a + b for a, b in zip(y1, y2)]
    sum_bl = [y_bl1[i] + y_bl2[i] for i in range(3)]

    ok, bad = NP.verify_aggregate_sketch([sc1.y_commitments, sc2.y_commitments], sum_bl, true_agg)
    assert ok and bad == []

    ok2, bad2 = NP.verify_aggregate_sketch([sc1.y_commitments, sc2.y_commitments], sum_bl, [9, 9, 9])
    assert not ok2 and bad2 == [0, 1, 2]

    bad_agg = list(true_agg)
    bad_agg[1] += 1
    ok3, bad3 = NP.verify_aggregate_sketch([sc1.y_commitments, sc2.y_commitments], sum_bl, bad_agg)
    assert not ok3 and bad3 == [1]


# --------------------------------------------------------------------
# F7d: hidden wraparound test (binding + range proof, no cleartext
# test value or blinding ever produced on the wire)
# --------------------------------------------------------------------

MODEL_DIM, DENSITY, QUANT_BITS = 1000, 1.0 / 3.0, 16


def _wraparound_round(y_vec, m, seed=b"seed", n_tests=4):
    window = NP.wraparound_window(m, MODEL_DIM, DENSITY, QUANT_BITS)
    weights_list = NP.subset_sum_challenge(seed, m, n_tests=n_tests)
    n_bits = max(8, int(np.ceil(np.log2(max(2 * window + 2, 2)))))
    return window, weights_list, n_bits


def test_wraparound_window_is_tight_against_pmask():
    """The whole point of deriving the window from quant_bits instead
    of P_MASK//2 (see wraparound_window's docstring): a P_MASK-sized
    shift in a single coordinate must dwarf the honest window, not be
    swamped by it."""
    m = 32
    window = NP.wraparound_window(m, MODEL_DIM, DENSITY, QUANT_BITS)
    P_MASK = 2 ** 61 - 1
    assert window < P_MASK / 1000  # window is many orders of magnitude below one P_MASK step


def test_wraparound_binding_honest_roundtrip():
    sc, y_bl, _ = NP.commit_sketch(Y_VEC, b"c0")
    m = len(Y_VEC)
    window, weights_list, n_bits = _wraparound_round(Y_VEC, m)
    for j, w in enumerate(weights_list):
        tx = b"c0:wrap:" + j.to_bytes(4, "little")
        s = sum(wi * yi for wi, yi in zip(w, Y_VEC))
        shifted = s + window
        assert 0 <= shifted < (1 << n_bits)
        rp, agg_bl = prove_range(shifted, n_bits)
        bp = NP.prove_wraparound_binding(Y_VEC, y_bl, w, window, tx, recompose_commitment(rp), agg_bl)
        assert verify_range(rp)
        C_j = recompose_commitment(rp)
        assert NP.verify_wraparound_binding(C_j, bp, w, sc.y_commitments, window, tx)


def test_wraparound_binding_rejects_mismatched_weights():
    sc, y_bl, _ = NP.commit_sketch(Y_VEC, b"c0")
    m = len(Y_VEC)
    window, weights_list, n_bits = _wraparound_round(Y_VEC, m)
    w0, w1 = weights_list[0], weights_list[1]
    s = sum(wi * yi for wi, yi in zip(w0, Y_VEC))
    shifted = min(max(s + window, 0), (1 << n_bits) - 1)
    rp, agg_bl = prove_range(shifted, n_bits)
    bp = NP.prove_wraparound_binding(Y_VEC, y_bl, w0, window, b"tx", recompose_commitment(rp), agg_bl)
    assert not NP.verify_wraparound_binding(recompose_commitment(rp), bp, w1, sc.y_commitments, window, b"tx")


def test_wraparound_catches_pmask_sized_shift():
    """A client that sketches a wrapped representative for one
    coordinate (q_j +-> q_j + P_MASK) must land outside the honest
    window on at least one of several random +-1 tests."""
    m = 5
    P_MASK = 2 ** 61 - 1
    weights_list = NP.subset_sum_challenge(b"seed-round0", m, n_tests=8)
    window = NP.wraparound_window(m, MODEL_DIM, DENSITY, QUANT_BITS)
    y_wrapped = list(Y_VEC)
    y_wrapped[2] += P_MASK
    outside = sum(
        1 for w in weights_list
        if abs(sum(wi * yi for wi, yi in zip(w, y_wrapped))) > window
    )
    assert outside >= 1


# --------------------------------------------------------------------
# F7f: group-testing blame localization
# --------------------------------------------------------------------

def test_localize_fault_narrows_to_bad_clients():
    clients = list(range(20))
    bad_set = {7, 13}

    def check(group):
        return not (set(group) & bad_set)

    res = NP.localize_fault(clients, coordinate=0, seed=b"roundseed",
                             check_group_opens_correctly=check, min_group_size=2)
    flat = set()
    for g in res.suspect_groups:
        flat |= set(g)
    assert bad_set <= flat
    assert len(flat) < len(clients)


def test_localize_fault_no_fault_means_no_suspects():
    clients = list(range(20))

    def check(group):
        return True  # never fails

    res = NP.localize_fault(clients, coordinate=0, seed=b"roundseed",
                             check_group_opens_correctly=check, min_group_size=2)
    assert res.suspect_groups == []


# --------------------------------------------------------------------
# Integration: fl/server.py::check_V3_norm_bound against a hand-built
# submission (mirrors what fl/client.py::round_step_phase2 produces,
# without needing torch for this test).
# --------------------------------------------------------------------

def _build_phase2(y_vec, commitment_point, sketch_seed, sketch_dim, n_tests=8):
    transcript = b"norm_proof:" + commitment_point.b
    sc, y_bl, _ = NP.commit_sketch(y_vec, transcript)
    weights_list = NP.subset_sum_challenge(seed=NP.wraparound_seed(sketch_seed, sc, transcript), m=sketch_dim, n_tests=n_tests)
    window = NP.wraparound_window(sketch_dim, MODEL_DIM, DENSITY, QUANT_BITS)
    n_bits = max(8, int(np.ceil(np.log2(max(2 * window + 2, 2)))))
    bindings, rps = [], []
    for j, w in enumerate(weights_list):
        tx = transcript + b":wrap:" + j.to_bytes(4, "little")
        s = sum(wi * yi for wi, yi in zip(w, y_vec))
        shifted = min(max(s + window, 0), (1 << n_bits) - 1)
        rp, agg_bl = prove_range(shifted, n_bits)
        bp = NP.prove_wraparound_binding(y_vec, y_bl, w, window, tx, recompose_commitment(rp), agg_bl)
        bindings.append(bp)
        rps.append(rp)
    from types import SimpleNamespace
    return SimpleNamespace(sketch_commitment=sc, wraparound_bindings=bindings, wraparound_range_proofs=rps)


def test_server_check_V3_accepts_honest_in_bound_submission():
    import fl.server as server
    commitment_point = pedersen_commit(Scalar.from_int(999), Scalar.random()).point
    sketch_seed = b"sigma_t_round1"
    sketch_dim = 32
    rng = np.random.default_rng(3)
    y_vec = [int(v) for v in rng.integers(-5, 5, size=sketch_dim)]
    phase2 = _build_phase2(y_vec, commitment_point, sketch_seed, sketch_dim)
    B_t = 500.0
    assert server.check_V3_norm_bound(phase2, B_t, commitment_point, sketch_dim, MODEL_DIM,
                                       sketch_seed, QUANT_BITS, DENSITY, 8)


def test_server_check_V3_rejects_over_bound_submission():
    import fl.server as server
    commitment_point = pedersen_commit(Scalar.from_int(12345), Scalar.random()).point
    sketch_seed = b"sigma_t_round0"
    sketch_dim = 32
    rng = np.random.default_rng(0)
    y_vec = [int(v) for v in rng.integers(-50, 50, size=sketch_dim)]
    phase2 = _build_phase2(y_vec, commitment_point, sketch_seed, sketch_dim)
    B_t = 50.0  # too tight for this y_vec
    assert not server.check_V3_norm_bound(phase2, B_t, commitment_point, sketch_dim, MODEL_DIM,
                                           sketch_seed, QUANT_BITS, DENSITY, 8)


def test_server_check_V3_rejects_mismatched_sketch_seed():
    """A server using the wrong sigma_t derives different public
    weights than the client proved against -- must reject, not just
    happen to disagree with an attacker."""
    import fl.server as server
    commitment_point = pedersen_commit(Scalar.from_int(999), Scalar.random()).point
    sketch_seed = b"sigma_t_round1"
    sketch_dim = 32
    rng = np.random.default_rng(3)
    y_vec = [int(v) for v in rng.integers(-5, 5, size=sketch_dim)]
    phase2 = _build_phase2(y_vec, commitment_point, sketch_seed, sketch_dim)
    assert not server.check_V3_norm_bound(phase2, 500.0, commitment_point, sketch_dim, MODEL_DIM,
                                           b"WRONG_SEED", QUANT_BITS, DENSITY, 8)


def test_server_check_V3_rejects_swapped_wraparound_proof():
    import fl.server as server
    commitment_point = pedersen_commit(Scalar.from_int(999), Scalar.random()).point
    sketch_seed = b"sigma_t_round1"
    sketch_dim = 32
    rng = np.random.default_rng(3)
    y_vec = [int(v) for v in rng.integers(-5, 5, size=sketch_dim)]
    phase2 = _build_phase2(y_vec, commitment_point, sketch_seed, sketch_dim)
    phase2.wraparound_range_proofs[0], phase2.wraparound_range_proofs[1] = (
        phase2.wraparound_range_proofs[1], phase2.wraparound_range_proofs[0]
    )
    assert not server.check_V3_norm_bound(phase2, 500.0, commitment_point, sketch_dim, MODEL_DIM,
                                           sketch_seed, QUANT_BITS, DENSITY, 8)


# --------------------------------------------------------------------
# 2026-12-05: the mod-L wraparound attack on V3 when the wraparound
# weights are known before y is committed (FIX.md "V3 weights after
# commitment"). Two coordinates j, k whose public weights are opposite in
# every test carry X and X, so X cancels in every weighted sum; X is a
# square root mod L of (s/2) for a small s, so y_j^2 + y_k^2 = 2X^2 = s
# mod L and the claimed v stays tiny. Against weights derived from
# sigma_t alone this passes every V3 check with |X| ~ 2^250.
# --------------------------------------------------------------------

def _sqrt_mod_prime(a, p):
    """Tonelli-Shanks; returns None if a is not a QR mod p."""
    a %= p
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2; s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p; i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def _seed_with_free_coordinate(base_seed, sketch_dim, n_known):
    """A round seed whose first `n_known` weight vectors (derived from the
    seed alone, i.e. KNOWN before commitment) all put weight 0 on some
    coordinate. With {0,1} weights (2026-12-10) that coordinate is
    unconstrained by every known test -- the {0,1} analogue of the +-1
    attack's cancelling pair."""
    for k in range(256):
        seed = base_seed + bytes([k])
        ws = NP.subset_sum_challenge(seed=seed, m=sketch_dim, n_tests=n_known)
        free = [i for i in range(sketch_dim) if all(w[i] == 0 for w in ws)]
        if free:
            return seed, free[0], ws
    raise AssertionError("no seed with a free coordinate")


def _wrap_attack_phase2(sketch_seed, sketch_dim, n_tests, commitment_point, weights_from):
    from crypto.ristretto import group_order
    L = group_order()
    rng = np.random.default_rng(5)
    y = [int(v) for v in rng.integers(-3, 4, size=sketch_dim)]
    sketch_seed, free_i, old_w = _seed_with_free_coordinate(sketch_seed, sketch_dim, 4)
    # X^2 = s (mod L) for a small s, with |X| ~ 2^250: v stays tiny.
    X = next(r for s in range(3, 400) if (r := _sqrt_mod_prime(s, L)) and 2 ** 200 < r < L - 2 ** 200)
    y[free_i] = X
    transcript = b"norm_proof:" + commitment_point.b
    sc, y_bl, _ = NP.commit_sketch(y, transcript)
    sc.v = sum(v * v for v in y) % L                      # the attacker reports v mod L
    weights_list = old_w[:n_tests] if weights_from == "sigma_t" else NP.subset_sum_challenge(
        seed=NP.wraparound_seed(sketch_seed, sc, transcript), m=sketch_dim, n_tests=n_tests)
    window = NP.wraparound_window(sketch_dim, MODEL_DIM, DENSITY, QUANT_BITS)
    n_bits = max(8, int(np.ceil(np.log2(max(2 * window + 2, 2)))))
    bindings, rps = [], []
    for j, w in enumerate(weights_list):
        tx = transcript + b":wrap:" + j.to_bytes(4, "little")
        s = sum(wi * yi for wi, yi in zip(w, y)) % L
        s = s - L if s > L // 2 else s                    # centred representative
        shifted = min(max(s + window, 0), (1 << n_bits) - 1)
        rp, agg_bl = prove_range(shifted, n_bits)
        bindings.append(NP.prove_wraparound_binding(y, y_bl, w, window, tx, recompose_commitment(rp), agg_bl))
        rps.append(rp)
    from types import SimpleNamespace
    return SimpleNamespace(sketch_commitment=sc, wraparound_bindings=bindings, wraparound_range_proofs=rps), \
        weights_list, window, transcript, sketch_seed


def test_wraparound_attack_passes_if_weights_are_known_in_advance():
    """Demonstrates the attack the 2026-12-05 change closes: every check V3
    performs passes, with weights derived from sigma_t alone."""
    commitment_point = pedersen_commit(Scalar.from_int(4242), Scalar.random()).point
    ph2, weights, window, tx, _ = _wrap_attack_phase2(b"sigma-known", 16, 4, commitment_point, "sigma_t")
    assert NP.verify_sketch_commitment(ph2.sketch_commitment, tx, norm_bound_sq=10 ** 6)
    for j, w in enumerate(weights):
        tj = tx + b":wrap:" + j.to_bytes(4, "little")
        assert verify_range(ph2.wraparound_range_proofs[j])
        assert NP.verify_wraparound_binding(recompose_commitment(ph2.wraparound_range_proofs[j]),
                                            ph2.wraparound_bindings[j], w,
                                            ph2.sketch_commitment.y_commitments, window, tj)


def test_wraparound_attack_is_rejected_with_weights_after_commitment():
    import fl.server as server
    commitment_point = pedersen_commit(Scalar.from_int(4243), Scalar.random()).point
    ph2, _, _, _, seed = _wrap_attack_phase2(b"sigma-known", 16, 16, commitment_point, "after_commitment")
    assert not server.check_V3_norm_bound(ph2, 1000.0, commitment_point, 16, MODEL_DIM,
                                           seed, QUANT_BITS, DENSITY, 16)


# --------------------------------------------------------------------
# 2026-12-06: batch verification of the wraparound bindings must accept
# exactly what per-test verification accepts.
# --------------------------------------------------------------------

def _bindings_for(y_vec, n_tests, seed=b"batch"):
    tx = b"norm_proof:batch-test"
    sc, y_bl, _ = NP.commit_sketch(y_vec, tx)
    weights = NP.subset_sum_challenge(seed=NP.wraparound_seed(seed, sc, tx), m=len(y_vec), n_tests=n_tests)
    window = NP.wraparound_window(len(y_vec), MODEL_DIM, DENSITY, QUANT_BITS)
    n_bits = max(8, (2 * window + 2).bit_length())
    Cs, bps, txs = [], [], []
    for j, w in enumerate(weights):
        tj = tx + b":wrap:" + j.to_bytes(4, "little")
        s = sum(wi * yi for wi, yi in zip(w, y_vec))
        rp, ab = prove_range(s + window, n_bits)
        C = recompose_commitment(rp)
        Cs.append(C); txs.append(tj)
        bps.append(NP.prove_wraparound_binding(y_vec, y_bl, w, window, tj, C, ab))
    return sc, weights, window, Cs, bps, txs


def test_batch_verification_accepts_honest_bindings_and_matches_single():
    y = [3, -1, 4, -1, 5, -9, 2, 6]
    sc, weights, window, Cs, bps, txs = _bindings_for(y, 5)
    for C, bp, w, tj in zip(Cs, bps, weights, txs):
        assert NP.verify_wraparound_binding(C, bp, w, sc.y_commitments, window, tj)
    assert NP.verify_wraparound_bindings_batch(Cs, bps, weights, sc.y_commitments, window, txs)


def test_batch_verification_rejects_one_bad_binding():
    y = [3, -1, 4, -1, 5, -9, 2, 6]
    sc, weights, window, Cs, bps, txs = _bindings_for(y, 5)
    from crypto.schnorr_nizk import SchnorrProof
    bad = list(bps)
    bad[2] = SchnorrProof(bad[2].commitment, bad[2].response + Scalar.from_int(1))
    assert not NP.verify_wraparound_bindings_batch(Cs, bad, weights, sc.y_commitments, window, txs)
    # a binding moved to another test's slot
    swapped = list(bps); swapped[0], swapped[1] = swapped[1], swapped[0]
    assert not NP.verify_wraparound_bindings_batch(Cs, swapped, weights, sc.y_commitments, window, txs)
    # a different range-proof commitment for one test
    Cs2 = list(Cs); Cs2[3] = Cs2[3] + Point.base()
    assert not NP.verify_wraparound_bindings_batch(Cs2, bps, weights, sc.y_commitments, window, txs)
    # wrong length
    assert not NP.verify_wraparound_bindings_batch(Cs[:-1], bps, weights, sc.y_commitments, window, txs)


def test_msm_plus_minus_one_fast_path_matches_scalar_multiplication():
    from crypto.ristretto import msm, group_order
    pts = [Point.hash_to_point(bytes([i])) for i in range(6)]
    for ws in ([1, -1, 1, 1, -1, 0], [-1, -1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 2, -1, -3, 1, 0]):
        ref = None
        for w, P in zip(ws, pts):
            if w % group_order() == 0:
                continue
            t = P.scalar_mul(Scalar.from_int(w % group_order()))
            ref = t if ref is None else ref + t
        got = msm(ws, pts)
        if ref is None:
            from crypto.ristretto import identity
            assert got == identity()
        else:
            assert got == ref
