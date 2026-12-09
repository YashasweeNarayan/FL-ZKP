"""proof-fixes branch (2026-12-10): the two changes Lemma 2 and Lemma 4
need, each shown against the attack it closes.

Lemma 4 -- wraparound weights in {0,1} from SHAKE-256 (was +-1 from an LCG).
  Half-integral residue: h = (L+1)/2 satisfies 2h = 1 (mod L). Put h in
  four sketch coordinates. With +-1 weights every test sum is h * (even)
  = small (mod L), so every test passes, and v = 4h^2 = 1 (mod L): a sketch
  with coordinates ~2^251 reads as norm^2 = 1. With {0,1} weights a test
  sum is h * (number of ones), out of the window whenever that number is
  odd -- probability 1/2 per test.

Lemma 2 -- ring-signature hash binds both scopes.
  Plus the properties the proof establishes, checked on the code:
  linkability within a scope, unlinkable tags across scopes, and an
  honest client's key image cannot be put on another signer's signature.
"""
from __future__ import annotations

import numpy as np
import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip("no ristretto255 backend (set JANUS_ALLOW_PURE_PYTHON_GROUP=1)", allow_module_level=True)

from crypto import clsag
from crypto import norm_proof as NP
from crypto.pedersen import commit as pedersen_commit
from crypto.rangeproof import prove_range, verify_range, recompose_commitment
from crypto.ristretto import Scalar, group_order, scalar_mul_base

MODEL_DIM, DENSITY, QUANT_BITS = 200, 1 / 3, 16


def _old_pm1_weights(seed: bytes, m: int, n_tests: int):
    """The pre-2026-12-10 generator, kept here only to show the attack it allowed."""
    import hashlib
    tests = []
    for t in range(n_tests):
        h = hashlib.sha256(seed + b":wrap:" + t.to_bytes(4, "little")).digest()
        st = int.from_bytes(h, "little")
        w = []
        for _ in range(m):
            st = (st * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
            w.append(1 if (st >> 63) else -1)
        tests.append(w)
    return tests


def _centred(x, L):
    x %= L
    return x - L if x > L // 2 else x


def _half_integral_sketch(m=16):
    L = group_order()
    h = (L + 1) // 2
    y = [0] * m
    for i in range(4):
        y[i] = h
    return y, L


# ---------------------------------------------------------------- Lemma 4

def test_weights_are_independent_fair_bits():
    ws = NP.subset_sum_challenge(seed=b"bits", m=8192, n_tests=40)
    assert all(set(w) <= {0, 1} for w in ws)
    flat = np.array(ws, dtype=float)
    assert abs(flat.mean() - 0.5) < 0.01                      # 327,680 bits
    assert len({tuple(w) for w in ws}) == 40                  # tests differ
    # adjacent-bit correlation ~ 0 (an LCG's top bits are not independent in the proof's sense)
    a, b = flat[:, :-1].ravel() - 0.5, flat[:, 1:].ravel() - 0.5
    assert abs(float(np.mean(a * b))) < 0.01


def test_half_integral_sketch_reads_as_norm_one():
    y, L = _half_integral_sketch()
    assert sum(v * v for v in y) % L == 1
    assert min(abs(_centred(v, L)) for v in y[:4]) > 2 ** 250


def test_half_integral_sketch_passes_every_old_pm1_test():
    y, L = _half_integral_sketch()
    window = NP.wraparound_window(len(y), MODEL_DIM, DENSITY, QUANT_BITS)
    sums = [_centred(sum(w * v for w, v in zip(ws, y)), L) for ws in _old_pm1_weights(b"r", len(y), 40)]
    assert all(abs(s) <= 2 for s in sums)                     # h * even = small
    assert all(-window <= s <= window for s in sums)


def test_half_integral_sketch_fails_new_01_tests():
    y, L = _half_integral_sketch()
    window = NP.wraparound_window(len(y), MODEL_DIM, DENSITY, QUANT_BITS)
    sums = [_centred(sum(w * v for w, v in zip(ws, y)), L) for ws in NP.subset_sum_challenge(b"r", len(y), 40)]
    out = sum(1 for s in sums if not (-window <= s <= window))
    assert out >= 10                                          # ~20 of 40 expected; P(out = 0) = 2^-40


def test_half_integral_attack_rejected_by_server_V3():
    """End to end through fl/server.py's V3, with real commitments and proofs."""
    import fl.server as server
    y, L = _half_integral_sketch()
    m = len(y)
    commitment_point = pedersen_commit(Scalar.from_int(777), Scalar.random()).point
    transcript = b"norm_proof:" + commitment_point.b
    sc, y_bl, _ = NP.commit_sketch(y, transcript)
    sc.v = sum(v * v for v in y) % L                          # reports v = 1
    seed = b"sigma-half"
    weights = NP.subset_sum_challenge(seed=NP.wraparound_seed(seed, sc, transcript), m=m, n_tests=16)
    window = NP.wraparound_window(m, MODEL_DIM, DENSITY, QUANT_BITS)
    n_bits = max(8, int(np.ceil(np.log2(max(2 * window + 2, 2)))))
    bindings, rps = [], []
    for j, w in enumerate(weights):
        tx = transcript + b":wrap:" + j.to_bytes(4, "little")
        s = _centred(sum(wi * yi for wi, yi in zip(w, y)), L)
        rp, ab = prove_range(min(max(s + window, 0), (1 << n_bits) - 1), n_bits)
        bindings.append(NP.prove_wraparound_binding(y, y_bl, w, window, tx, recompose_commitment(rp), ab))
        rps.append(rp)
    from types import SimpleNamespace
    ph2 = SimpleNamespace(sketch_commitment=sc, wraparound_bindings=bindings, wraparound_range_proofs=rps)
    assert NP.verify_sketch_commitment(sc, transcript, norm_bound_sq=10 ** 6)   # v = 1 passes the bound
    assert not server.check_V3_norm_bound(ph2, 1000.0, commitment_point, m, MODEL_DIM,
                                           seed, QUANT_BITS, DENSITY, 16)


def test_honest_sketch_still_passes_V3_with_01_weights():
    import fl.server as server
    rng = np.random.default_rng(3)
    y = [int(v) for v in rng.integers(-50, 51, size=16)]
    m = len(y)
    commitment_point = pedersen_commit(Scalar.from_int(778), Scalar.random()).point
    transcript = b"norm_proof:" + commitment_point.b
    sc, y_bl, _ = NP.commit_sketch(y, transcript)
    seed = b"sigma-honest"
    weights = NP.subset_sum_challenge(seed=NP.wraparound_seed(seed, sc, transcript), m=m, n_tests=16)
    window = NP.wraparound_window(m, MODEL_DIM, DENSITY, QUANT_BITS)
    n_bits = max(8, int(np.ceil(np.log2(max(2 * window + 2, 2)))))
    bindings, rps = [], []
    for j, w in enumerate(weights):
        tx = transcript + b":wrap:" + j.to_bytes(4, "little")
        rp, ab = prove_range(sum(wi * yi for wi, yi in zip(w, y)) + window, n_bits)
        assert verify_range(rp)
        bindings.append(NP.prove_wraparound_binding(y, y_bl, w, window, tx, recompose_commitment(rp), ab))
        rps.append(rp)
    from types import SimpleNamespace
    ph2 = SimpleNamespace(sketch_commitment=sc, wraparound_bindings=bindings, wraparound_range_proofs=rps)
    norm = float(np.sqrt(sum(v * v for v in y) / (m * DENSITY))) * 1.01
    assert server.check_V3_norm_bound(ph2, norm, commitment_point, m, MODEL_DIM, seed, QUANT_BITS, DENSITY, 16)


# ---------------------------------------------------------------- Lemma 2

@pytest.fixture(scope="module")
def ring4():
    sks = [Scalar.random() for _ in range(4)]
    return sks, [scalar_mul_base(sk) for sk in sks]


def test_signature_does_not_verify_under_another_scope(ring4):
    sks, ring = ring4
    sig = clsag.sign(sks[1], 1, ring, b"m", b"round-5", b"epoch-0")
    assert clsag.verify_with_scopes(sig, b"m", b"round-5", b"epoch-0")
    assert not clsag.verify_with_scopes(sig, b"m", b"round-6", b"epoch-0")
    assert not clsag.verify_with_scopes(sig, b"m", b"round-5", b"epoch-1")


def test_transcript_binds_both_scopes(ring4):
    _, ring = ring4
    I = scalar_mul_base(Scalar.from_int(5))
    base = clsag._transcript(ring, b"m", b"r", b"e", I, I)
    assert base != clsag._transcript(ring, b"m", b"r2", b"e", I, I)
    assert base != clsag._transcript(ring, b"m", b"r", b"e2", I, I)
    # length prefixes: moving a byte between message and scope changes the hash input
    assert clsag._transcript(ring, b"ab", b"c", b"e", I, I) != clsag._transcript(ring, b"a", b"bc", b"e", I, I)


def test_linkable_within_a_round_and_an_epoch(ring4):
    sks, ring = ring4
    a = clsag.sign(sks[2], 2, ring, b"m1", b"round-5", b"epoch-0")
    b = clsag.sign(sks[2], 2, ring, b"m2", b"round-5", b"epoch-0")
    c = clsag.sign(sks[2], 2, ring, b"m3", b"round-9", b"epoch-0")
    assert clsag.same_round_same_signer(a.key_image_round, b.key_image_round)
    assert a.key_image_epoch.b == c.key_image_epoch.b                # same epoch pseudonym
    assert a.key_image_round.b != c.key_image_round.b                # rounds differ


def test_epoch_tags_change_across_epochs(ring4):
    sks, ring = ring4
    e0 = clsag.sign(sks[0], 0, ring, b"m", b"round-24", b"epoch-0").key_image_epoch
    e1 = clsag.sign(sks[0], 0, ring, b"m", b"round-25", b"epoch-1").key_image_epoch
    assert e0.b != e1.b
    assert all(e0.b != pk.b and e1.b != pk.b for pk in ring)


def test_honest_key_image_cannot_be_moved_onto_another_signature(ring4):
    """Non-slanderability, on the code: the attacker (index 3) signs, then
    swaps in honest client 0's key images from the same round and epoch."""
    sks, ring = ring4
    honest = clsag.sign(sks[0], 0, ring, b"h", b"round-5", b"epoch-0")
    forged = clsag.sign(sks[3], 3, ring, b"evil", b"round-5", b"epoch-0")
    forged.key_image_round = honest.key_image_round
    forged.key_image_epoch = honest.key_image_epoch
    assert not clsag.verify_with_scopes(forged, b"evil", b"round-5", b"epoch-0")
