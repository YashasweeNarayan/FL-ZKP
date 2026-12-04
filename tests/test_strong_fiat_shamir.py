"""Strong Fiat-Shamir regression (2026-12-05). The weak-FS forgery: pick
responses and commitments first, compute the challenge, then SOLVE for the
statement points, P_i = c^{-1} (s*B_i - R_i). Under the old hashing (bases
and commitments only) that yields an accepting AND-proof for points whose
discrete logs to their bases are unrelated -- i.e. a proof with no
witness. With the statement hashed in, P_i would have to be chosen before
c is known, so the same recipe fails."""
import pytest

from crypto.ristretto import backend_name

if backend_name() is None:
    pytest.skip("needs a ristretto255 backend", allow_module_level=True)

from crypto.ristretto import Point, Scalar, fiat_shamir_challenge, scalar_mul_base
from crypto.schnorr_nizk import AndProof, and_prove, and_verify, linear_prove, linear_verify

TX = b"strong-fs-test"


def _weak_fs_forgery(bases):
    s = Scalar.random()
    Rs = [Point.hash_to_point(b"R%d" % i) for i in range(len(bases))]
    c = fiat_shamir_challenge(TX, *[b.b for b in bases], *[r.b for r in Rs])  # the OLD challenge
    c_inv = c.invert()
    Ps = [(B.scalar_mul(s) - R).scalar_mul(c_inv) for B, R in zip(bases, Rs)]
    return AndProof(Rs, s), Ps


def test_weak_fs_forgery_would_have_satisfied_the_old_check():
    """Sanity: the forged transcript satisfies the verification equations
    under the OLD challenge, i.e. the attack is real, not a strawman."""
    bases = [Point.base(), Point.hash_to_point(b"B1"), Point.hash_to_point(b"B2")]
    proof, Ps = _weak_fs_forgery(bases)
    c_old = fiat_shamir_challenge(TX, *[b.b for b in bases], *[r.b for r in proof.commitments])
    for R, P, B in zip(proof.commitments, Ps, bases):
        assert B.scalar_mul(proof.response) == R + P.scalar_mul(c_old)


def test_weak_fs_forgery_is_rejected_now():
    bases = [Point.base(), Point.hash_to_point(b"B1"), Point.hash_to_point(b"B2")]
    proof, Ps = _weak_fs_forgery(bases)
    assert not and_verify(proof, Ps, bases, TX)


def test_honest_and_proof_still_verifies():
    x = Scalar.random()
    bases = [Point.base(), Point.hash_to_point(b"B1")]
    proof = and_prove(x, bases, TX)
    assert and_verify(proof, [B.scalar_mul(x) for B in bases], bases, TX)


def test_linear_relation_proof_two_witnesses():
    a, b = Scalar.random(), Scalar.random()
    G, H = Point.base(), Point.hash_to_point(b"H")
    st = [([(G, 0)], scalar_mul_base(a)), ([(G, 0), (H, 1)], scalar_mul_base(a) + H.scalar_mul(b))]
    pr = linear_prove([a, b], st, TX)
    assert linear_verify(pr, st, 2, TX)
    bad = [st[0], ([(G, 0), (H, 1)], scalar_mul_base(a) + H.scalar_mul(b + Scalar.from_int(1)))]
    assert not linear_verify(pr, bad, 2, TX)
    assert not linear_verify(pr, st, 2, TX + b"x")
