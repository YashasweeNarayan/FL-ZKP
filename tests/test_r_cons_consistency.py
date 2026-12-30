"""Regression tests for the 2026-12-05 R_cons rewrite (FIX.md "R_cons
anonymity and soundness fix"). Each test fails on the previous R_cons:

  * it put the client's public key on the wire (anonymity break);
  * V4 checked the proof against the proof's own copies of the key images,
    not the ring signature's, and never looked at the escrow (no binding);
  * an escrow of ANOTHER client's key (identity laundering) went through.
"""
import pickle

import pytest

from crypto.ristretto import backend_name

if backend_name() is None:
    pytest.skip("needs a ristretto255 backend", allow_module_level=True)

from crypto import clsag
from crypto.elgamal_threshold import encrypt
from crypto.r_cons import (RConsProof, opened_identity_ring_index, prove_consistency, rcons_transcript,
                           verify_consistency)
from crypto.ristretto import Point, Scalar, scalar_mul_base

RHO_T, RHO_E = b"round-7", b"epoch-1"
N = 6


@pytest.fixture(scope="module")
def world():
    sks = [Scalar.random() for _ in range(N)]
    ring = [scalar_mul_base(s) for s in sks]
    tsk = Scalar.random()
    pk_trace = scalar_mul_base(tsk)
    return sks, ring, tsk, pk_trace


def _submission(world, signer, escrowed=None, message=b"m"):
    sks, ring, _, pk_trace = world
    escrowed = signer if escrowed is None else escrowed
    e = Scalar.random()
    ct = encrypt(ring[escrowed], pk_trace, ephemeral=e)
    sig = clsag.sign(sks[signer], signer, ring, message + ct.c1.b + ct.c2.b, RHO_T, RHO_E)
    c_k = Point.hash_to_point(b"c_k" + message)
    tx = rcons_transcript(c_k, b"h" * 32, b"s" * 64)
    return sig, ct, e, tx


def test_honest_proof_verifies_against_the_signature_and_escrow(world):
    sks, ring, _, pk_trace = world
    sig, ct, e, tx = _submission(world, 2)
    pr = prove_consistency(sks[2], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)
    assert verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)


def test_the_proof_carries_no_public_key(world):
    """Anonymity regression: no ring member's key, in any encoding the
    proof object holds, may appear in what is sent."""
    sks, ring, _, pk_trace = world
    sig, ct, e, tx = _submission(world, 4)
    pr = prove_consistency(sks[4], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)
    wire = pickle.dumps(pr)
    for P in ring:
        assert P.b not in wire
    assert set(vars(pr)) == {"proof", "vrf_tag"} and pr.vrf_tag is None
    assert len(pr.proof.commitments) == 4 and len(pr.proof.responses) == 2


def test_escrow_of_someone_elses_key_cannot_be_proved(world):
    """Identity laundering: signer 1 escrows client 3's key. With sk_1 and the
    true ephemeral, the honest prover's output must not verify."""
    sks, ring, _, pk_trace = world
    sig, ct, e, tx = _submission(world, signer=1, escrowed=3)
    pr = prove_consistency(sks[1], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)
    assert not verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)


def test_proof_does_not_transfer_to_another_submission(world):
    sks, ring, _, pk_trace = world
    sig_a, ct_a, e_a, tx_a = _submission(world, 0, message=b"a")
    sig_b, ct_b, _, tx_b = _submission(world, 5, message=b"b")
    pr = prove_consistency(sks[0], e_a, sig_a.key_image_round, sig_a.key_image_epoch, ct_a, RHO_T, RHO_E, pk_trace, tx_a)
    # someone else's key images, someone else's escrow, another update's transcript
    assert not verify_consistency(pr, sig_b.key_image_round, sig_b.key_image_epoch, ct_a, RHO_T, RHO_E, pk_trace, tx_a)
    assert not verify_consistency(pr, sig_a.key_image_round, sig_a.key_image_epoch, ct_b, RHO_T, RHO_E, pk_trace, tx_a)
    assert not verify_consistency(pr, sig_a.key_image_round, sig_a.key_image_epoch, ct_a, RHO_T, RHO_E, pk_trace, tx_b)
    # next round's scope
    assert not verify_consistency(pr, sig_a.key_image_round, sig_a.key_image_epoch, ct_a, b"round-8", RHO_E, pk_trace, tx_a)


def test_escrow_under_a_different_trace_key_is_rejected(world):
    sks, ring, _, pk_trace = world
    rogue = scalar_mul_base(Scalar.random())
    e = Scalar.random()
    ct = encrypt(ring[2], rogue, ephemeral=e)
    sig = clsag.sign(sks[2], 2, ring, b"m" + ct.c1.b + ct.c2.b, RHO_T, RHO_E)
    tx = rcons_transcript(Point.hash_to_point(b"c"), b"h" * 32, b"s" * 64)
    pr = prove_consistency(sks[2], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, rogue, tx)
    assert verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, rogue, tx)
    assert not verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)


def test_opening_lands_on_the_signer(world):
    from crypto.elgamal_threshold import ElGamalCiphertext
    sks, ring, tsk, pk_trace = world
    sig, ct, e, tx = _submission(world, 3)
    opened = ct.c2 - ct.c1.scalar_mul(tsk)          # plain decryption with the full key, for the test
    assert opened_identity_ring_index(opened, ring) == 3
    assert opened_identity_ring_index(scalar_mul_base(Scalar.random()), ring) is None
    assert isinstance(ct, ElGamalCiphertext)


def test_a_non_proof_object_is_rejected(world):
    sks, ring, _, pk_trace = world
    sig, ct, e, tx = _submission(world, 2)
    assert not verify_consistency(object(), sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)
    assert isinstance(prove_consistency(sks[2], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E,
                                        pk_trace, tx), RConsProof)


def test_vrf_tag_is_proven_and_gives_the_clients_own_sampling_bit(world):
    """2026-12-06 (N11): the published VRF tag must be the client's own
    VRF point for this round, so the server recomputes exactly the bit the
    client's VRF gave it; a tag from another key or another round fails."""
    from crypto.r_cons import sampling_decision
    from crypto.vrf import evaluate, is_sampled
    sks, ring, _, pk_trace = world
    sig, ct, e, tx = _submission(world, 2)
    alpha = b"vrf-round-7"
    pr = prove_consistency(sks[2], e, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx,
                           vrf_alpha=alpha)
    assert verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx,
                              vrf_alpha=alpha)
    own = evaluate(sks[2], ring[2], alpha)
    assert pr.vrf_tag == own.gamma
    for p in (0.1, 0.25, 0.5, 0.9):
        assert sampling_decision(pr, p) == is_sampled(own.beta, p)
    # wrong round alpha, missing alpha, swapped tag
    assert not verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx,
                                  vrf_alpha=b"vrf-round-8")
    assert not verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx)
    pr.vrf_tag = evaluate(sks[3], ring[3], alpha).gamma
    assert not verify_consistency(pr, sig.key_image_round, sig.key_image_epoch, ct, RHO_T, RHO_E, pk_trace, tx,
                                  vrf_alpha=alpha)
    for P in ring:
        assert P != own.gamma
