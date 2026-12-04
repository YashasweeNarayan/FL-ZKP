"""R_cons: the cross-component consistency relation (ARCHITECTURE.md §5.4).
EC-DEPENDENT.

The relation (rewritten 2026-12-05, FIX.md "R_cons anonymity and
soundness fix"). Witness (sk, e); public statement taken FROM THE
SUBMISSION ITSELF -- its ring signature's two key images and its escrow
ciphertext -- plus the public round/epoch scopes and PK_trace:

    I_t = sk * H_p(rho_t)               (round tag; = the ring signature's key image)
    P_e = sk * H_p(rho_e)               (epoch pseudonym; = the ring signature's key image)
    c1  = e  * G                        (escrow ciphertext, first half)
    c2  = sk * G + e * PK_trace         (escrow ciphertext, second half: Enc(PK_trace, sk*G; e))

proved with one Maurer linear-relation Sigma-protocol (crypto/schnorr_nizk.py
`linear_prove`), strong Fiat-Shamir, transcript bound to the update's
commitment c_k and the hash of the masked vector. The dual-scope ring
signature already proves that the sk behind I_t and P_e is the secret
key of some ring member; R_cons adds that the escrow encrypts THAT
member's public key. Consequences:

  * identity laundering (an attacker pairing its own update with an
    escrow of someone else's key) is impossible without the victim's sk:
    the escrow must encrypt sk*G for the same sk as the key images;
  * no public key, and no VRF point, appears on the wire -- the previous
    version of this module put pk = sk*G and the VRF point gamma in the
    proof object in the clear, which de-anonymized every submission to
    anyone who saw phase 2, and it verified the proof against its own
    copies of the key images rather than the signature's, so the proof
    tied nothing to the submission. Both are fixed here; see
    tests/test_r_cons_consistency.py for the regression tests.

Sampling. The VRF sampling decision is not part of the public statement:
publishing the VRF point would tell the server who was sampled. The
sampling disjunction ("b = 0 => q = nu") is still not enforced in zero
knowledge; `prove_sampling_disjunction`/`verify_sampling_disjunction`
below are the generic two-branch OR building block for it. This is a
stated limitation (sampling integrity is not claimed).
"""
from __future__ import annotations

from dataclasses import dataclass

from .ristretto import Point, Scalar, scalar_mul_base
from .schnorr_nizk import (
    LinearProof, OrProof, linear_prove, linear_verify,
    or_prove_branch0_true, or_prove_branch1_true, or_verify,
)
from .clsag import h_p as ring_h_p


@dataclass
class RConsProof:
    proof: LinearProof    # 4 commitment points + 2 response scalars; nothing else on the wire


def rcons_transcript(commitment_point: Point, masked_vector_hash: bytes) -> bytes:
    """Binds the proof to this submission's update (c_k and the hash of its
    masked vector), so a proof cannot be moved onto another update."""
    return b"janus-fl-r_cons:v2:" + commitment_point.b + masked_vector_hash


def _statement(key_image_round: Point, key_image_epoch: Point, escrow_ct, rho_t: bytes, rho_e: bytes,
               pk_trace: Point):
    G = Point.base()
    SK, E = 0, 1
    return [
        ([(ring_h_p(rho_t), SK)], key_image_round),
        ([(ring_h_p(rho_e), SK)], key_image_epoch),
        ([(G, E)], escrow_ct.c1),
        ([(G, SK), (pk_trace, E)], escrow_ct.c2),
    ]


def prove_consistency(sk: Scalar, escrow_ephemeral: Scalar, key_image_round: Point, key_image_epoch: Point,
                      escrow_ct, rho_t: bytes, rho_e: bytes, pk_trace: Point, transcript: bytes) -> RConsProof:
    st = _statement(key_image_round, key_image_epoch, escrow_ct, rho_t, rho_e, pk_trace)
    return RConsProof(linear_prove([sk, escrow_ephemeral], st, transcript))


def verify_consistency(proof: RConsProof, key_image_round: Point, key_image_epoch: Point, escrow_ct,
                       rho_t: bytes, rho_e: bytes, pk_trace: Point, transcript: bytes) -> bool:
    """V4. Every statement point comes from the caller -- i.e. from the
    submission's own ring signature and escrow -- never from the proof."""
    if not isinstance(proof, RConsProof):
        return False
    st = _statement(key_image_round, key_image_epoch, escrow_ct, rho_t, rho_e, pk_trace)
    return linear_verify(proof.proof, st, 2, transcript)


def opened_identity_ring_index(opened_point: Point, ring: list) -> int | None:
    """Trace-time check: the committee's threshold decryption of an
    accepted submission's escrow must be a ring member's public key.
    Under R_cons soundness it is the signer's own key; returns its ring
    index, or None if the opening points outside the ring (an invalid
    opening)."""
    for i, P in enumerate(ring):
        if P == opened_point:
            return i
    return None


# ---------------------------------------------------------------------------
# Generic two-branch OR statement for the sampling disjunction. See the
# module docstring: the exact (point, base) encoding of "real update"
# vs "noise cover" is supplied by the fl/ layer once it exists.
# ---------------------------------------------------------------------------

def prove_sampling_disjunction(which_branch_true: int, x: Scalar, P0: Point, base0: Point, P1: Point, base1: Point, transcript: bytes) -> OrProof:
    if which_branch_true == 0:
        return or_prove_branch0_true(x, base0, P1, base1, transcript)
    elif which_branch_true == 1:
        return or_prove_branch1_true(x, base1, P0, base0, transcript)
    raise ValueError("which_branch_true must be 0 or 1")


def verify_sampling_disjunction(proof: OrProof, P0: Point, base0: Point, P1: Point, base1: Point, transcript: bytes) -> bool:
    return or_verify(proof, P0, base0, P1, base1, transcript)
