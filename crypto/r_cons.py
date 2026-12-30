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

Sampling (2026-12-06). With `vrf_alpha` the statement gains a fifth
equation, Gamma = sk * H_vrf(alpha_t), and Gamma is published. Anyone can
then recompute the client's sampling bit b = is_sampled(SHA-256(Gamma), p)
(`sampling_decision`) -- the same bit the client's own VRF gave it -- and
V6 (fl/server.py) checks the update against it: an unsampled client must
send the empty update (v = 0), a sampled one must not. Gamma is a
deterministic function of sk and the round, so a client cannot grind it;
it is pseudorandom under DDH like the key images, so it does not reveal
who the client is. What the server learns is which ANONYMOUS submissions
are real (and so the round's cohort size), never whose they are.
"""
from __future__ import annotations

import hashlib

from dataclasses import dataclass

from .ristretto import Point, Scalar, scalar_mul_base
from .schnorr_nizk import (
    LinearProof, OrProof, linear_prove, linear_verify,
    or_prove_branch0_true, or_prove_branch1_true, or_verify,
)
from .clsag import h_p as ring_h_p
from .vrf import h_p as vrf_h_p


@dataclass
class RConsProof:
    proof: LinearProof    # 5 commitment points + 2 response scalars
    vrf_tag: Point | None = None   # Gamma = sk * H_vrf(alpha_t): the round's VRF point, public (2026-12-06)


def sampling_decision(proof: "RConsProof", sampling_rate: float) -> bool | None:
    """The VRF sampling bit b_k, recomputed by anyone from the public,
    R_cons-proven VRF tag: beta = SHA-256(Gamma), b = is_sampled(beta, p)
    -- exactly what the client computes in crypto/vrf.py::evaluate. None
    if the proof carries no tag."""
    import hashlib
    from .vrf import is_sampled
    if proof.vrf_tag is None:
        return None
    return is_sampled(hashlib.sha256(proof.vrf_tag.b).digest(), sampling_rate)


def sketch_digest(sketch_commitment, masked_y_blindings=None) -> bytes:
    """Hash of everything phase 2 says about the hidden sketch: the
    coordinate commitments, the squares' commitments, the public v, the
    opening scalar, and the masked blinding vector F7e consumes."""
    h = hashlib.sha512(b"janus-fl-sketch-digest:v1:")
    h.update(len(sketch_commitment.y_commitments).to_bytes(4, "little"))
    for c in sketch_commitment.y_commitments:
        h.update(c.point.b)
    h.update(len(sketch_commitment.sq_commitments).to_bytes(4, "little"))
    for c in sketch_commitment.sq_commitments:
        h.update(c.point.b)
    v = str(int(sketch_commitment.v)).encode()
    h.update(len(v).to_bytes(4, "little") + v + sketch_commitment.aggregate_blinding.b)
    if masked_y_blindings is None:
        h.update(b"no-blindings")
    else:
        h.update(b"blindings" + len(masked_y_blindings).to_bytes(4, "little"))
        for r in masked_y_blindings:
            h.update(r.b if isinstance(r, Scalar) else int(r).to_bytes(32, "little"))
    return h.digest()


def rcons_transcript(commitment_point: Point, masked_vector_hash: bytes, sketch_hash: bytes) -> bytes:
    """Binds the proof to this submission's update (c_k and the hash of its
    masked vector) and to its sketch (`sketch_digest`), so a proof cannot be
    moved onto another update and nobody but the signer can attach a sketch,
    and hence a public norm v, to a submission (FIX.md 2026-12-30)."""
    return b"janus-fl-r_cons:v3:" + commitment_point.b + masked_vector_hash + sketch_hash


def _statement(key_image_round: Point, key_image_epoch: Point, escrow_ct, rho_t: bytes, rho_e: bytes,
               pk_trace: Point, vrf_alpha: bytes | None = None, vrf_tag: Point | None = None):
    G = Point.base()
    SK, E = 0, 1
    st = [
        ([(ring_h_p(rho_t), SK)], key_image_round),
        ([(ring_h_p(rho_e), SK)], key_image_epoch),
        ([(G, E)], escrow_ct.c1),
        ([(G, SK), (pk_trace, E)], escrow_ct.c2),
    ]
    if vrf_alpha is not None:
        st.append(([(vrf_h_p(vrf_alpha), SK)], vrf_tag))   # Gamma = sk * H_vrf(alpha_t), same sk
    return st


def prove_consistency(sk: Scalar, escrow_ephemeral: Scalar, key_image_round: Point, key_image_epoch: Point,
                      escrow_ct, rho_t: bytes, rho_e: bytes, pk_trace: Point, transcript: bytes,
                      vrf_alpha: bytes | None = None) -> RConsProof:
    """With `vrf_alpha` (the protocol path since 2026-12-06) the proof also
    publishes the round's VRF point Gamma and proves it comes from the same
    sk as the key images and the escrow, so the sampling decision becomes
    publicly checkable without revealing who the client is."""
    tag = vrf_h_p(vrf_alpha).scalar_mul(sk) if vrf_alpha is not None else None
    st = _statement(key_image_round, key_image_epoch, escrow_ct, rho_t, rho_e, pk_trace, vrf_alpha, tag)
    return RConsProof(linear_prove([sk, escrow_ephemeral], st, transcript), tag)


def verify_consistency(proof: RConsProof, key_image_round: Point, key_image_epoch: Point, escrow_ct,
                       rho_t: bytes, rho_e: bytes, pk_trace: Point, transcript: bytes,
                       vrf_alpha: bytes | None = None) -> bool:
    """V4. Every statement point comes from the caller -- i.e. from the
    submission's own ring signature and escrow -- never from the proof."""
    if not isinstance(proof, RConsProof):
        return False
    if (vrf_alpha is None) != (proof.vrf_tag is None):
        return False
    st = _statement(key_image_round, key_image_epoch, escrow_ct, rho_t, rho_e, pk_trace, vrf_alpha, proof.vrf_tag)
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
