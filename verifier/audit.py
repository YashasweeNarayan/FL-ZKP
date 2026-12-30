"""Independent V5 + opening re-verification (ARCHITECTURE.md's repo
layout: "verifier/audit.py -- independent V5 + opening re-verification",
marked with a star as a key novelty point: "Any third party can
re-verify the entire accusation"). EC-DEPENDENT -- not run in this
sandbox.

Deliberately a SEPARATE module from fl/server.py, even though V5's
math is identical to what the server itself could compute: the whole
point of V5 (ARCHITECTURE.md §4, "On V5") is that it does NOT require
trusting the server -- any party with only the public bulletin-board
contents (committed values c_k, the published sum, the published
sum-of-blindings) can run this file's checks completely independently
of whatever fl/server.py computed internally. If this module imported
and reused fl/server.py's own aggregation code path, a bug or
dishonesty in that path could silently escape detection; keeping the
two implementations independent (even though the underlying Pedersen-
homomorphism math is the same formula) is the actual security property
being tested, not just code hygiene.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from crypto.pedersen import Commitment, commit_sum, verify_opening
from crypto.ristretto import Scalar
from crypto.clsag import verify_with_scopes
from crypto.r_cons import verify_consistency, rcons_transcript, opened_identity_ring_index, sketch_digest
from crypto.elgamal_threshold import verify_partial, combine_partials


@dataclass
class AuditReport:
    v5_passed: bool
    detail: str
    discrepancy: "object" = None


def independent_v5_check(
    published_commitments: list,       # list[Point] -- c_k for k in accepted set A, read from BB
    published_sum_value: int,          # Sigma(q_k + m_k), read from BB
    published_sum_blinding: Scalar,    # Sigma r_k, read from BB
) -> AuditReport:
    """ARCHITECTURE.md §4's V5, run by a THIRD PARTY (this module),
    not the server: recompute Pi c_k from the public commitments, and
    independently check it equals Com(published_sum_value;
    published_sum_blinding) -- the server's claimed opening of that
    same product. Any mismatch is direct, reproducible evidence the
    server lied about the aggregate, without needing to trust
    anything the server computed internally.
    """
    commitments = [Commitment(p) for p in published_commitments]
    product = commit_sum(commitments)

    # published_sum_value is the EXACT sum of each accepted client's own
    # weighted_digest(masked_k, rho_t) (fl/server.py's run_round) -- it
    # can exceed P_MASK (~2^61) once more than one client's digest is
    # summed, and must NOT be reduced mod P_MASK here: Pi(c_k) commits
    # to that same unreduced sum (EC/Pedersen addition only reduces mod
    # the much larger group order L), so re-reducing mod P_MASK before
    # this comparison would reintroduce the exact mismatch this
    # function exists to catch. Scalar.from_int reduces mod L
    # correctly for any non-negative int regardless of size, and
    # N*P_MASK << L for any realistic client count, so no wraparound
    # happens there.
    claimed_value_scalar = Scalar.from_int(published_sum_value)
    matches = verify_opening(product, claimed_value_scalar, published_sum_blinding)

    return AuditReport(
        v5_passed=matches,
        detail="published aggregate opening matches the product of public commitments" if matches
               else "MISMATCH: server's published (sum_value, sum_blinding) does not open to Pi(c_k) -- server dishonesty or an aggregation bug",
        discrepancy=None if matches else {"expected_commitment": product.point.b, "claimed_commitment": commit_sum([Commitment(p) for p in published_commitments]).point.b},
    )


@dataclass
class OpeningAuditReport:
    opening_valid: bool
    detail: str


def independent_opening_reverification(
    accused_submission,
    accused_phase2,
    partials: list,
    pk_shares: dict,
    t: int,
    transcript: bytes,
    rho_t: bytes,
    rho_e: bytes,
    pk_trace,
    ring: list,
    vrf_alpha: bytes = None,
) -> OpeningAuditReport:
    """§6.2 step 5: 'Any third party can re-verify the entire accusation'
    -- from public data only: the accused round's phase-1 submission (its
    escrow, key images, commitment), its R_cons proof, the committee's
    partial decryptions with their Chaum-Pedersen proofs, the roster's
    published pk_shares, PK_trace and the ring. (2026-12-05: rewritten for
    the new R_cons, which proves the escrow encrypts the signer's key, so
    the check is that the opened key is a ring member.)"""
    ct = accused_submission.escrow_ciphertext
    r_cons_valid = verify_consistency(
        accused_phase2.identity_binding_proof, accused_submission.key_image_round,
        accused_submission.key_image_epoch, ct, rho_t, rho_e, pk_trace,
        rcons_transcript(accused_submission.commitment_point, accused_submission.masked_vector_hash,
                         sketch_digest(accused_phase2.sketch_commitment, accused_phase2.masked_y_blindings)),
        vrf_alpha=vrf_alpha)
    if not r_cons_valid:
        return OpeningAuditReport(opening_valid=False, detail="the accused round's R_cons proof does not verify -- the escrow is not proven to encrypt the signer's key")
    valid_partials = [p for p in partials if verify_partial(p, ct, pk_shares[p.holder_id], transcript)]
    if len(valid_partials) < t:
        return OpeningAuditReport(opening_valid=False, detail=f"only {len(valid_partials)} of {len(partials)} partials verify; need t={t}")
    opened_pk = combine_partials(ct, valid_partials[:t])
    idx = opened_identity_ring_index(opened_pk, ring)
    if idx is None:
        return OpeningAuditReport(opening_valid=False, detail="opened key is not a ring member -- invalid opening")
    return OpeningAuditReport(opening_valid=True, detail=f"re-verified R_cons, {t} partials and ring membership (index {idx}) -- opening stands")
