"""§6.2 opening protocol (ARCHITECTURE.md): committee-side orchestration
that maps an accused epoch pseudonym back to a real public key, only
once evidence (fl/evidence.py) crosses the calibrated theta. EC-
DEPENDENT -- not run in this sandbox. Pure orchestration over already-
tested primitives (crypto/committee.py's consent gate, crypto/dkg.py's
Feldman-verified shares, crypto/elgamal_threshold.py's threshold
decryption, crypto/r_cons.py's escrow-to-identity binding check) -- no
new cryptography is introduced here, only the control flow
ARCHITECTURE.md §6.2 specifies, in the same six numbered steps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from crypto.elgamal_threshold import compute_partial, verify_partial, combine_partials
from crypto.r_cons import opened_identity_ring_index


@dataclass
class OpeningRequest:
    epoch: int
    accused_pseudonym: bytes      # P_k^e.b, the epoch pseudonym under evidence
    evidence_total: float
    calibration_certificate: object  # fl.evidence.CalibrationCertificate
    escrow_ciphertext: object        # the accused round's tau_k (ElGamalCiphertext)


@dataclass
class OpeningVerdict:
    opened: bool
    opened_pk: object = None          # Point, if opened
    partials: list = field(default_factory=list)
    reason: str = ""


@dataclass
class HolderCheck:
    """A key holder's own check of an opening request against BB
    (FIX.md 2026-12-14c). `ok` is True only if all three hold."""
    ok: bool
    theta: float                  # theta the holder derives from the public (R, p, alpha)
    recomputed_total: float       # the accused pseudonym's total, from the board alone
    reasons: list = field(default_factory=list)


def holder_check_request(request: OpeningRequest, board, rounds_per_epoch: int, sampling_rate: float,
                         alpha: float) -> HolderCheck:
    """What every key holder checks before it computes a partial decryption.

    1. Threshold: theta follows from the public (R, p, alpha) by the
       worst-case binomial rule (fl/evidence.py::calibrate_theta_worst_case);
       the certificate in the request must carry exactly that theta.
    2. Evidence: the accused pseudonym's total, recomputed from the public
       board (fl/bulletin.py), must exceed theta. The server's claimed
       total is not used.
    3. Escrow: the escrow in the request must belong to a submission of
       the accused pseudonym in this epoch whose escrow is bound to it
       (V1 and V4 passed).

    Without 1 and 2 a malicious server could ask the committee to open
    any honest client; without 3 it could pair a guilty pseudonym with an
    honest client's escrow. Theorem falseacc needs all three.
    """
    from .evidence import calibrate_theta_worst_case
    theta = calibrate_theta_worst_case(1.0, rounds_per_epoch, sampling_rate, alpha=alpha).theta
    total = board.recompute_total(request.accused_pseudonym, request.epoch)
    reasons = []
    if getattr(request.calibration_certificate, "theta", None) != theta:
        reasons.append(f"certificate theta {getattr(request.calibration_certificate, 'theta', None)} "
                       f"!= theta {theta} from (R={rounds_per_epoch}, p={sampling_rate}, alpha={alpha})")
    if not total > theta:
        reasons.append(f"recomputed total {total:.4f} does not exceed theta {theta}")
    if not board.escrow_belongs_to(request.accused_pseudonym, request.epoch, request.escrow_ciphertext):
        reasons.append("escrow is not that of a V1/V4-verified submission by the accused pseudonym")
    return HolderCheck(ok=not reasons, theta=theta, recomputed_total=total, reasons=reasons)


def collect_partial_from_holder(holder_id: int, share, pk_share_i, request: OpeningRequest, is_accused: bool,
                                board=None, rounds_per_epoch: int = None, sampling_rate: float = None,
                                alpha: float = None):
    """§6.2 step 2's recusal rule: 'A key holder recuses itself if it
    is the accused' -- a holder cannot both be a suspect and sit on
    the committee deciding whether to open its own identity, which
    would be an obvious conflict of interest undermining the "any
    third party can re-verify" property step 5 requires.

    With `board` (fl/bulletin.py::EvidenceBoard) the holder first runs
    holder_check_request and returns None -- no partial -- unless the
    request passes. Callers that do not pass a board get the earlier
    behaviour (no check), which the protocol tests use as the
    counterfactual for the framing attack.
    """
    if is_accused:
        return None
    if board is not None:
        if not holder_check_request(request, board, rounds_per_epoch, sampling_rate, alpha).ok:
            return None
    transcript = f"opening:{request.epoch}:{request.accused_pseudonym.hex()}".encode()
    return compute_partial(request.escrow_ciphertext, share, pk_share_i, transcript)


def run_opening_protocol(
    request: OpeningRequest,
    roster_partials: dict,       # holder_id -> PartialDecryption, already collected
    roster_pk_shares: dict,      # holder_id -> Point (published Feldman commitments' pk_share_i)
    t: int,
    admin_authorized: bool,
) -> OpeningVerdict:
    """§6.2 steps 2-5. Step 1 (posting evidence+certificate to BB) is
    fl/evidence.py's job and is assumed already done by the time this
    is called; this function is the committee's half of the protocol.
    """
    if request.evidence_total <= request.calibration_certificate.theta:
        return OpeningVerdict(opened=False, reason="evidence below calibrated theta -- opening not authorized")

    if not admin_authorized:
        return OpeningVerdict(opened=False, reason="missing server/admin co-signature (step 2 authorization gate)")

    transcript = f"opening:{request.epoch}:{request.accused_pseudonym.hex()}".encode()
    verified_partials = []
    for holder_id, partial in roster_partials.items():
        pk_share_i = roster_pk_shares[holder_id]
        if verify_partial(partial, request.escrow_ciphertext, pk_share_i, transcript):
            verified_partials.append(partial)

    if len(verified_partials) < t:
        return OpeningVerdict(
            opened=False,
            partials=verified_partials,
            reason=f"only {len(verified_partials)} valid partials, need t={t}",
        )

    opened_pk = combine_partials(request.escrow_ciphertext, verified_partials[:t])

    return OpeningVerdict(opened=True, opened_pk=opened_pk, partials=verified_partials[:t])


def opened_identity_in_ring(verdict: OpeningVerdict, ring: list) -> int | None:
    """§6.2 step 5 (2026-12-05 rewrite). R_cons proves, at submission time,
    that the escrow encrypts the signer's own key, so a valid opening of an
    accepted submission must land on a ring member. Returns that member's
    index, or None (the opening is invalid evidence)."""
    if not verdict.opened or verdict.opened_pk is None:
        return None
    return opened_identity_ring_index(verdict.opened_pk, ring)


@dataclass
class RevocationRecord:
    epoch: int
    revoked_pk: object
    new_ring_size: int


def revoke(verdict: OpeningVerdict, current_ring: list, epoch: int) -> tuple[list, RevocationRecord]:
    """§6.2 step 6: 'the named client's pk is revoked and the ring
    shrinks'. Returns the new ring and a record for §6.3's residual-
    anonymity accounting (`residual_anonymity_bits`, below) -- this
    function only performs the mechanical removal and reports what
    changed.
    """
    if not verdict.opened:
        raise ValueError("cannot revoke: opening did not succeed")
    new_ring = [pk for pk in current_ring if pk != verdict.opened_pk]
    if len(new_ring) != len(current_ring) - 1:
        raise AssertionError("revoked pk was not found exactly once in the current ring")
    return new_ring, RevocationRecord(epoch=epoch, revoked_pk=verdict.opened_pk, new_ring_size=len(new_ring))


def residual_anonymity_bits(ring_size_before: int, n_opened_so_far: int) -> float:
    """§6.3's accountability-anonymity budget: H(T) = log2(n - o(T)).

    `ring_size_before` is the ring's ORIGINAL size (n, before any
    openings this epoch/run), not its current size after some have
    already been revoked -- `n_opened_so_far` (o(T)) is what tracks
    how many have been removed so far, so callers accumulate
    `n_opened_so_far` across repeated `revoke()` calls rather than
    re-deriving it from `len(current_ring)` (which this function
    never sees, deliberately: it only needs the two counts the
    formula names, not the ring's actual contents).

    Returns -inf once every member has been opened (n - o <= 0) --
    there's no ring left to hide in, which IS the right value for a
    monotonically-decreasing residual-anonymity curve to bottom out
    at, not an error: a committee that has opened every client has
    produced a well-defined (if degenerate) answer, not an
    exceptional one.
    """
    if ring_size_before <= 0:
        raise ValueError("ring_size_before must be positive")
    if n_opened_so_far < 0:
        raise ValueError("n_opened_so_far cannot be negative")
    remaining = ring_size_before - n_opened_so_far
    if remaining <= 0:
        return float("-inf")
    return math.log2(remaining)
