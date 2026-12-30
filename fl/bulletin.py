"""Public evidence board: what every key holder can read from BB about a
round's submissions, and nothing else (FIX.md 2026-12-14c).

The server posts, for every submission it verified in a round: the epoch
pseudonym P_e, the public integer v = ||y||^2 of the committed sketch, the
escrow tau, and whether the escrow is bound to P_e by the checks that
ran (V1: P_e is the key image of an authentic ring signature; V4:
R_cons ties the escrow to the same secret as P_e). With the round's
bound B_t, these are all public in the protocol (Section 4); no client
index is posted.

A key holder uses the board to check an opening request before it
decrypts anything (fl/trace.py::holder_check_request): it recomputes the
accused pseudonym's evidence total itself, so a malicious server cannot
inflate it, and it checks that the escrow in the request belongs to that
pseudonym, so the server cannot pair a guilty pseudonym with an honest
client's escrow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from crypto.sketch import int_sketch_norm

from .evidence import norm_only_evidence


@dataclass(frozen=True)
class BoardEntry:
    pseudonym: bytes          # P_e, the epoch key image (clsag key_image_epoch.b)
    v: int                    # public squared norm of the committed sketch
    escrow: object            # tau = ElGamal ciphertext of the signer's public key
    escrow_bound: bool        # V1 and V4 both passed for this submission


@dataclass
class BoardRound:
    t: int
    epoch: int
    B_t: float
    entries: list = field(default_factory=list)


def escrow_bound_from_reasons(reasons) -> bool:
    """True iff neither V1 (ring signature) nor V4 (R_cons) failed. Every
    check runs on every submission (fl/server.py::verify_submission), so
    the absence of a V1/V4 reason means both passed."""
    for r in reasons or ():
        if str(r).startswith(("V1", "V4")):
            return False
    return True


@dataclass
class EvidenceBoard:
    m: int
    density: float = 1.0 / 3.0
    rounds: list = field(default_factory=list)

    def post_round(self, t: int, epoch: int, B_t: float, entries) -> None:
        self.rounds.append(BoardRound(t=int(t), epoch=int(epoch), B_t=float(B_t), entries=list(entries)))

    def entries_in_epoch(self, epoch: int):
        for r in self.rounds:
            if r.epoch == epoch:
                for e in r.entries:
                    yield r, e

    def recompute_total(self, pseudonym: bytes, epoch: int) -> float:
        """The accused pseudonym's evidence total, computed from the board
        alone with the protocol's own formula (fl/evidence.py), in round
        order -- the same sum the server's accumulator forms.

        Only entries that passed V1 and V4 count: otherwise anyone could post
        a large v under somebody else's pseudonym. And each round counts once
        (its largest such entry), so replaying a client's own submission
        within the round adds nothing (FIX.md 2026-12-30)."""
        total = 0.0
        for r in self.rounds:
            if r.epoch != epoch:
                continue
            evs = [norm_only_evidence(int_sketch_norm(e.v, self.m, self.density), r.B_t)
                   for e in r.entries if e.pseudonym == pseudonym and e.escrow_bound]
            if evs:
                total += max(evs)
        return total

    def escrow_belongs_to(self, pseudonym: bytes, epoch: int, escrow) -> bool:
        """Whether `escrow` is the escrow of a submission by `pseudonym` in
        this epoch whose escrow is bound to it (V1 and V4 passed)."""
        return any(e.pseudonym == pseudonym and e.escrow_bound and e.escrow == escrow
                   for _, e in self.entries_in_epoch(epoch))

    def pseudonyms_in_epoch(self, epoch: int) -> list:
        seen, out = set(), []
        for _, e in self.entries_in_epoch(epoch):
            if e.pseudonym not in seen:
                seen.add(e.pseudonym)
                out.append(e.pseudonym)
        return out
