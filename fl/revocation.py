"""Revocation that takes effect in training (FIX.md 2026-12-30).

An opening names a public key; revocation removes that key from the ring
every client signs with, from the next round on. The ring of a round is
not something the server announces: it is the initial ring minus the keys
of the openings posted on BB, and anyone recomputes it from the openings
themselves. So the server can neither keep a revoked client in nor shrink
an honest client's anonymity set by dropping keys without an opening.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from crypto.elgamal_threshold import combine_partials, verify_partial


@dataclass
class PostedOpening:
    """One opening as posted on BB (public data only)."""
    round_opened: int
    request: object          # fl.trace.OpeningRequest
    partials: list           # the t_c PartialDecryption objects with their Chaum-Pedersen proofs
    revoked_pk: object       # Point


def verify_posted_key(request, partials: list, pk_shares: dict, t: int):
    """The key a posted opening names, or None if fewer than t distinct
    holders' partials verify."""
    transcript = f"opening:{request.epoch}:{request.accused_pseudonym.hex()}".encode()
    good = {}
    for p in partials:
        share = pk_shares.get(p.holder_id)
        if share is not None and p.holder_id not in good and verify_partial(p, request.escrow_ciphertext, share, transcript):
            good[p.holder_id] = p
    if len(good) < t:
        return None
    return combine_partials(request.escrow_ciphertext, list(good.values())[:t])


@dataclass
class RevocationRegister:
    """The initial ring, the committee's public shares and the posted openings."""
    base_ring: list                  # list[Point]
    pk_shares: dict                  # holder id -> Point
    t: int
    openings: list = field(default_factory=list)

    def _revoked_bytes(self, before_round=None) -> set:
        return {o.revoked_pk.b for o in self.openings if before_round is None or o.round_opened < before_round}

    def post(self, request, verdict, round_opened: int) -> int:
        """Post a completed opening. Returns the ring position (in the
        initial ring) of the revoked key. Raises ValueError, and revokes
        nobody, unless the partials verify and name a key still in the ring."""
        if not verdict.opened:
            raise ValueError("revocation needs a completed opening")
        pk = verify_posted_key(request, verdict.partials, self.pk_shares, self.t)
        if pk is None:
            raise ValueError(f"revocation refused: fewer than t={self.t} valid partial decryptions")
        pos = next((i for i, q in enumerate(self.base_ring) if q.b == pk.b), None)
        if pos is None:
            raise ValueError("revocation refused: the opened key is not a ring member")
        if pk.b in self._revoked_bytes():
            raise ValueError("revocation refused: this key is already revoked")
        self.openings.append(PostedOpening(int(round_opened), request, list(verdict.partials), pk))
        return pos

    def ring_for_round(self, t_round: int) -> list:
        """The ring of round t_round: a key opened in round r is out from r + 1 on."""
        gone = self._revoked_bytes(before_round=t_round)
        return [pk for pk in self.base_ring if pk.b not in gone]

    def revoked_positions(self, t_round: int) -> list:
        gone = self._revoked_bytes(before_round=t_round)
        return [i for i, pk in enumerate(self.base_ring) if pk.b in gone]

    def verify_all(self) -> bool:
        """What a client runs before it signs over a shortened ring: every
        removed key is backed by a valid opening of a ring member."""
        base = {pk.b for pk in self.base_ring}
        seen = set()
        for o in self.openings:
            pk = verify_posted_key(o.request, o.partials, self.pk_shares, self.t)
            if pk is None or pk.b != o.revoked_pk.b or pk.b not in base or pk.b in seen:
                return False
            seen.add(pk.b)
        return True

    def restore(self, saved: "RevocationRegister") -> None:
        """Take over a checkpointed register. The keys must be the same ones:
        a session that generated fresh keys would let every revoked client
        back in under a new identity."""
        if [p.b for p in saved.base_ring] != [p.b for p in self.base_ring]:
            raise ValueError("checkpoint was made with different client keys: resuming would readmit revoked clients")
        self.openings = list(saved.openings)
