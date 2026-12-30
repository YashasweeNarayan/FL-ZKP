"""A4: Free-riding (ARCHITECTURE.md §10) -- submit zero, replay round
t-1's update, or falsely claim "not sampled" to skip real training
while still collecting the benefits of participation. Defense under
test: the lower norm bound (near-zero updates look suspicious against
the same B_t that catches A1, just from the other direction) plus
rho_t binding (a replayed round-(t-1) update carries round-(t-1)'s
nonce baked into its signature/tags, so replaying it verbatim against
round t's rho_t fails V1) plus the VRF disjunction in R_cons (a client
claiming "not sampled" must prove it via the VRF output tied to the
SAME secret key as everything else -- it cannot just assert it).
EC-DEPENDENT.
"""
from __future__ import annotations

from . import AttackResult
from crypto.vrf import evaluate as vrf_evaluate, is_sampled, verify as vrf_verify
from crypto.clsag import sign as clsag_sign, verify_with_scopes


def run_attack_replay(sk, pk_index: int, ring: list, rho_t_old: bytes, rho_e: bytes, rho_t_new: bytes, old_message: bytes):
    """Client signed a real update at round t-1 (rho_t_old), then tries
    to resubmit the SAME signature/message at round t without
    retraining. The signature was computed binding rho_t_old into its
    key image; re-verifying it against rho_t_new's tags fails because
    verify_with_scopes recomputes H_p(rho_t_new) and the key image
    I_t = sk*H_p(rho_t_old) does not satisfy the round-t closing
    equation under a different base point.
    """
    old_sig = clsag_sign(sk, pk_index, ring, old_message, rho_t_old, rho_e)
    replayed_valid_under_new_round = verify_with_scopes(old_sig, old_message, rho_t_new, rho_e)
    defense_triggered = not replayed_valid_under_new_round
    return AttackResult(
        "A4_freeride_replay", defense_triggered=defense_triggered, defense_name="rho_t_binding_V1",
        detail=f"replayed round-(t-1) signature verified against round t's rho_t: {replayed_valid_under_new_round} (should be False)",
    )


def run_attack_false_not_sampled_claim(sk, pk, vrf_alpha: bytes, sampling_rate: float, ring=None, pk_trace=None):
    """Client is sampled (its VRF says b_k = 1) but claims it was not and
    sends the empty update, taking the model without contributing.

    History: until 2026-12-05 this looked defended only because R_cons
    leaked pk; from 2026-12-05 to 2026-12-06 it was undefended (pk off the
    wire, sampling unchecked). Since 2026-12-06 R_cons publishes and proves
    the round's VRF point Gamma = sk*H_vrf(alpha) from the same sk as the
    ring signature, so the server recomputes b_k without learning who the
    client is, and V6 (fl/server.py::check_V6_sampling) rejects a sampled
    client's empty update. The same check rejects the mirror cheat (an
    unsampled client sending a real update to gain extra influence).
    """
    from types import SimpleNamespace
    from crypto import clsag
    from crypto.elgamal_threshold import encrypt
    from crypto.r_cons import prove_consistency, rcons_transcript, verify_consistency
    from crypto.ristretto import Point, Scalar, scalar_mul_base
    from fl.server import check_V6_sampling
    ring = ring or [pk]
    idx = next(i for i, P in enumerate(ring) if P == pk)
    pk_trace = pk_trace or scalar_mul_base(Scalar.random())
    vrf_out = vrf_evaluate(sk, pk, vrf_alpha)
    truly_sampled = is_sampled(vrf_out.beta, sampling_rate)
    e = Scalar.random()
    ct = encrypt(pk, pk_trace, ephemeral=e)
    sig = clsag.sign(sk, idx, ring, b"freeride" + ct.c1.b + ct.c2.b, b"rho_t", b"rho_e")
    tx = rcons_transcript(Point.hash_to_point(b"freeride-c"), b"\x00" * 32, b"\x00" * 64)
    proof = prove_consistency(sk, e, sig.key_image_round, sig.key_image_epoch, ct, b"rho_t", b"rho_e",
                              pk_trace, tx, vrf_alpha=vrf_alpha)
    v4_ok = verify_consistency(proof, sig.key_image_round, sig.key_image_epoch, ct, b"rho_t", b"rho_e",
                               pk_trace, tx, vrf_alpha=vrf_alpha)
    # the cheat: the update contradicts the bit (empty if sampled, non-empty if not)
    cheat_v = 0 if truly_sampled else 12345
    reason = check_V6_sampling(SimpleNamespace(identity_binding_proof=proof,
                                               sketch_commitment=SimpleNamespace(v=cheat_v)), sampling_rate)
    honest_v = 12345 if truly_sampled else 0
    honest_reason = check_V6_sampling(SimpleNamespace(identity_binding_proof=proof,
                                                      sketch_commitment=SimpleNamespace(v=honest_v)), sampling_rate)
    return AttackResult(
        "A4_freeride_false_claim", defense_triggered=(v4_ok and reason is not None and honest_reason is None),
        defense_name="V6_vrf_sampling_check",
        detail=f"truly_sampled={truly_sampled}, V4={v4_ok}, cheat rejected as: {reason}, "
               f"honest submission accepted by V6: {honest_reason is None}",
    )
