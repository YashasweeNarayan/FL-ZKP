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


def run_attack_false_not_sampled_claim(sk, pk, vrf_alpha: bytes, sampling_rate: float):
    """Client was actually sampled (VRF says b_k=True) but claims it was
    not, and submits a free zero/noise update instead.

    2026-12-05: NOT DEFENDED. The previous docstring said the server
    could recompute the VRF from the public pk; that was only possible
    because R_cons used to publish pk, which broke anonymity and has been
    removed (FIX.md "R_cons anonymity and soundness fix"). With pk off the
    wire the server cannot check the sampling decision, and the sampling
    disjunction (b = 0 => q = nu) is not enforced in zero knowledge.
    This function now reports that honestly: the lie is only detectable
    by a party that knows pk, which in JANUS-FL is nobody but the client
    and, after an opening, the committee. Sampling integrity is listed as
    a limitation, not a guarantee.
    """
    vrf_out = vrf_evaluate(sk, pk, vrf_alpha)
    true_sampling_decision = is_sampled(vrf_out.beta, sampling_rate)
    claimed_decision = False
    server_can_check = False   # pk is not public
    lie_detected = server_can_check and (true_sampling_decision != claimed_decision)
    return AttackResult(
        "A4_freeride_false_claim", defense_triggered=lie_detected, defense_name="none (sampling not enforced)",
        detail=f"true_sampling_decision={true_sampling_decision}, claimed={claimed_decision}; the server "
               f"cannot verify the VRF without pk, which is not public -- limitation, not a defense",
    )
