"""A5: identity-laundering / transcript splicing (ARCHITECTURE.md §10,
marked the paper's "money figure"). An attacker submits its OWN poisoned
update, signed with its OWN key, but escrows a VICTIM's public key, so
that if the committee ever opens the accusation the victim is named.
Every other piece verifies: the ring signature, the norm proof, the
escrow is a well-formed ciphertext.

Defense under test: V4, R_cons (crypto/r_cons.py, rewritten 2026-12-05).
R_cons proves that the escrow encrypts sk*G for the SAME sk that produced
the ring signature's key images. The attacker knows its own sk and the
escrow randomness, but the escrow holds the victim's key, so no witness
exists and the proof fails. Ablation ("R_cons off"): the same submission
is accepted and the opening names the victim -- run_attack reports both.
EC-DEPENDENT.
"""
from __future__ import annotations

from . import AttackResult
from crypto import clsag
from crypto.elgamal_threshold import encrypt
from crypto.r_cons import prove_consistency, rcons_transcript, verify_consistency
from crypto.ristretto import Point, Scalar


def run_attack(sks, ring, attacker: int, victim: int, pk_trace, rho_t: bytes, rho_e: bytes, open_fn=None):
    """sks/ring: the clients' keys. open_fn(ciphertext) -> Point is the
    committee's threshold opening, used only to show what an opening WOULD
    name in the "R_cons off" ablation; None skips that part."""
    e = Scalar.random()
    laundered = encrypt(ring[victim], pk_trace, ephemeral=e)
    message = b"attacker-update" + laundered.c1.b + laundered.c2.b
    sig = clsag.sign(sks[attacker], attacker, ring, message, rho_t, rho_e)
    signature_valid = clsag.verify_with_scopes(sig, message, rho_t, rho_e)
    tx = rcons_transcript(Point.hash_to_point(b"attacker-commitment"), b"\x00" * 32, b"\x00" * 64)
    proof = prove_consistency(sks[attacker], e, sig.key_image_round, sig.key_image_epoch, laundered,
                              rho_t, rho_e, pk_trace, tx)
    v4_accepts = verify_consistency(proof, sig.key_image_round, sig.key_image_epoch, laundered,
                                    rho_t, rho_e, pk_trace, tx)
    ablation_frames_victim = (signature_valid and open_fn(laundered) == ring[victim]) if open_fn else None
    defense_triggered = signature_valid and not v4_accepts
    return AttackResult(
        "A5_splice", defense_triggered=defense_triggered, defense_name="V4_r_cons_escrow_binding",
        detail=f"signature_valid={signature_valid}, V4_accepts={v4_accepts} (must be False), "
               f"without_R_cons_opening_names_victim={ablation_frames_victim}",
    )


def run_attack_key_image_splice(sk_attacker, pk_index_attacker: int, ring: list, rho_t: bytes, rho_e: bytes, victim_commitment_bytes: bytes):
    """A second splice variant: attacker signs its OWN message with
    its OWN key, then tries to claim the resulting signature
    authenticates the VICTIM's commitment (swap the message after
    signing). CLSAG's Fiat-Shamir transcript binds the message into
    every challenge in the ring equation (crypto/clsag.py's `sign`:
    `transcript = ring digest + message + I_t.b + I_e.b`), so changing the message
    post-hoc breaks the closing equation at verification.
    """
    from crypto.clsag import sign as clsag_sign, verify_with_scopes

    attacker_message = b"attacker-genuine-commitment"
    sig = clsag_sign(sk_attacker, pk_index_attacker, ring, attacker_message, rho_t, rho_e)

    valid_on_own_message = verify_with_scopes(sig, attacker_message, rho_t, rho_e)
    valid_on_victim_message = verify_with_scopes(sig, victim_commitment_bytes, rho_t, rho_e)

    defense_triggered = valid_on_own_message and (not valid_on_victim_message)
    return AttackResult(
        "A5_splice_key_image", defense_triggered=defense_triggered, defense_name="V1_message_binding",
        detail=f"valid_on_own_message={valid_on_own_message}, valid_on_victim_message={valid_on_victim_message} (must be False)",
    )
