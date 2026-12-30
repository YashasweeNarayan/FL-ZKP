"""Revocation that takes effect in training, and the checks it rests on
(FIX.md 2026-12-30). First the attacks that passed before that entry, each
on real cryptography; then a full federated training run in which attackers
are opened, lose their keys, and keep trying."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip("no ristretto255 backend available", allow_module_level=True)

import test_round_end_to_end as base
from crypto import norm_proof as NP
from crypto.clsag import h_p, sign
from crypto.dkg import finalize, generate_contribution, pk_share_for
from crypto.elgamal_threshold import encrypt
from crypto.r_cons import prove_consistency, rcons_transcript, sketch_digest
from crypto.ristretto import Point, Scalar, scalar_mul_base
from fl.bulletin import BoardEntry, EvidenceBoard
from fl.evidence import calibrate_theta_worst_case
from fl.revocation import RevocationRegister
from fl.server import check_V1_ring_signature, check_V4_consistency
from fl.trace import OpeningRequest, collect_partial_from_holder, holder_check_request, run_opening_protocol

PK_TRACE_E2E = Point.hash_to_point(b"e2e-pk-trace")


@pytest.fixture(scope="module")
def env():
    return base._build_env()


def _resubmit(env, k, sk, sign_sk, ring, pos, keep_sig_images=True, phase2=None):
    """Client k's submission re-signed by `sign_sk` over `ring`, with key
    images, escrow and R_cons from `sk`: every proof is a real one."""
    s, p = dict(env.submissions)[k], phase2 or env.phase2s[k]
    e = Scalar.random()
    esc = encrypt(scalar_mul_base(sk), PK_TRACE_E2E, ephemeral=e)
    sig = sign(sign_sk, pos, ring, s.commitment_point.b + esc.c1.b + esc.c2.b + s.masked_vector_hash,
               base.RHO_T, base.RHO_E)
    it = sig.key_image_round if keep_sig_images else h_p(base.RHO_T).scalar_mul(sk)
    ie = sig.key_image_epoch if keep_sig_images else h_p(base.RHO_E).scalar_mul(sk)
    sub = dataclasses.replace(s, escrow_ciphertext=esc, ring_signature=sig, key_image_round=it, key_image_epoch=ie)
    pr = prove_consistency(sk, e, it, ie, esc, base.RHO_T, base.RHO_E, PK_TRACE_E2E,
                           rcons_transcript(s.commitment_point, s.masked_vector_hash,
                                            sketch_digest(p.sketch_commitment, p.masked_y_blindings)),
                           vrf_alpha=base.VRF_ALPHA)
    return sub, dataclasses.replace(p, identity_binding_proof=pr)


def _v1(env, sub, ring=None):
    return check_V1_ring_signature(sub, base.RHO_T, base.RHO_E, ring or env.ring)


def _v4(sub, p2):
    return check_V4_consistency(sub, p2, base.RHO_T, base.RHO_E, PK_TRACE_E2E, base.VRF_ALPHA)


# ---------------------------------------------------------------- the attacks

def test_control_a_member_resubmitting_honestly_passes(env):
    sub, p2 = _resubmit(env, 2, env.sks[2], env.sks[2], env.ring, 2)
    assert _v1(env, sub) and _v4(sub, p2)


def test_outsider_with_its_own_ring_fails_v1(env):
    sk = Scalar.random()
    sub, p2 = _resubmit(env, 2, sk, sk, [scalar_mul_base(sk)], 0)
    assert _v4(sub, p2)                 # everything else about it is valid
    assert not _v1(env, sub)


def test_revoked_member_signing_over_the_old_ring_fails_v1(env):
    sub, _ = _resubmit(env, 2, env.sks[2], env.sks[2], env.ring, 2)
    shorter = env.ring[:2] + env.ring[3:]
    assert _v1(env, sub, env.ring) and not _v1(env, sub, shorter)


def test_key_images_of_a_throwaway_key_fail_v1(env):
    """A ring member signs, but links and escrows a fresh key: V2 would never
    see a repeat, and an opening would name a key outside the ring."""
    sub, p2 = _resubmit(env, 2, Scalar.random(), env.sks[2], env.ring, 2, keep_sig_images=False)
    assert _v4(sub, p2)
    assert not _v1(env, sub)


def test_sketch_attached_by_someone_else_fails_v4(env):
    """A malicious server pairs an honest c_k with a sketch of huge norm."""
    s, p2 = dict(env.submissions)[2], env.phase2s[2]
    assert _v4(s, p2)
    sc, _, _ = NP.commit_sketch([10 ** 5] * base.SKETCH_M, b"norm_proof:" + s.commitment_point.b)
    assert sc.v > 1000 * p2.sketch_commitment.v
    assert not _v4(s, dataclasses.replace(p2, sketch_commitment=sc))
    swapped = list(p2.masked_y_blindings)
    swapped[0] = swapped[1]
    assert not _v4(s, dataclasses.replace(p2, masked_y_blindings=swapped))


def test_lying_sketch_with_omitted_blindings_is_rejected():
    """An A1-scale update behind an unrelated sketch, with the vector F7e
    needs left out. Everything else about the submission is valid."""
    env = base._build_env(cheater=5)
    s, p2 = _resubmit(env, 5, env.sks[5], env.sks[5], env.ring, 5,
                      phase2=dataclasses.replace(env.phase2s[5], masked_y_blindings=None))
    env.submissions = [(k, s if k == 5 else sub) for k, sub in env.submissions]
    env.phase2s[5] = p2
    out = base._run(env)
    assert out.rejected_reasons[5] == ["F7e_masked_blindings_missing"]
    assert out.aggregated_delta is None or 5 not in out.accepted_client_indices


def test_unauthenticated_and_replayed_entries_add_no_evidence():
    b, P, esc = EvidenceBoard(m=8), b"honest" * 5, object()
    entry = BoardEntry(P, 800, esc, True)
    b.post_round(0, 0, 100.0, [entry])
    honest = b.recompute_total(P, 0)
    assert honest > 0
    b2 = EvidenceBoard(m=8)
    b2.post_round(0, 0, 100.0, [entry, entry, BoardEntry(P, 10 ** 12, esc, False)])
    assert b2.recompute_total(P, 0) == honest


# ---------------------------------------------------------------- the register

T_C, N_C = 7, 10


@pytest.fixture(scope="module")
def committee():
    ids = list(range(1, N_C + 1))
    contribs = [generate_contribution(h, T_C, ids) for h in ids]
    pk_trace, shares = finalize(contribs, ids)
    return dict(ids=ids, pk_trace=pk_trace, shares=shares, pk_shares={i: pk_share_for(i, contribs) for i in ids})


def _opening(c, pk, total=99.0, holders=None):
    cert = calibrate_theta_worst_case(1.0, 25, 0.25, alpha=0.05)
    req = OpeningRequest(0, pk.b, total, cert, encrypt(pk, c["pk_trace"]))
    parts = {i: collect_partial_from_holder(i, c["shares"][i], c["pk_shares"][i], req, False)
             for i in (holders or c["ids"])}
    return req, run_opening_protocol(req, parts, c["pk_shares"], T_C, True)


def test_register_takes_effect_from_the_next_round_and_verifies(committee):
    ring = [scalar_mul_base(Scalar.random()) for _ in range(5)]
    reg = RevocationRegister(ring, committee["pk_shares"], T_C)
    assert reg.post(*_opening(committee, ring[3]), round_opened=4) == 3
    assert reg.ring_for_round(4) == ring
    assert reg.ring_for_round(5) == ring[:3] + ring[4:]
    assert reg.revoked_positions(5) == [3] and reg.verify_all()
    with pytest.raises(ValueError, match="already revoked"):
        reg.post(*_opening(committee, ring[3]), round_opened=5)


def test_register_refuses_openings_that_do_not_stand(committee):
    ring = [scalar_mul_base(Scalar.random()) for _ in range(5)]
    reg = RevocationRegister(ring, committee["pk_shares"], T_C)
    with pytest.raises(ValueError, match="not a ring member"):
        reg.post(*_opening(committee, scalar_mul_base(Scalar.random())), round_opened=0)
    req, verdict = _opening(committee, ring[1])
    with pytest.raises(ValueError, match="fewer than"):
        reg.post(req, dataclasses.replace(verdict, partials=verdict.partials[:T_C - 1]), round_opened=0)
    with pytest.raises(ValueError, match="fewer than"):      # one holder's partial repeated is one holder
        reg.post(req, dataclasses.replace(verdict, partials=[verdict.partials[0]] * T_C), round_opened=0)
    assert reg.openings == []
    # a server that drops an honest key without an opening is caught by clients
    reg.post(req, verdict, round_opened=0)
    assert reg.verify_all()
    reg.openings[0].revoked_pk = ring[2]
    assert not reg.verify_all()


def test_resume_with_fresh_keys_is_refused(committee):
    ring = [scalar_mul_base(Scalar.random()) for _ in range(5)]
    saved = RevocationRegister(ring, committee["pk_shares"], T_C)
    saved.post(*_opening(committee, ring[0]), round_opened=0)
    same = RevocationRegister(list(ring), committee["pk_shares"], T_C)
    same.restore(saved)
    assert same.revoked_positions(1) == [0]
    fresh = RevocationRegister([scalar_mul_base(Scalar.random()) for _ in range(5)], committee["pk_shares"], T_C)
    with pytest.raises(ValueError, match="readmit"):
        fresh.restore(saved)


# ---------------------------------------------------------------- end to end

torch = pytest.importorskip("torch")

N, ATTACKERS, START, ROUNDS, R_EPOCH = 12, [1, 6], 1, 5, 3


def _run_training(committee, revoke: bool, tmp_path, rounds=ROUNDS, resume=None, world=None):
    from types import SimpleNamespace

    import yaml

    from attacks.baseline_norm_attacks import craft_sign_flip
    from fl.round_loop import build_x25519_keys, precompute_pairwise_secrets, run_training_loop

    with open("configs/mvp_3day.yaml") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["sketch"]["m"] = 256
    cfg["protocol"].update(sampling_rate=1.0, epoch_rounds=R_EPOCH, n_clients=N)
    torch.manual_seed(0)
    if world is None:
        gen = torch.Generator().manual_seed(1)
        data = []
        for _ in range(N):
            y = torch.randint(0, 2, (40,), generator=gen)
            x = torch.randn(40, 6, generator=gen) + 1.5 * (2 * y[:, None].float() - 1)
            data.append(SimpleNamespace(images=x, labels=y))
        sks = [Scalar.random() for _ in range(N)]
        xs, xp = build_x25519_keys(N)
        world = dict(data=data, sks=sks, ring=[scalar_mul_base(s) for s in sks],
                     pairs=precompute_pairwise_secrets(xs, xp))
    model = torch.nn.Linear(6, 2)
    dim = sum(p.numel() for p in model.parameters())
    ring = world["ring"]
    board = EvidenceBoard(m=256, density=cfg["sketch"]["density"])
    reg = RevocationRegister(ring, committee["pk_shares"], T_C) if revoke else None
    opened = []

    def on_flag(p, t, total, esc, epoch, cert):
        req = OpeningRequest(epoch, p, total, cert, esc)
        kw = dict(board=board, rounds_per_epoch=R_EPOCH, sampling_rate=1.0, alpha=0.05)
        assert holder_check_request(req, board, R_EPOCH, 1.0, 0.05).ok
        parts = {i: collect_partial_from_holder(i, committee["shares"][i], committee["pk_shares"][i], req, False, **kw)
                 for i in committee["ids"]}
        verdict = run_opening_protocol(req, parts, committee["pk_shares"], T_C, True)
        idx = next(i for i, pk in enumerate(ring) if pk == verdict.opened_pk)
        opened.append((t, idx))
        if reg is not None:
            assert reg.post(req, verdict, t) == idx

    huge = np.full(dim, 50.0)

    def schedule(t, i, revoked):
        if t < START:
            return None
        if t == START:
            return huge
        # afterwards: a sign flip clipped to an honest size, which V3 accepts
        def flip(d, bt):
            f = craft_sign_flip(d)
            return f * min(1.0, 0.9 * bt / max(np.linalg.norm(f), 1e-12))
        return flip

    ckpt = str(tmp_path / f"c{int(revoke)}.pt")
    w, hist = run_training_loop(
        model=model, model_dim=dim, client_datasets=world["data"], ring=ring, client_sks=world["sks"],
        pairwise_secrets=world["pairs"], pk_trace=committee["pk_trace"],
        server_root_norms=np.full(10, 40000.0), CFG=cfg, rounds=rounds, lr=0.05, epochs=1, batch_size=20,
        verbose=False, cheater_client_idx=ATTACKERS, attack_schedule=schedule, revocations=reg,
        on_pseudonym_flagged=on_flag, evidence_board=board, checkpoint_path=ckpt, resume_from=resume)
    return hist, opened, reg, world, ckpt


def test_training_with_revocation_end_to_end(committee, tmp_path):
    hist, opened, reg, world, ckpt = _run_training(committee, True, tmp_path)
    assert [h["aborted"] for h in hist] == [False] * ROUNDS, [h.get("reason") for h in hist]
    assert all(h["aggregate_exact"] and h["f7e_passed"] is True and h["v5_passed"] for h in hist)
    honest = [i for i in range(N) if i not in ATTACKERS]
    # before: attackers behave, everybody is accepted
    assert hist[0]["accepted_client_indices"] == list(range(N)) and hist[0]["ring_size"] == N
    # attack round: rejected by V3 on the full ring, opened
    assert hist[1]["accepted_client_indices"] == honest and hist[1]["ring_size"] == N
    assert all(any(r.startswith("V3") for r in hist[1]["rejected_reasons"][a]) for a in ATTACKERS)
    assert sorted(opened) == [(START, a) for a in ATTACKERS]
    # after, in this epoch and (round 3 on) the next: the ONLY failing check
    # is the signature -- the updates themselves would have been accepted
    for h in hist[2:]:
        assert h["ring_size"] == N - len(ATTACKERS) and h["revoked_client_indices"] == ATTACKERS
        assert h["accepted_client_indices"] == honest
        assert h["rejected_reasons"] == {a: ["V1_ring_signature_failed"] for a in ATTACKERS}
        assert h["evidence_newly_flagged"] == []
    assert hist[3]["evidence_epoch"] == 1


def test_counterfactual_without_revocation_the_same_attackers_get_back_in(committee, tmp_path):
    hist, opened, *_ = _run_training(committee, False, tmp_path)
    assert {a for _, a in opened} == set(ATTACKERS)
    for h in hist[2:]:
        assert set(ATTACKERS) <= set(h["accepted_client_indices"])


def test_revocation_survives_checkpoint_and_resume(committee, tmp_path):
    from fl.round_loop import load_checkpoint
    _, _, _, world, ckpt = _run_training(committee, True, tmp_path, rounds=3)
    saved = load_checkpoint(ckpt)
    hist, opened, reg, *_ = _run_training(committee, True, tmp_path, resume=saved, world=world)
    assert [h["round"] for h in hist] == list(range(ROUNDS)) and opened == []
    assert reg.revoked_positions(ROUNDS) == ATTACKERS
    assert all(h["rejected_reasons"] == {a: ["V1_ring_signature_failed"] for a in ATTACKERS} for h in hist[2:])
    with pytest.raises(ValueError, match="readmit"):
        _run_training(committee, True, tmp_path, resume=load_checkpoint(ckpt))
