"""Key holders check an opening request against the public evidence board
before decrypting (FIX.md 2026-12-14c; fl/bulletin.py, fl/trace.py::
holder_check_request). Real DKG committee, real ElGamal escrows, real
epoch pseudonyms sk * H_p(rho_e).

The framing server (attack A8) tries three ways to have an honest client
opened: an inflated evidence total, a forged threshold certificate, and a
guilty pseudonym paired with the honest client's escrow. Each is refused
by every key holder, so no partial decryption exists and nothing opens.
Without the check (the counterfactual), the inflated total opens the
honest client -- the attack is real.
"""
from __future__ import annotations

import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip("no ristretto255 backend available (install rbcl or set JANUS_ALLOW_PURE_PYTHON_GROUP=1)",
                allow_module_level=True)

from crypto.clsag import h_p
from crypto.dkg import finalize, generate_contribution, pk_share_for, verify_sub_share
from crypto.elgamal_threshold import encrypt
from crypto.ristretto import Scalar, scalar_mul_base
from crypto.sketch import int_sketch_norm_sq_bound
from fl.bulletin import BoardEntry, EvidenceBoard, escrow_bound_from_reasons
from fl.evidence import CalibrationCertificate, calibrate_theta_worst_case
from fl.trace import (OpeningRequest, collect_partial_from_holder, holder_check_request,
                      run_opening_protocol)
from fl.trace_wiring import EpochEvidenceState
from crypto.sketch import int_sketch_norm

M, R, P, ALPHA, T_C, N_C = 8192, 25, 0.25, 0.05, 7, 10
EPOCH = 0
RHO_E = f"epoch-{EPOCH}".encode()


@pytest.fixture(scope="module")
def world():
    ids = list(range(1, N_C + 1))
    contribs = [generate_contribution(h, T_C, ids) for h in ids]
    for c in contribs:
        for j in ids:
            assert verify_sub_share(c.sub_shares[j], c.feldman_commitments)
    pk_trace, shares = finalize(contribs, ids)
    pk_shares = {i: pk_share_for(i, contribs) for i in ids}
    sks = [Scalar.random() for _ in range(6)]
    pks = [scalar_mul_base(s) for s in sks]
    pseud = [h_p(RHO_E).scalar_mul(s).b for s in sks]
    attacker, honest = 0, 1
    B = 1000.0
    board = EvidenceBoard(m=M)
    escrows = {}
    for t in range(3):                       # 3 rounds of one epoch
        entries = []
        for k in range(len(sks)):
            esc = encrypt(pks[k], pk_trace)
            escrows.setdefault(k, []).append(esc)
            if k == attacker:                # model replacement: rejected by V3, huge v
                v, reasons = int_sketch_norm_sq_bound(100 * B, M), ["V3_norm_bound_exceeded"]
            else:                            # honest at the bound: evidence 1 per round
                v, reasons = int_sketch_norm_sq_bound(B, M), []
            entries.append(BoardEntry(pseudonym=pseud[k], v=v, escrow=esc,
                                      escrow_bound=escrow_bound_from_reasons(reasons)))
        board.post_round(t, EPOCH, B, entries)
    cert = calibrate_theta_worst_case(1.0, R, P, alpha=ALPHA)
    return dict(ids=ids, shares=shares, pk_shares=pk_shares, pks=pks, pseud=pseud, board=board,
                escrows=escrows, cert=cert, attacker=attacker, honest=honest)


def _open(w, request, with_check=True):
    kw = dict(board=w["board"], rounds_per_epoch=R, sampling_rate=P, alpha=ALPHA) if with_check else {}
    partials = {}
    for i in w["ids"]:
        pd = collect_partial_from_holder(i, w["shares"][i], w["pk_shares"][i], request, False, **kw)
        if pd is not None:
            partials[i] = pd
    return partials, run_opening_protocol(request, partials, w["pk_shares"], T_C, admin_authorized=True)


def test_board_total_equals_server_accumulator(world):
    """The holders' recomputed total is the server's own total: the check
    never refuses an honest server's request."""
    w = world
    st = EpochEvidenceState(epoch_rounds=R, sampling_rate=P, server_root_norms=None, worst_case_ev_cap=1.0)
    for r in w["board"].rounds:
        st.record_round(r.t, [(e.pseudonym, int_sketch_norm(e.v, M)) for e in r.entries], r.B_t)
    for p in w["pseud"]:
        assert w["board"].recompute_total(p, EPOCH) == st.total_for(p)


def test_legitimate_request_opens_the_attacker(world):
    w = world
    a = w["attacker"]
    req = OpeningRequest(EPOCH, w["pseud"][a], w["board"].recompute_total(w["pseud"][a], EPOCH),
                         w["cert"], w["escrows"][a][-1])
    chk = holder_check_request(req, w["board"], R, P, ALPHA)
    assert chk.ok and chk.recomputed_total > chk.theta == 10.0
    partials, verdict = _open(w, req)
    assert len(partials) == N_C and verdict.opened and verdict.opened_pk == w["pks"][a]


def test_inflated_total_refused_and_real_without_check(world):
    """The server claims 15 for an honest pseudonym whose real total is 3."""
    w = world
    h = w["honest"]
    req = OpeningRequest(EPOCH, w["pseud"][h], 15.0, w["cert"], w["escrows"][h][-1])
    chk = holder_check_request(req, w["board"], R, P, ALPHA)
    assert not chk.ok and chk.recomputed_total == pytest.approx(3.0)
    partials, verdict = _open(w, req)
    assert partials == {} and not verdict.opened
    # counterfactual: holders that do not check decrypt the honest client
    _, verdict_unchecked = _open(w, req, with_check=False)
    assert verdict_unchecked.opened and verdict_unchecked.opened_pk == w["pks"][h]


def test_forged_certificate_refused(world):
    """theta = 0 in the certificate: the honest total 3 'exceeds' it."""
    w = world
    h = w["honest"]
    forged = CalibrationCertificate(theta=0.0, alpha=ALPHA, n_permutations=0, empirical_fp_rate_at_theta=0.0)
    req = OpeningRequest(EPOCH, w["pseud"][h], 3.0, forged, w["escrows"][h][-1])
    chk = holder_check_request(req, w["board"], R, P, ALPHA)
    assert not chk.ok and any("certificate" in r for r in chk.reasons)
    partials, verdict = _open(w, req)
    assert partials == {} and not verdict.opened


def test_escrow_swap_refused(world):
    """Guilty pseudonym (total far above theta) with the honest client's escrow."""
    w = world
    a, h = w["attacker"], w["honest"]
    req = OpeningRequest(EPOCH, w["pseud"][a], w["board"].recompute_total(w["pseud"][a], EPOCH),
                         w["cert"], w["escrows"][h][-1])
    chk = holder_check_request(req, w["board"], R, P, ALPHA)
    assert not chk.ok and chk.recomputed_total > chk.theta
    assert any("escrow" in r for r in chk.reasons)
    partials, verdict = _open(w, req)
    assert partials == {} and not verdict.opened
    _, verdict_unchecked = _open(w, req, with_check=False)
    assert verdict_unchecked.opened and verdict_unchecked.opened_pk == w["pks"][h]


def test_escrow_bound_only_after_v1_and_v4():
    assert escrow_bound_from_reasons([])
    assert escrow_bound_from_reasons(["V3_norm_bound_exceeded (v=1)", "V6_sampling"])
    assert not escrow_bound_from_reasons(["V1_ring_signature_failed"])
    assert not escrow_bound_from_reasons(["V3_norm_bound_exceeded", "V4_consistency_failed"])


def test_unbound_escrow_cannot_be_opened(world):
    """An escrow posted with a submission that failed V4 is not bound to its
    pseudonym (R_cons did not verify), so a request using it is refused."""
    w = world
    board = EvidenceBoard(m=M)
    a = w["attacker"]
    esc = encrypt(w["pks"][a], scalar_mul_base(Scalar.random()))
    for t in range(12):
        board.post_round(t, EPOCH, 1000.0, [BoardEntry(w["pseud"][a], int_sketch_norm_sq_bound(1000.0, M), esc,
                                                         escrow_bound=False)])
    req = OpeningRequest(EPOCH, w["pseud"][a], board.recompute_total(w["pseud"][a], EPOCH), w["cert"], esc)
    chk = holder_check_request(req, board, R, P, ALPHA)
    assert chk.recomputed_total == 0.0 and not chk.ok      # and it adds no evidence either
    assert any("escrow" in r for r in chk.reasons)
