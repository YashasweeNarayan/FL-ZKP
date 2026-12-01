"""The notebooks' opening handler (`OPENING_HANDLER_CELL`) now records WHICH
client the committee de-anonymized and whether it is one of the run's real
attackers (added 2026-12-01). This executes that exact cell source -- the
string every run notebook embeds -- against a real DKG committee and real
threshold-ElGamal escrows, so the identity check itself is tested, not
just the primitives under it.

Runs under the test-only pure-Python ristretto255 backend.
"""
from __future__ import annotations

import os
import sys

import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip(
        "no ristretto255 backend available: install rbcl, or set "
        "JANUS_ALLOW_PURE_PYTHON_GROUP=1 to use the test-only pure-Python "
        "backend (crypto/_ristretto_py.py)",
        allow_module_level=True,
    )

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks"))

import _build_mvp_run_notebooks as gen  # noqa: E402
from crypto.dkg import finalize, generate_contribution, pk_share_for  # noqa: E402
from crypto.elgamal_threshold import encrypt  # noqa: E402
from crypto.ristretto import Scalar, scalar_mul_base  # noqa: E402
from fl.evidence import CalibrationCertificate  # noqa: E402

N_CLIENTS = 6
N_HOLDERS = 10
T = 7
CERT = CalibrationCertificate(theta=3.0, alpha=0.05, n_permutations=200, empirical_fp_rate_at_theta=0.048)


@pytest.fixture(scope="module")
def ns():
    """Notebook-like global namespace: ring + committee as RING_CELL builds them,
    then the real OPENING_HANDLER_CELL executed into it."""
    ring = [scalar_mul_base(Scalar.random()) for _ in range(N_CLIENTS)]
    key_holder_ids = list(range(1, N_HOLDERS + 1))
    contributions = [generate_contribution(h, T, key_holder_ids) for h in key_holder_ids]
    pk_trace, key_holder_shares = finalize(contributions, key_holder_ids)
    pk_shares = {i: pk_share_for(i, contributions) for i in key_holder_ids}
    g = {
        "ring": ring, "t": T, "key_holder_ids": key_holder_ids,
        "key_holder_shares": key_holder_shares, "pk_shares": pk_shares, "PK_trace": pk_trace,
    }
    exec(gen.OPENING_HANDLER_CELL, g)
    return g


def _flag(g, client_idx, round_idx):
    escrow = encrypt(g["ring"][client_idx], g["PK_trace"])
    g["on_pseudonym_flagged"](f"pseudonym-{client_idx}".encode(), round_idx, 4.2, escrow, 0, CERT)
    return g["traceability_log"][-1]


def test_opened_attacker_is_identified_as_that_attacker(ns):
    ns["CHEATER_CLIENT_IDX"] = [0, 1]
    entry = _flag(ns, 1, round_idx=0)
    assert entry["opened"]
    assert entry["opened_client_index"] == 1
    assert entry["opened_is_attacker"] is True
    assert ns["_opened_identity_checks"][-1] == (0, 1, True)


def test_opened_honest_client_is_reported_as_a_false_accusation(ns):
    ns["CHEATER_CLIENT_IDX"] = [0, 1]
    entry = _flag(ns, 4, round_idx=2)
    assert entry["opened"]
    assert entry["opened_client_index"] == 4
    assert entry["opened_is_attacker"] is False


def test_clean_run_with_no_attackers_counts_any_opening_as_wrong(ns):
    ns["CHEATER_CLIENT_IDX"] = []
    entry = _flag(ns, 0, round_idx=3)
    assert entry["opened_client_index"] == 0
    assert entry["opened_is_attacker"] is False

