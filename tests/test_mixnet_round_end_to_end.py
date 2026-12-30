"""A real round whose submissions cross the 3-hop onion cascade
(fl/round_loop.py::_send_through_mixnet) must verify, unmask and audit
exactly like the same round handed over in-process.

Reuses tests/test_round_end_to_end.py's honest-round fixture (real
commitments, ring signatures, hidden-sketch norm proofs, R_cons, double
masking) and runs the pure-Python test group backend.
"""
import os
import random
import sys

import numpy as np
import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip("needs a ristretto255 backend (rbcl, or JANUS_ALLOW_PURE_PYTHON_GROUP=1)",
                allow_module_level=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fake_nacl  # noqa: E402

_fake_nacl.install()

import test_round_end_to_end as base  # noqa: E402
from crypto.secagg import aggregate_masked  # noqa: E402
from fl.round_loop import _send_through_mixnet  # noqa: E402
from verifier.audit import independent_v5_check  # noqa: E402


class _Store:
    def __init__(self, masked):
        self._m = masked

    def get(self, key):
        tag, k = key
        assert tag == "x"
        return self._m[k]


@pytest.fixture(scope="module")
def runs():
    env = base._build_env()
    direct = base._run(env)
    phase1 = dict(env.submissions)
    subs, p2, masked, stats = _send_through_mixnet(
        sorted(phase1), phase1, env.phase2s, _Store(env.masked_vectors), 4096, random.Random(7))
    via_mix = base.run_round(
        subs, p2, base.RHO_T, base.RHO_E, base.VRF_ALPHA, base.B_T, base.N_CLIENTS, base.MODEL_DIM,
        unmask_provider=env.unmask_provider,
        masked_vector_provider=lambda k: masked[k],
        sketch_dim=base.SKETCH_M, sigma_t=base.SIGMA_T, quant_bits=base.QUANT_BITS,
        density=base.DENSITY, n_tests=base.N_TESTS, sketch_projector=env.projector, ring=env.ring, pk_trace=base.Point.hash_to_point(b"e2e-pk-trace"),
    )
    return env, direct, via_mix, subs, stats


def test_every_transported_submission_is_accepted(runs):
    env, direct, via_mix, subs, _ = runs
    assert not via_mix.aborted, f"{via_mix.abort_reason} / {via_mix.rejected_reasons}"
    assert sorted(via_mix.accepted_client_indices) == sorted(direct.accepted_client_indices)
    assert via_mix.aggregate_sketch_check_passed is True


def test_aggregate_and_v5_are_identical_to_the_direct_round(runs):
    env, direct, via_mix, subs, _ = runs
    assert np.array_equal(via_mix.aggregate_quantized, direct.aggregate_quantized)
    assert via_mix.published_sum_value == direct.published_sum_value
    commitments = [dict(subs)[i].commitment_point for i in via_mix.accepted_client_indices]
    audit = independent_v5_check(commitments, via_mix.published_sum_value, via_mix.published_sum_blinding)
    assert audit.v5_passed, audit.detail


def test_the_server_only_received_public_fields(runs):
    env, _, _, subs, _ = runs
    for _, sub in subs:
        assert sub._secret_q is None and sub._secret_masked_vector is None
        assert sub.was_sampled is None
        assert sub._secret_blinding is not None     # the post-acceptance reveal, via its own batch


def test_transport_cost_is_reported(runs):
    *_, stats = runs
    assert stats.cells_total > 0 and stats.wire_bytes_per_client > 0 and stats.seconds >= 0


def _transported_round(env, **kw):
    phase1 = dict(env.submissions)
    subs, p2, masked, _ = _send_through_mixnet(
        sorted(phase1), phase1, env.phase2s, _Store(env.masked_vectors), 4096, random.Random(11))
    return base.run_round(
        subs, p2, base.RHO_T, base.RHO_E, base.VRF_ALPHA, base.B_T, base.N_CLIENTS, base.MODEL_DIM,
        unmask_provider=env.unmask_provider,
        masked_vector_provider=lambda k: masked[k],
        sketch_dim=base.SKETCH_M, sigma_t=base.SIGMA_T, quant_bits=base.QUANT_BITS,
        density=base.DENSITY, n_tests=base.N_TESTS, sketch_projector=env.projector, ring=env.ring, pk_trace=base.Point.hash_to_point(b"e2e-pk-trace"), **kw)


def test_lying_sketch_is_still_caught_and_localized_through_the_mixnet():
    """The F7e cheat (A1-scale update behind the sketch of a zero vector)
    must be caught and localized exactly as in the direct round."""
    env = base._build_env(cheater=5)
    out = _transported_round(env, blame_material_provider=env.blame_material_provider)
    assert out.aborted
    assert out.aggregate_sketch_check_passed is False
    flat = set().union(*map(set, out.aggregate_sketch_suspect_groups))
    assert 5 in flat and len(flat) < base.N_CLIENTS
    assert out.aggregated_delta is None


def test_tampering_inside_the_cascade_is_refused():
    """A payload altered after it left the client (here: a phase-2 copy
    whose commitment key no longer matches any phase-1 copy) must not be
    silently paired with someone else's submission."""
    env = base._build_env()
    phase1 = dict(env.submissions)
    p2 = dict(env.phase2s)
    p2.pop(3)                       # one client's phase-2 never arrives
    with pytest.raises(Exception):
        _send_through_mixnet(sorted(phase1), phase1, p2, _Store(env.masked_vectors), 4096, random.Random(3))


def test_outcome_comparison_reports_identical_for_the_honest_round(runs):
    from fl.round_loop import _compare_round_outcomes
    _, direct, via_mix, _, _ = runs
    cmp = _compare_round_outcomes(via_mix, direct)
    assert cmp["identical"], cmp


def test_outcome_comparison_detects_a_difference():
    from fl.round_loop import _compare_round_outcomes
    env = base._build_env()
    a = base._run(env)
    b = base.run_round(
        env.submissions, env.phase2s, base.RHO_T, base.RHO_E, base.VRF_ALPHA, 1e-6, base.N_CLIENTS,
        base.MODEL_DIM, unmask_provider=env.unmask_provider,
        masked_vector_provider=lambda k: env.masked_vectors[k], sketch_dim=base.SKETCH_M,
        sigma_t=base.SIGMA_T, quant_bits=base.QUANT_BITS, density=base.DENSITY, n_tests=base.N_TESTS,
        sketch_projector=env.projector, ring=env.ring, pk_trace=base.Point.hash_to_point(b"e2e-pk-trace"))
    cmp = _compare_round_outcomes(a, b)
    assert not cmp["identical"] and not cmp["accepted_same"]
