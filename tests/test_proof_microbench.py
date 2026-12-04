"""tools/proof_microbench.py measures real proofs; tools/proof_system_comparison.py
predicts their sizes from a formula. The two must agree (up to the few
bytes of variable-length integer fields), or the comparison table in the
paper is comparing against the wrong number."""
import os
import sys

import pytest

from crypto.ristretto import backend_name

if backend_name() is None:
    pytest.skip("needs a ristretto255 backend", allow_module_level=True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import proof_microbench as mb  # noqa: E402
import proof_system_comparison as cmp  # noqa: E402


@pytest.fixture(scope="module")
def res():
    return mb.bench(reps=1, ring_size=5, range_bits=[8, 16], sketch_ms=[8, 16], n_c=4, t=3, ring_sizes=[3, 6],
                    wrap_tests=[2], wrap_model_dim=100, wrap_m=8)


def test_range_proof_size_matches_formula(res):
    for nb in (8, 16):
        assert abs(res["range_proof"][str(nb)]["bytes"] - cmp.ours_range_proof_bytes(nb)) <= 8


def test_norm_proof_size_matches_formula(res):
    for m in (8, 16):
        assert abs(res["sketch_norm_proof"][str(m)]["bytes"] - cmp.ours_norm_proof_bytes(m)) <= 8


def test_ring_signature_size_is_linear_in_ring_size(res):
    # 2n scalars (challenges, responses) + 2 key images
    for n in (3, 6):
        assert res["ring_scaling"][str(n)]["bytes"] == (2 * n + 2) * 32


def test_published_formulas():
    assert cmp.bp_range_bytes(64) == 672          # the figure Bulletproofs implementations report for 64 bits
    assert cmp.plonk_bytes(cmp.BN254) == 480
    assert cmp.groth16_bytes(cmp.BN254) == 128
