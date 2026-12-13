"""Rule logic of baselines/bound_rule_benchmark.py (T4). Pure numpy; the
torch training loop itself runs only in the T4 notebooks."""
import numpy as np
import pytest

from baselines.bound_rule_benchmark import RULES, RuleState, clip_to
from fl.norm_rule import clip_target, median_rule_threshold, update_threshold_median_rule

ROOT = np.array([1.0, 1.1, 0.9, 1.05, 0.95])


def test_median_clip_matches_protocol_rule():
    """The benchmark's median_clip must be the same function as the one the
    protocol runs (fl/norm_rule.py), or the comparison says nothing."""
    st = RuleState("median_clip", ROOT)
    th = median_rule_threshold(ROOT, lam=1.5)
    assert st.B == pytest.approx(th.B_t)
    assert st.client_clip_target() == pytest.approx(clip_target(th.B_t, 0.10))
    for norms in ([0.5, 2.0, 1.2, 0.0], [3.0, 3.0, 0.1], [0.0, 0.0]):
        acc, _ = st.decide(np.array(norms))
        st.update(np.array(norms), acc)
        th = update_threshold_median_rule(th, np.array(norms), lam=1.5)
        assert st.B == pytest.approx(th.B_t)


def test_ema_accepted_learns_only_from_accepted():
    st = RuleState("ema_accepted", ROOT)
    b0 = st.B
    norms = np.array([5.0, 6.0, 7.0, 0.5])            # three far above the bound
    acc, _ = st.decide(norms)
    assert list(acc) == [False, False, False, True]
    st.update(norms, acc)
    assert st.B < b0                                   # learned from 0.5 only: the bound shrinks


def test_flame_clip_scales_to_round_median_and_rejects_nothing():
    st = RuleState("flame_clip", ROOT)
    norms = np.array([1.0, 2.0, 4.0, 8.0, 3.0])
    acc, scale = st.decide(norms)
    assert acc.all()
    assert np.allclose(norms * scale, np.minimum(norms, 3.0))


def test_fixed_and_none():
    st = RuleState("fixed", ROOT)
    b = st.B
    st.update(np.array([9.0, 9.0, 9.0]), np.array([False] * 3))
    assert st.B == b
    st = RuleState("none", ROOT)
    acc, scale = st.decide(np.array([1e9, 1.0]))
    assert acc.all() and (scale == 1).all() and st.client_clip_target() is None


def test_server_ref_follows_reference():
    st = RuleState("server_ref", ROOT)
    st.set_server_reference(2.0)
    assert st.B == pytest.approx(3.0)
    assert st.decide(np.array([2.9, 3.1]))[0].tolist() == [True, False]


def test_clip_to():
    d = np.array([3.0, 4.0])
    out, f = clip_to(d, 2.5)
    assert np.linalg.norm(out) == pytest.approx(2.5) and f == pytest.approx(0.5)
    out, f = clip_to(d, 10.0)
    assert out is d and f == 1.0
    out, f = clip_to(d, None)
    assert out is d and f == 1.0


def test_all_rules_construct():
    for r in RULES:
        RuleState(r, ROOT)
    with pytest.raises(ValueError):
        RuleState("krum", ROOT)


def test_median_clip_growth_capped_in_benchmark():
    from baselines.bound_rule_benchmark import RuleState
    st = RuleState("median_clip", root_norms=np.array([1.0, 1.0, 1.0]))
    B0 = st.B
    st.update(np.array([0.5, 1e6, 1e6]), np.array([True, False, False]))
    assert st.B == pytest.approx(1.5 * B0)
