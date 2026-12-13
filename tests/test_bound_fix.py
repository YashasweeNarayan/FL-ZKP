"""Tests for the median_clip bound rule (FIX.md 2026-12-12, branch bound-fix).

The rule: B_{t+1} = lam * median of the sketched norms of EVERY sampled
submission of round t (accepted or rejected); honest clients clip their
update to B_t / sqrt(1 + clip_margin) before committing; theta is
calibrated for the worst-case honest client (evidence capped at 1 per
sampled round). These tests pin each of those properties, and reproduce
the failure of the earlier rule (frozen bound when honest norms grow) so
the regression is visible.
"""
from __future__ import annotations

from math import comb

import numpy as np
import pytest

from crypto.sketch import SketchProjector, int_sketch_norm, int_sketch_norm_sq_bound
from fl.client import center_mod_p_mask, clip_update_to_norm, quantize
from fl.evidence import calibrate_theta_worst_case
from fl.norm_rule import (
    NormThreshold,
    clip_target,
    median_rule_threshold,
    update_threshold_from_sampled,
    update_threshold_median_rule,
)

LAM = 1.5
MARGIN = 0.10
BITS = 16


def _signed_q(delta):
    return center_mod_p_mask(quantize(delta, bits=BITS)).astype(np.int64)


# --------------------------------------------------------------------------
# The rule itself
# --------------------------------------------------------------------------

def test_bound_is_median_of_all_sampled_norms():
    norms = np.array([3.0, 10.0, 4.0, 100.0, 5.0])
    th = median_rule_threshold(norms, lam=LAM)
    assert th.median == pytest.approx(5.0)
    assert th.B_t == pytest.approx(LAM * 5.0)
    nxt = update_threshold_median_rule(th, norms, lam=LAM)
    assert nxt.B_t == pytest.approx(7.5)


def test_rejected_norms_enter_the_bound():
    """The failure of the earlier rule: honest norms grow past the bound,
    those updates are rejected, and a rule that learns only from accepted
    norms never sees them. Under median_clip every sampled norm counts, so
    the bound moves up with them."""
    prev = NormThreshold(median=1.0, mad=0.0, B_t=1.5, k=LAM)
    all_sampled = np.array([1.6, 1.7, 1.8, 1.65, 1.75, 1.4])   # most above B_t = 1.5
    accepted_only = all_sampled[all_sampled <= prev.B_t]         # [1.4]
    new = update_threshold_median_rule(prev, all_sampled, lam=LAM)
    assert new.B_t == pytest.approx(LAM * min(np.median(all_sampled), prev.B_t))   # growth cap
    assert new.B_t > max(all_sampled)                            # every honest norm now fits
    old = update_threshold_median_rule(prev, accepted_only, lam=LAM)
    assert old.B_t < new.B_t


def test_dummy_zero_updates_ignored():
    prev = NormThreshold(median=2.0, mad=0.0, B_t=3.0, k=LAM)
    norms = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0])
    assert update_threshold_median_rule(prev, norms, lam=LAM).B_t == pytest.approx(LAM * 3.0)
    # a round with no sampled client keeps the bound
    assert update_threshold_median_rule(prev, np.zeros(10), lam=LAM) is prev


# --------------------------------------------------------------------------
# Client-side clipping
# --------------------------------------------------------------------------

def test_client_clip_passes_v3_exactly():
    """An honest update clipped to clip_target(B_t) must pass the server's
    exact integer check v <= int_sketch_norm_sq_bound(B_t) under sketches
    the client could not know when it committed (fresh seeds)."""
    rng = np.random.default_rng(0)
    d, m, density = 2000, 8192, 1.0 / 3.0
    worst = 0.0
    for trial in range(6):
        delta = rng.standard_normal(d) * (0.01 if trial % 2 else 0.05)
        delta[: d // 10] *= 8.0                      # heavy-tailed coordinates
        B_t = 0.5 * float(np.linalg.norm(_signed_q(delta)))   # forces clipping
        clipped, factor = clip_update_to_norm(delta, clip_target(B_t, MARGIN), BITS)
        assert factor < 1.0
        q = _signed_q(clipped)
        assert np.linalg.norm(q) <= clip_target(B_t, MARGIN)
        bound_sq = int_sketch_norm_sq_bound(B_t, m, density)
        for s in range(3):
            proj = SketchProjector(seed=f"bound-fix-{trial}-{s}".encode(), m=m, d=d, density=density)
            y = proj.project_int(q).astype(np.int64)
            v = int(np.sum(y * y))
            assert v <= bound_sq, f"trial {trial} seed {s}: v={v} > {bound_sq}"
            worst = max(worst, v / (m * density * float(np.sum(q.astype(np.float64) ** 2))))
    assert worst < 1.0 + MARGIN


def test_unclipped_update_unchanged_below_bound():
    rng = np.random.default_rng(1)
    delta = rng.standard_normal(500) * 0.01
    big = 10.0 * float(np.linalg.norm(_signed_q(delta)))
    out, factor = clip_update_to_norm(delta, big, BITS)
    assert factor == 1.0
    assert out is delta
    zero = np.zeros(500)
    out0, f0 = clip_update_to_norm(zero, 1.0, BITS)
    assert f0 == 1.0 and not np.any(out0)


# --------------------------------------------------------------------------
# Round-level behaviour (simulated norms, the V3 decision as the server makes it)
# --------------------------------------------------------------------------

def _simulate(rule, honest_norm_fn, n_rounds, n_clients=50, p=0.25, attackers=(), attack_value=None,
              sketch_sd=0.016, seed=0, B0=1.0):
    """Returns (bounds, honest_rejections, attacker_accepts). honest_norm_fn(t, i) gives client i's
    true update norm in round t. rule = 'median_clip' or 'ema_accepted' (the earlier rule)."""
    rng = np.random.default_rng(seed)
    th = (median_rule_threshold(np.array([B0 / LAM]), lam=LAM) if rule == "median_clip"
          else NormThreshold(median=B0 / 1.2, mad=B0 * 0.2 / 3, B_t=B0, k=3.0))
    bounds, honest_rej, att_acc = [], 0, 0
    for t in range(n_rounds):
        B = th.B_t
        bounds.append(B)
        sampled_norms, accepted_norms = [], []
        for i in range(n_clients):
            if rng.random() >= p:
                continue                                  # dummy: norm 0, not part of either rule
            if i in attackers:
                n = attack_value(B)
            else:
                n = honest_norm_fn(t, i)
                if rule == "median_clip":
                    n = min(n, clip_target(B, MARGIN))
            n_hat = n * np.sqrt(max(1.0 + rng.normal(0.0, sketch_sd), 0.0))   # sketch error on ||q||^2
            sampled_norms.append(n_hat)
            if n_hat <= B:
                accepted_norms.append(n_hat)
                att_acc += i in attackers
            elif i not in attackers:
                honest_rej += 1
        if rule == "median_clip":
            th = update_threshold_median_rule(th, np.array(sampled_norms), lam=LAM)
        else:
            th = update_threshold_from_sampled(th, np.array(accepted_norms), k=3.0, alpha=0.3)
    return np.array(bounds), honest_rej, att_acc


def test_no_freeze_when_honest_norms_grow():
    """small_resnet+MNIST in miniature: honest norms jump 14% after round 0
    and keep growing 3% a round. The earlier rule rejects them and stops
    moving; median_clip rejects none and follows them."""
    base = np.random.default_rng(7).lognormal(0.0, 0.05, size=50)

    def honest(t, i):
        return base[i] * (1.0 if t == 0 else 1.14 * 1.03 ** (t - 1))

    b_new, rej_new, _ = _simulate("median_clip", honest, 20, B0=1.1)
    assert rej_new == 0
    assert b_new[-1] > 1.5 * 1.14 * 1.03 ** 18 * np.median(base) * 0.9   # tracked the growth
    b_old, rej_old, _ = _simulate("ema_accepted", honest, 20, B0=1.1)
    assert rej_old > 50                                                   # the earlier rule's failure
    assert b_old[-1] < b_new[-1]


def test_minority_attackers_inflation_bounded():
    """f = 20% of clients always submit far above the bound (and, in a
    second run, exactly at it, the low-and-slow strategy). The bound must
    stay below lam times the honest 1/(2(1-f)) = 0.625 quantile."""
    rng = np.random.default_rng(3)
    honest_base = rng.lognormal(0.0, 0.3, size=50)
    attackers = set(range(10))
    honest_vals = honest_base[[i for i in range(50) if i not in attackers]]
    ceiling = LAM * np.quantile(honest_vals, 1.0 / (2 * (1 - 0.2)))
    for attack in (lambda B: 1e6, lambda B: 0.999 * B):
        bounds, rej, _ = _simulate("median_clip", lambda t, i: honest_base[i], 200,
                                   attackers=attackers, attack_value=attack, seed=5, B0=1.0)
        assert rej == 0
        # per-round medians are over ~12 sampled norms, so allow sampling noise above the ceiling
        assert np.median(bounds[20:]) <= ceiling * 1.05
        assert np.max(bounds) <= ceiling * 1.6        # no ratchet: no runaway over 200 rounds


# --------------------------------------------------------------------------
# Opening threshold
# --------------------------------------------------------------------------

def test_theta_calibration_with_clipped_norms():
    R, p, alpha = 25, 0.25, 0.05
    cert = calibrate_theta_worst_case(1.0, R, p, alpha=alpha)
    k_star = int(round(cert.theta))
    tail = sum(comb(R, k) * p ** k * (1 - p) ** (R - k) for k in range(k_star + 1, R + 1))
    assert tail <= alpha
    tail_one_lower = sum(comb(R, k) * p ** k * (1 - p) ** (R - k) for k in range(k_star, R + 1))
    assert tail_one_lower > alpha                          # smallest such k
    assert cert.empirical_fp_rate_at_theta == pytest.approx(tail)
    # worst-case honest client: evidence 1.0 in every sampled round
    rng = np.random.default_rng(11)
    totals = rng.binomial(R, p, size=200_000) * 1.0
    assert np.mean(totals > cert.theta) <= alpha + 0.005
    # any honest client below the cap crosses theta no more often
    totals_low = rng.binomial(R, p, size=200_000) * rng.uniform(0.3, 1.0, size=200_000)
    assert np.mean(totals_low > cert.theta) <= np.mean(totals > cert.theta)


# --------------------------------------------------------------------------
# FEMNIST bootstrap crash
# --------------------------------------------------------------------------

def test_bootstrap_accepts_femnist_dataset(monkeypatch):
    torch = pytest.importorskip("torch")
    import fl.round_loop as RL

    class FemnistLike:
        def __init__(self, images, labels, writer_ids):   # writer_ids required, as in FemnistClientDataset
            self.images, self.labels, self.writer_ids = images, labels, writer_ids

    root = FemnistLike(torch.zeros(40, 1, 28, 28), torch.zeros(40, dtype=torch.long), ["w"] * 40)
    seen = []

    def fake_train(model, w0, sub, *a, **k):
        seen.append(int(sub.labels.shape[0]))
        return np.full(10, 0.01)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 5)

    monkeypatch.setattr(RL, "local_train_delta", fake_train)
    cfg = {"local_training": {"lr": 0.01, "local_epochs": 1, "batch_size": 4}, "protocol": {"quant_bits": BITS}}
    norms = RL.bootstrap_norms_from_server_root(TinyModel(), root, cfg, n_samples=3, subset_size=20, verbose=False)
    assert seen == [20, 20, 20]
    assert norms.shape == (3,) and np.all(norms > 0)


# --------------------------------------------------------------------------
# FIX.md 2026-12-12b: unsampled submissions must not enter the bound
# --------------------------------------------------------------------------

def test_only_proven_sampled_norms_count():
    from fl.round_loop import _counts_toward_bound
    assert _counts_toward_bound(None) and _counts_toward_bound([])                       # accepted
    assert _counts_toward_bound(["V3_norm_bound_exceeded (v=9, norm_bound_sq=4, B_t=1.000)"])
    assert not _counts_toward_bound(["V6_unsampled_client_sent_nonzero_update (v=9)"])
    assert not _counts_toward_bound(["V3_norm_bound_exceeded (v=9, norm_bound_sq=4, B_t=1.000)",
                                     "V6_unsampled_client_sent_nonzero_update (v=9)"])  # unsampled AND too big
    assert not _counts_toward_bound(["V1_ring_signature_failed"])
    assert not _counts_toward_bound(["V4_consistency_failed"])
    assert not _counts_toward_bound(["V2_double_submission"])


def test_unsampled_attackers_cannot_flood_the_bound():
    """10 of 50 attackers submit a huge update EVERY round, sampled or not.
    Unsampled ones are rejected by V6. If their norms counted, attackers
    would be ~half of the norms each round (honest clients enter only when
    sampled, p = 0.25) and the median would follow them; with the filter
    only sampled attackers count and the bound stays at the honest level.
    (With the growth cap, the flood no longer explodes; it still holds the
    bound well above the honest level, which the filter prevents.)"""
    rng = np.random.default_rng(21)
    honest_base = rng.lognormal(0.0, 0.3, size=50)
    attackers = set(range(10))
    p = 0.25

    def run(count_unsampled):
        th = median_rule_threshold(np.array([1.0]), lam=LAM)
        bounds = []
        for t in range(100):
            B = th.B_t
            bounds.append(B)
            counted = []
            for i in range(50):
                sampled = rng.random() < p
                if i in attackers:
                    if sampled or count_unsampled:
                        counted.append(1e6)                       # rejected by V3 (and V6 if unsampled)
                elif sampled:
                    counted.append(min(honest_base[i], clip_target(B, MARGIN)))
            th = update_threshold_median_rule(th, np.array(counted), lam=LAM)
        return np.array(bounds)

    honest_vals = honest_base[[i for i in range(50) if i not in attackers]]
    ceiling = LAM * np.quantile(honest_vals, 1.0 / (2 * (1 - 0.2)))
    filtered = run(count_unsampled=False)
    flooded = run(count_unsampled=True)
    assert np.median(filtered[10:]) <= ceiling * 1.05
    assert np.median(flooded[10:]) > 1.5 * ceiling       # the hole the filter closes
    assert np.all(flooded[1:] <= LAM * flooded[:-1] * (1 + 1e-12))   # but growth stays capped


def test_clip_never_fails_at_small_resnet_scale():
    """FIX.md 2026-12-12c: the first clip loop failed on ~2% of late-round
    small_resnet updates (d = 263,290, ||q|| ~ 27k): rounding biases the
    norm upward by ~0.4 units and the loop shrank by 1e-9 per step. It
    crashed T3 small_resnet+MNIST in round 15."""
    from fl.client import _signed_q_norm
    rng = np.random.default_rng(0)
    d = 263_290
    for _ in range(40):
        delta = rng.standard_normal(d) * (53 / 2 ** 16) * rng.uniform(0.8, 1.6)
        target = _signed_q_norm(delta, BITS) * rng.uniform(0.6, 0.99)
        out, f = clip_update_to_norm(delta, target, BITS)
        assert _signed_q_norm(out, BITS) <= target
        assert f >= (target / _signed_q_norm(delta, BITS)) * 0.99


def _clip_loop_as_first_run(delta, clip_norm_q, bits=16, max_iter=8):
    """The clip loop as committed in 222f034/1d9f6ab (raises where it gave up)."""
    from fl.client import _signed_q_norm
    q_norm = _signed_q_norm(delta, bits)
    if q_norm <= clip_norm_q:
        return delta, 1.0
    factor = 1.0
    for _ in range(max_iter):
        factor *= (clip_norm_q / q_norm) * (1.0 - 1e-9)
        q_norm = _signed_q_norm(delta * factor, bits)
        if q_norm <= clip_norm_q:
            return delta * factor, factor
    raise ArithmeticError("gave up")


def test_clip_identical_to_first_runs_wherever_they_succeeded():
    """FIX.md 2026-12-12d: the final clip must give bit-for-bit the factor
    the T1/T2/T3 runs used whenever their loop succeeded, so those runs are
    exactly what the final code computes."""
    from fl.client import _signed_q_norm
    rng = np.random.default_rng(5)
    d, compared, gave_up = 100_000, 0, 0
    for _ in range(120):
        delta = rng.standard_normal(d) * (30 / 2 ** 16) * rng.uniform(0.8, 1.6)
        target = _signed_q_norm(delta, BITS) * rng.uniform(0.6, 1.2)
        try:
            old_out, old_f = _clip_loop_as_first_run(delta, target, BITS)
        except ArithmeticError:
            gave_up += 1
            out, f = clip_update_to_norm(delta, target, BITS)
            assert _signed_q_norm(out, BITS) <= target
            continue
        out, f = clip_update_to_norm(delta, target, BITS)
        assert f == old_f and np.array_equal(out, old_out)
        compared += 1
    assert compared > 80


def test_clip_bisection_fallback_always_fits():
    """max_iter = 0 sends every clipped update straight to the bisection."""
    from fl.client import _signed_q_norm
    rng = np.random.default_rng(1)
    d = 50_000
    for _ in range(40):
        delta = rng.standard_normal(d) * (20 / 2 ** 16)
        target = _signed_q_norm(delta, BITS) * rng.uniform(0.5, 0.99)
        out, f = clip_update_to_norm(delta, target, BITS, max_iter=0)
        assert _signed_q_norm(out, BITS) <= target
        assert 0.0 < f < 1.0


# --------------------------------------------------------------------------
# Growth cap: B_{t+1} = lam * min(median, B_t)   (FIX.md 2026-12-14)
# --------------------------------------------------------------------------

def test_growth_capped_when_attackers_hold_the_median():
    """Rejected norms count, so attackers holding the median of a round
    could otherwise set any bound. The cap limits one such round to lam."""
    B_t = 2.0
    prev = NormThreshold(median=B_t / LAM, mad=0.0, B_t=B_t, k=LAM)
    honest = np.full(5, B_t / np.sqrt(1 + MARGIN))
    attackers = np.full(7, 1e6)                      # majority, V3-rejected, huge
    nxt = update_threshold_median_rule(prev, np.concatenate([honest, attackers]), lam=LAM)
    assert nxt.B_t == pytest.approx(LAM * B_t)
    # a run of r such rounds grows the bound by at most lam**r
    th = prev
    for _ in range(4):
        th = update_threshold_median_rule(th, np.concatenate([honest, attackers]), lam=LAM)
    assert th.B_t <= LAM ** 4 * B_t * (1 + 1e-12)


def test_cap_never_binds_with_honest_majority():
    """With honest clients a majority of the counted norms, the median is
    an honest clipped norm read through the sketch (squared-norm error
    below the clip margin), so it stays below B_t: the cap is inactive and
    the rule is exactly lam * median."""
    rng = np.random.default_rng(7)
    for _ in range(2000):
        B_t = float(rng.uniform(0.1, 10.0))
        n = int(rng.integers(1, 30))
        a = int(rng.integers(0, (n + 1) // 2))           # a < n/2
        h = n - a
        clipped = rng.uniform(0.0, 1.0, h) * B_t / np.sqrt(1 + MARGIN)
        honest = clipped * np.sqrt(rng.uniform(0.955, 1.045, h))     # sketch error, as measured
        attackers = rng.uniform(0.0, 1e6, a)
        norms = np.concatenate([honest, attackers])
        prev = NormThreshold(median=B_t / LAM, mad=0.0, B_t=B_t, k=LAM)
        nxt = update_threshold_median_rule(prev, norms, lam=LAM)
        pos = norms[norms > 0]
        assert nxt.B_t == LAM * float(np.median(pos))


def _recorded_bounds():
    """B_t used in each round of every median_clip run in results/bound_fix/."""
    import glob, json, os
    root = os.path.join(os.path.dirname(__file__), "..", "results", "bound_fix")
    seqs = {}
    for f in sorted(glob.glob(os.path.join(root, "t1_clean_10r", "*.json"))
                    + glob.glob(os.path.join(root, "t3_parity_20r", "*.json"))
                    + glob.glob(os.path.join(root, "t2_protocol_and_attacks", "*.json"))):
        d = json.load(open(f))
        rows = d.get("bound_per_round") or d["per_round"]
        seqs[os.path.basename(f)] = [r["B_t_used"] for r in rows if not r.get("aborted")]
    for f in sorted(glob.glob(os.path.join(root, "t4_bound_rule_benchmark", "*.json"))):
        for key, run in json.load(open(f))["runs"].items():
            if key.startswith("median_clip|"):
                seqs[os.path.basename(f) + ":" + key] = [r["B_used"] for r in run["rounds"]
                                                         if r.get("B_used") is not None]
    return seqs


def test_cap_never_bound_in_any_recorded_run():
    """The cap changes B_{t+1} only when lam * median > lam * B_t, i.e. when
    the bound would grow by more than lam in one round. No round of any
    recorded median_clip run (T1, T2, T3, T4: 4 + 4 + 4 + 32 runs) did, so
    every result is exactly what the capped rule computes."""
    seqs = _recorded_bounds()
    assert len(seqs) == 4 + 4 + 4 + 32
    worst = 0.0
    for name, B in seqs.items():
        assert len(B) >= 4, name
        for b0, b1 in zip(B, B[1:]):
            worst = max(worst, b1 / b0)
    assert worst < LAM, worst
    assert worst == pytest.approx(LAM / np.sqrt(1 + MARGIN), rel=2e-3)   # the honest maximum, 1.430
