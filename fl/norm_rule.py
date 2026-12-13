"""The public update-norm anomaly threshold B_t (ARCHITECTURE.md's
check V3 / the R_norm bound that rangeproof.py's bit-decomposition
proof enforces in zero-knowledge). PURE-MATH / TESTABLE HERE: pure
numpy over arbitrary arrays of (sketched) update norms -- no torch, no
real model needed to test the threshold RULE itself.

Why median/MAD, not mean/std: ARCHITECTURE.md's limitations review
(REVIEW.md) flagged that a mean/std-based threshold is itself
poisonable -- a coordinated set of malicious clients submitting
large-norm updates can drag the mean and inflate the std enough to
raise B_t and let themselves pass. Median and MAD (median absolute
deviation) are the standard robust-statistics fix: up to just under
50% of the population can be adversarial before they can meaningfully
shift the median, which is the honest bound given this repo's attacker
model (ARCHITECTURE.md A1: "up to f < n/2 malicious clients, bounded
by the VSS/committee threshold assumptions elsewhere" -- see A2's
loss-delta term for a complementary check this module doesn't replace).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# consistency constant so MAD approximates std under Gaussian noise
# (standard statistics convention: 1.4826 = 1/Phi^{-1}(3/4))
_MAD_TO_STD = 1.4826


@dataclass
class NormThreshold:
    median: float
    mad: float
    B_t: float
    k: float  # the multiplier actually used


def compute_threshold(norms: np.ndarray, k: float = 3.0, min_mad_floor: float = 1e-6) -> NormThreshold:
    """B_t = median(norms) + k * 1.4826 * MAD(norms). `min_mad_floor`
    guards the degenerate all-identical-norms case (MAD=0 would make
    B_t == median exactly, rejecting every nonzero deviation including
    benign ones from quantization noise).
    """
    if len(norms) == 0:
        raise ValueError("cannot compute a threshold from an empty norm array")
    med = float(np.median(norms))
    mad = float(np.median(np.abs(norms - med)))
    mad_scaled = max(mad * _MAD_TO_STD, min_mad_floor)
    B_t = med + k * mad_scaled
    return NormThreshold(median=med, mad=mad_scaled, B_t=B_t, k=k)


def flag_anomalous(norms: np.ndarray, threshold: NormThreshold) -> np.ndarray:
    """Boolean mask, True where a client's update norm exceeds B_t --
    this is the PUBLIC check (anyone can recompute it from the
    published norms / range-proof public outputs), distinct from the
    zero-knowledge range proof itself, which proves "my norm is below
    B_t" without revealing the exact norm.
    """
    return norms > threshold.B_t


def bootstrap_from_server_root(root_set_norms: np.ndarray, k: float = 3.0) -> NormThreshold:
    """Round-0 bootstrap (ROADMAP.md §3.4: server root set is used for
    "B_t bootstrap at round 0, evidence calibration"): compute an
    initial threshold from benign reference norms (computed by the
    server itself on its own root-set data, never seen by clients)
    before any real client submissions exist to calibrate against.
    """
    return compute_threshold(root_set_norms, k=k)


def update_threshold_ema(previous: NormThreshold, new_round_norms: np.ndarray, k: float = 3.0, alpha: float = 0.3) -> NormThreshold:
    """Subsequent rounds: exponential moving average between the
    previous round's (median, mad) and the current round's, so B_t
    adapts as training progresses (update norms shrink as the model
    converges) without being fully re-derived from a single round's
    (possibly adversarial-influenced) submissions.
    """
    current = compute_threshold(new_round_norms, k=k)
    blended_median = alpha * current.median + (1 - alpha) * previous.median
    blended_mad = alpha * current.mad + (1 - alpha) * previous.mad
    B_t = blended_median + k * blended_mad
    return NormThreshold(median=blended_median, mad=blended_mad, B_t=B_t, k=k)


def update_threshold_from_sampled(previous: NormThreshold, accepted_norms: np.ndarray, k: float = 3.0,
                                  alpha: float = 0.3) -> NormThreshold:
    """EMA update of B_t from the accepted norms of SAMPLED submissions only.
    Unsampled clients submit all-zero updates (V6 enforces sampled <=> v != 0),
    so their zero norms carry no information about honest update size; with
    them included, median and MAD collapse to 0 whenever most clients are
    unsampled and B_t shrinks by (1 - alpha) every round (FIX.md 2026-12-08).
    With no sampled norm in a round, B_t is left unchanged."""
    norms = np.asarray(accepted_norms, dtype=np.float64)
    norms = norms[norms > 0]
    if norms.size == 0:
        return previous
    return update_threshold_ema(previous, norms, k=k, alpha=alpha)


def with_sketch_slack(th: NormThreshold, slack: float) -> NormThreshold:
    """The bound V3 enforces is compared with a SKETCHED squared norm, which
    reads up to (1 + eps) of the true one (max |r - 1| = 0.045 at m = 8192
    over all real updates, results/followup/sketch_distortion_and_scale.json).
    Widening B_t by sqrt(1 + slack) keeps an honest client at the bound from
    being rejected by sketch error alone (FIX.md 2026-12-08). The stored
    median/MAD are unchanged, so the EMA keeps tracking the raw statistics."""
    if slack <= 0:
        return th
    # recomputed from median/MAD, so applying it twice does not compound
    return NormThreshold(median=th.median, mad=th.mad, B_t=(th.median + th.k * th.mad) * float(np.sqrt(1.0 + slack)), k=th.k)


# ---------------------------------------------------------------------------
# FIX.md 2026-12-12 (branch bound-fix): the "median_clip" rule.
#
# Why the EMA-of-accepted-norms rule above was replaced. Clean runs on the
# final code (results-clean-corrected-*) showed honest clients rejected
# whenever honest update norms GROW during training (small_resnet): the
# largest honest updates were rejected, the EMA learned only from the
# smaller accepted ones, so B_t lagged further each round -- frozen on
# MNIST (every sampled client rejected from round 2), sliding on FEMNIST
# (33 honest rejections, accuracy 0.32 vs 0.43-0.50).
#
# The replacement follows the established design for norm bounds inside
# secure aggregation (RoFL, IEEE S&P 2023: bound = r x median of client
# update norms, r = 1.5; FLAME, USENIX Security 2022: median over ALL
# updates of the round, rejected ones included):
#   * B_{t+1} = lam * median of the sketched norms of EVERY sampled
#     submission of round t (accepted or rejected; unsampled dummies,
#     norm 0, carry no information and are ignored);
#   * honest clients clip their own update to B_t / sqrt(1 + clip_margin)
#     before committing (fl/client.py), so an honest update is never
#     rejected unless the sketch overestimates its squared norm by more
#     than clip_margin;
#   * no EMA, no MAD: with clipping, a too-low B_t costs some clipping
#     for one round, not rejections, and if most sampled clients are
#     clipped the median sits at B_t and the next bound is lam * B_t,
#     so the bound grows by a factor lam per round until it catches up.
# Manipulation: if a fraction f < 1/2 of the sampled norms are
# adversarial (any values), the median lies within the honest norms'
# [ (1/2 - f)/(1 - f), 1/(2(1 - f)) ] quantile range, so B cannot be
# pushed above lam times the honest 1/(2(1-f)) quantile, round after
# round (tests/test_bound_fix.py::test_minority_attackers_inflation_bounded).
# ---------------------------------------------------------------------------

def median_rule_threshold(norms: np.ndarray, lam: float = 1.5) -> NormThreshold:
    """B = lam * median(norms) over the given (non-empty) norms. The
    NormThreshold's `mad` is 0 and its `k` holds lam, so code that only
    reads `.B_t` and `.median` works unchanged."""
    norms = np.asarray(norms, dtype=np.float64)
    if norms.size == 0:
        raise ValueError("cannot compute a threshold from an empty norm array")
    med = float(np.median(norms))
    return NormThreshold(median=med, mad=0.0, B_t=lam * med, k=lam)


def update_threshold_median_rule(previous: NormThreshold, sampled_norms: np.ndarray, lam: float = 1.5) -> NormThreshold:
    """Next round's bound from THIS round's sampled submissions, accepted
    and rejected alike: B_{t+1} = lam * min(median, B_t). Zero norms
    (unsampled dummies, which V6 forces to be all-zero) are dropped; with
    no sampled norm at all, the previous bound is kept.

    The cap at B_t limits growth to lam per round whoever holds the
    median. While honest clients are a majority of the counted
    submissions it never binds: they clip to B_t / sqrt(1 + clip_margin),
    so the median is below B_t (FIX.md 2026-12-14). Only a round in which
    attackers hold the median -- possible because rejected norms count --
    reaches it, and there it stops the bound from growing without limit."""
    norms = np.asarray(sampled_norms, dtype=np.float64)
    norms = norms[norms > 0]
    if norms.size == 0:
        return previous
    med = min(float(np.median(norms)), float(previous.B_t))
    return NormThreshold(median=med, mad=0.0, B_t=lam * med, k=lam)


def clip_target(B_t: float, clip_margin: float) -> float:
    """The norm an honest client clips its (quantized) update to. The
    client commits to its update before the sketch seed is revealed, so
    it cannot compute its exact sketched norm; the sketch reads the
    squared norm with relative error well under clip_margin (max 0.045
    measured at m = 8192), so clipping to B_t / sqrt(1 + clip_margin)
    keeps the sketched norm below B_t."""
    if clip_margin < 0:
        raise ValueError("clip_margin must be >= 0")
    return float(B_t) / float(np.sqrt(1.0 + clip_margin))
