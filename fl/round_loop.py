"""Shared round-loop orchestration for CASE1 (MNIST) and CASE2
(FEMNIST), extracted into one place specifically so the two notebooks
can't silently drift out of sync -- CASE2_NONIID_FEMNIST.ipynb's own
markdown cell flagged that risk before this function existed, rather
than duplicating the wiring in both notebook generators.

TORCH-DEPENDENT (calls fl.client's local training step) and
EC-DEPENDENT (every crypto primitive it wires together, transitively).
Not run in this sandbox -- validate on Colab, same as every other fl/*
module (see STATUS.md).

This module does NOT reimplement any crypto or training logic; it only
calls fl/client.py, fl/server.py, fl/norm_rule.py and
verifier/audit.py in the order ARCHITECTURE.md's round protocol
specifies (same discipline fl/client.py's own docstring states for
itself) -- the only new risk surface here is ORDERING/WIRING.
"""
from __future__ import annotations
from dataclasses import dataclass

import os
import time

import numpy as np

from crypto.secagg import (
    derive_pairwise_secret_via_x25519, new_self_mask_secret, pairwise_round_seed,
    ShareReleasePolicy, aggregate_masked, unmask_aggregate,
)
from crypto.sketch import seed_commitment, int_sketch_norm
from fl import profiling as _prof
from verifier.audit import independent_v5_check

from crypto.sketch import TorchSketchProjector

from .client import (
    ClientKeys, ClientRoundContext, round_step_phase1, round_step_phase2, quantize, center_mod_p_mask, local_train_delta,
    share_self_mask_secret, share_blinding_self_mask_secret, bound_in_update_units,
)
from .server import run_round, apply_update, UnmaskingMaterial
from .vector_store import (
    RoundVectorStore, DEFAULT_BUDGET_BYTES, DEFAULT_SKETCH_BATCH_BYTES, suggested_batch_size,
)
from .norm_rule import (bootstrap_from_server_root, update_threshold_ema, update_threshold_from_sampled, with_sketch_slack,
                        median_rule_threshold, update_threshold_median_rule, clip_target)
from .suspect_tracker import SuspectTracker
from .models import flatten_state_dict, unflatten_to_state_dict
from .eval_hook import EVAL_FAILED, run_eval_fn_safely
from .bulletin import escrow_bound_from_reasons
from .trace_wiring import EpochEvidenceState


def release_gpu_memory() -> None:
    """Free cached-but-idle GPU memory and run a GC pass.

    Call this between models/rounds in a long-lived notebook kernel --
    PyTorch's caching allocator holds onto freed tensors' memory for
    reuse rather than returning it to the driver, so running several
    models back-to-back in the same process (e.g. mobilenet_v2 then
    resnet50 in one smoke-test loop, or CASE1 then CASE2 in the same
    session) can accumulate enough cached-but-unused memory to starve
    a later, larger allocation even though nothing from the earlier
    model is actually still needed. `torch.cuda.empty_cache()` doesn't
    reduce PyTorch's memory *usage*, only returns what's unused back to
    the driver for other allocations (including this process's own
    next ones) to claim -- it does not fix memory truly still held by
    live references (e.g. a model or optimizer object still in scope).

    Safe to call with no GPU / no torch installed (no-op then); this
    is a cleanup hygiene helper, not a leak detector -- it won't help
    if the memory is still referenced somewhere (del the model/results
    dict entry first if that's the actual intent).
    """
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def build_x25519_keys(n_clients: int):
    """One long-term X25519 keypair per client, for secure-aggregation's
    pairwise masking -- a DIFFERENT curve from the ristretto255 signing
    keys (see crypto/secagg.py's own note on this). Long-term: computed
    once, reused across every round, unlike the per-round masking nonce
    rho_t.
    """
    import nacl.public

    sks = [nacl.public.PrivateKey.generate() for _ in range(n_clients)]
    pks = [sk.public_key for sk in sks]
    return sks, pks


def precompute_pairwise_secrets(x25519_sks: list, x25519_pks: list) -> dict:
    """{client_idx: {other_idx: shared_secret_bytes}} for every ordered
    pair of the n_clients -- computed ONCE up front (O(n^2) ECDH calls,
    cheap: n=50 is 2450 scalarmults, milliseconds total), since the
    secret itself doesn't change round to round -- only the per-round
    nonce rho_t does, inside secagg.py's pairwise_mask.
    """
    n = len(x25519_sks)
    out = {}
    for i in range(n):
        out[i] = {
            j: derive_pairwise_secret_via_x25519(x25519_sks[i], x25519_pks[j])
            for j in range(n) if j != i
        }
    return out


def _counts_toward_bound(reasons) -> bool:
    """FIX.md 2026-12-12b: a submission's sketched norm enters the
    median_clip bound only if it was accepted (reasons empty/None) or
    rejected by V3 alone. Any other rejection (V1 signature, V2 double
    submission, V4 consistency/VRF, V6 sampling) means the norm is not
    that of a proven-sampled ring member."""
    if not reasons:
        return True
    return all(str(r).startswith("V3") for r in reasons)


@dataclass
class _RootSubset:
    """A plain images+labels training set: all local_train_delta reads."""
    images: object
    labels: object


def bootstrap_norms_from_server_root(model, root_data, CFG, n_samples: int = 10, subset_size: int = 950,
                                     seed: int = 0, verbose: bool = True) -> np.ndarray:
    """Round-0 B_t bootstrap and calibration norms from REAL updates
    (ARCHITECTURE.md ROADMAP §3.4: "server computes norms on its own
    root-set data"). The server trains `n_samples` copies of the
    initial model, each on `subset_size` images drawn from its own
    root set, with the clients' local-training settings, and returns
    the L2 norms of the quantized updates -- the units of B_t.
    Replaces bootstrap_norms_from_model_dim's synthetic deltas, which
    put B_0 at ~736 in float-norm units, orders of magnitude above real
    tiny_cnn updates, so an attacker at 0.95 B_t passed V3 with an
    update that destroyed the model (FIX.md 2026-12-08). The model's
    weights are restored afterwards."""
    from .models import flatten_state_dict, unflatten_to_state_dict
    import torch
    lt = CFG["local_training"]
    qbits = CFG["protocol"]["quant_bits"]
    w0, shapes = flatten_state_dict(model)
    rng = np.random.default_rng(seed)
    n_root = int(root_data.labels.shape[0])
    norms = []
    try:
        for s_i in range(n_samples):
            idx = torch.as_tensor(rng.choice(n_root, size=min(subset_size, n_root), replace=False))
            # FIX.md 2026-12-12: not type(root_data)(...) -- FEMNIST's dataset type also
            # requires writer_ids, which training never reads (local_train_delta uses only
            # .images and .labels); that crashed the FEMNIST clean runs at this line.
            sub = _RootSubset(images=root_data.images[idx], labels=root_data.labels[idx])
            delta = local_train_delta(model, w0, sub, lt["lr"], lt["local_epochs"], lt["batch_size"],
                                      momentum=lt.get("momentum", 0.0), seed=seed + s_i)
            q = center_mod_p_mask(quantize(delta, bits=qbits)).astype(np.float64)
            norms.append(float(np.linalg.norm(q)))
    finally:
        model.load_state_dict(unflatten_to_state_dict(w0, shapes))
    norms = np.array(norms)
    if verbose:
        print(f"bootstrap_norms_from_server_root: {n_samples} real updates of {subset_size} root images; "
              f"quantized norms median {np.median(norms):.0f} (float {np.median(norms) / 2 ** qbits:.4f})")
    return norms


def bootstrap_norms_from_model_dim(
    model_dim: int,
    sketch_dim: int,
    sketch_seed: bytes,
    quant_bits: int = 16,
    n_samples: int = 10,
    delta_scale: float = 5.0,
    rng: np.random.Generator = None,
    verbose: bool = True,
    sketch_batch_budget_bytes: int = DEFAULT_SKETCH_BATCH_BYTES,
) -> np.ndarray:
    """Round-0 B_t bootstrap, STAND-IN for ARCHITECTURE.md ROADMAP
    §3.4's real design ("server computes norms on its OWN root-set
    data") -- still a placeholder (no real root-set data exists
    here), but one that is at least dimensionally and scale-
    consistent with what real client sketches will actually produce,
    unlike the previous `N(5.0, 0.5)` magic-constant placeholder.

    That old placeholder caused a real, confusing failure caught live
    on Colab: once the two actual V3 wiring bugs were fixed (server.py
    checking the wrong commitment; client.py sketching the
    mask/mod-wrapped vector instead of the centered signed delta),
    every client STILL got rejected as "V3_norm_bound_exceeded" --
    this time because the hardcoded root_norms (~5) were simply the
    wrong order of magnitude for a quantized-and-sketched delta
    (which, at quant_bits=16, lands in the thousands-to-hundreds-of-
    thousands range even for small models), not because of a bug.

    This function closes that gap by running the SAME quantize ->
    center -> sketch pipeline fl/client.py's round_step_phase2 uses,
    over `n_samples` synthetic deltas drawn at scale `delta_scale`,
    so the resulting norms are in the right ballpark for
    `bootstrap_from_server_root` to derive a usable B_t from -- still
    not real root-set data, so still flagged in STATUS.md as a
    placeholder, just no longer a mis-scaled one.

    `delta_scale`'s default was RAISED from an initial 0.1 (the
    "typical gradient magnitude" `quantize()`'s own docstring cites,
    ~1e-2 to 1) to 5.0 after live Colab testing against the tiny
    debug model found the REAL achieved norm (~14.5M) was ~24x
    larger than what 0.1 predicted (~601K) -- plausibly because
    CASE1's MNIST pixels aren't normalized to [0,1] (raw 0-255
    values feeding a single linear layer produce much larger
    gradients than the 0.1 guess assumed). 5.0 gives a comfortable
    ~2x safety margin above that one observed data point, but it is
    still just an empirically-nudged guess, not a principled bound --
    if a different model/dataset/lr combination produces a real norm
    bigger than this bootstrap's B_t, round 0 will abort again with
    the same "V3_norm_bound_exceeded" message, now showing the actual
    numbers (see fl/server.py's verify_submission diagnostics) so the
    gap is immediately visible rather than requiring another guess.

    *** `n_samples` COST SCALES WITH `model_dim`, SAME AS EVERY OTHER
    SKETCH CALL -- caught live on Colab the first time this was run
    against a REAL model (mobilenet_v2, model_dim~2.24M) ***. Each
    sample calls `sketch.project()` over the full `model_dim`, the
    exact same O(m*d) cost `sketch.py`'s own PERFORMANCE NOTE already
    flags (~20s at d=500K on CPU). At the tiny debug model's d=7850
    this was negligible regardless of n_samples; at mobilenet_v2's
    real d~2.24M, one sample alone extrapolates to ~90s, so the
    original default (n_samples=50) meant calling this function once
    cost ~75 MINUTES, with nothing printed while it ran, before the
    round loop's own (comparatively modest) per-round sketch cost
    even started -- indistinguishable from a hang. Default lowered to
    10 (~15 min at mobilenet_v2 scale, still real but no longer
    absurd) -- callers working with a real, large model should pass
    an even smaller n_samples explicitly (3-5 is plenty for a rough
    median/MAD estimate; this is a placeholder bootstrap, not a
    precision statistic, and update_threshold_ema corrects B_t with
    REAL observed norms from round 1 onward regardless). Rule of
    thumb: budget n_samples * 20*(model_dim/500_000) seconds before
    calling this against anything bigger than a few hundred thousand
    parameters.
    """
    rng = rng or np.random.default_rng()
    sketch = TorchSketchProjector(seed=sketch_seed, m=sketch_dim, d=model_dim)
    norms = np.empty(n_samples)
    if verbose:
        # Rough estimate only, now using TorchSketchProjector (STATUS.md
        # TODO #3) instead of the NumPy reference this estimate was
        # originally calibrated against -- GPU timing is expected to beat
        # this estimate substantially; it's printed as an upper bound, not
        # a tight prediction, since actual speedup depends on the
        # available device (see TorchSketchProjector.device).
        est_per_sample = 20.0 * (model_dim / 500_000)
        print(f"bootstrap_norms_from_model_dim: {n_samples} samples at model_dim={model_dim}, "
              f"device={sketch.device} (NumPy-CPU upper-bound estimate ~{est_per_sample:.1f}s/sample, "
              f"~{est_per_sample * n_samples / 60:.1f} min total -- should be much faster on GPU)")
    # FIX.md F4/F5: every sample uses the SAME sketch_seed, so the sign
    # chunks are identical across samples -- generating them once per
    # batch instead of once per sample is the same saving F4 found in
    # phase 2, and this loop was costing 33 s/sample at ResNet-50
    # (330 s before round 0 even started). Batched in groups sized from
    # a byte budget, not all n_samples at once, so peak stays bounded
    # the same way phase 2's does.
    batch = suggested_batch_size(model_dim, sketch_batch_budget_bytes)
    done = 0
    while done < n_samples:
        group = min(batch, n_samples - done)
        t0 = time.time() if verbose else None
        stack = np.empty((group, model_dim), dtype=np.float32)
        for row in range(group):
            delta = rng.normal(0.0, delta_scale, size=model_dim)
            stack[row] = center_mod_p_mask(quantize(delta, bits=quant_bits))
            del delta
        for row, y in enumerate(sketch.project_batch(stack)):
            norms[done + row] = np.linalg.norm(y)
        del stack
        if verbose:
            print(f"  samples {done+1}-{done+group}/{n_samples} done "
                  f"({time.time()-t0:.1f}s for {group} in one pass)")
        done += group
    return norms


def round_completed(history: list, t_round: int) -> bool:
    """True only if round `t_round` actually finished, i.e. its history entry
    (normal or aborted) was appended. Added 2026-12-04: the checkpoint is
    written in a `finally`, which also runs when a round is interrupted by an
    exception (e.g. a Kaggle session shutting down mid-round). Before this
    check, such a round was still checkpointed as done, so the next resume
    silently skipped it -- found in 3 seed-3 runs whose history stopped at
    round 17/18 while the checkpoint said round 19."""
    return bool(history) and history[-1].get("round") == t_round


def resume_start_round(resume_from: dict) -> int:
    """Round to continue at after loading a checkpoint: one past the last
    round recorded in history, never past it (2026-12-04, see
    round_completed). For checkpoints written by the fixed loop this equals
    resume_from["round"] + 1."""
    history = resume_from.get("history") or []
    last_recorded = history[-1]["round"] if history else -1
    return min(resume_from["round"], last_recorded) + 1


def save_checkpoint(path: str, round_idx: int, w_t, threshold, history: list, suspect_tracker: SuspectTracker, revocations=None) -> None:
    """2026-11-15, scaling to multi-hour free-tier Colab runs: persist
    everything `run_training_loop` needs to resume after round
    `round_idx` -- the flat model weights, the norm-rule threshold
    state (`B_t`/EMA), the round-by-round history log, and the
    SuspectTracker's accumulated ban/quarantine state. Written with
    torch.save because `w_t` is a torch tensor (see
    models.flatten_state_dict) and torch.save pickles arbitrary
    picklable Python objects (the dataclasses here) alongside tensors
    fine, in one file -- no reason to hand-roll a second serialization
    format for the rest of the dict.

    `suspect_tracker` is a plain dataclass of dicts/sets/ints (no open
    file handles, no torch state of its own), confirmed pickle-safe by
    inspection before this was written.

    Written to a `.tmp` path first and then renamed over the real path,
    so a disconnect/crash DURING the save can never leave a half-written,
    unreadable checkpoint behind -- the previous round's checkpoint (or
    none) survives until this one fully lands.
    """
    import torch
    tmp_path = path + ".tmp"
    torch.save({
        "round": round_idx,
        "w_t": w_t,
        "threshold": threshold,
        "history": history,
        "suspect_tracker": suspect_tracker,
        "revocations": revocations,   # public data only (initial ring, openings); None when revocation is off
    }, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str) -> dict:
    """Loads what save_checkpoint() wrote: a dict with keys
    {"round", "w_t", "threshold", "history", "suspect_tracker"}. Pass
    this dict straight through as `run_training_loop`'s `resume_from`
    argument to continue an interrupted run at the round after
    `round`, with `w_t`/`threshold`/`history`/`suspect_tracker` all
    restored to exactly where the interrupted run left them.

    GPU fix (2026-11-16): `map_location="cpu"` -- without it, a
    checkpoint saved while `w_t` lived on CUDA fails to load at all on
    a machine with no GPU (or crashes resuming onto a different CUDA
    device index after a disconnect/reconnect gives a fresh Colab
    instance). `run_training_loop`'s resume block below moves `w_t`
    onto the live model's actual device right after this call, so
    landing it on CPU here first is always safe and never loses the
    GPU placement for the rest of the run.
    """
    import torch
    return torch.load(path, weights_only=False, map_location="cpu")


def _compare_round_outcomes(a, b) -> dict:
    """Field-by-field comparison of two RoundOutcomes for the same round
    (transported vs direct). Every field the protocol's decision or output
    depends on must match for `identical` to be True."""
    def _eq_arr(x, y):
        if x is None or y is None:
            return x is None and y is None
        return bool(np.array_equal(np.asarray(x), np.asarray(y)))
    out = {
        "accepted_same": sorted(a.accepted_client_indices) == sorted(b.accepted_client_indices),
        "aborted_same": bool(a.aborted) == bool(b.aborted),
        "rejected_same": ({k: sorted(v) for k, v in a.rejected_reasons.items()}
                          == {k: sorted(v) for k, v in b.rejected_reasons.items()}),
        "f7e_same": a.aggregate_sketch_check_passed == b.aggregate_sketch_check_passed,
        "aggregate_same": _eq_arr(a.aggregate_quantized, b.aggregate_quantized),
        "v5_opening_same": (a.published_sum_value == b.published_sum_value),
    }
    out["identical"] = all(out.values())
    return out


def _send_through_mixnet(eligible, phase1_by_client, phase2_by_client, store, cell_size, rng):
    """FIX.md 2026-12-05: carry one round's submissions across the 3-hop
    onion cascade and hand the server only what comes out the far end.

    Three batches cross the cascade: phase-1 payloads (public submission
    fields + the masked update vector), phase-2 payloads (proofs, tagged
    with the c_k they bind to), and the blinding reveal (c_k, r_k) used by
    V5. The server pairs the three by c_k -- a public value, not an
    identity.

    The returned submissions are keyed by sender index ONLY because the
    simulated unmasking round and the evaluation labels need it: that map
    is built from the CLIENTS' side of the hand-off (which commitment each
    client produced), never from anything the cascade delivers. Every
    object the server verifies is the transported copy.
    """
    import pickle
    from .anon_transport import (MixCascade, TransportStats, public_phase1_bytes,
                                 public_phase2_bytes, safe_loads, send_batch)

    sender_of = {phase1_by_client[i].commitment_point.b: i for i in eligible}   # harness-only

    cascade = MixCascade.fresh(cell_size=cell_size)
    msgs1, st1 = send_batch([public_phase1_bytes(phase1_by_client[i], store.get(("x", i))) for i in eligible],
                            cascade, rng)
    cascade = MixCascade.fresh(cell_size=cell_size)          # fresh path per batch
    msgs2, st2 = send_batch([pickle.dumps((phase1_by_client[i].commitment_point.b,
                                           public_phase2_bytes(phase2_by_client[i])))
                             for i in eligible], cascade, rng)
    cascade = MixCascade.fresh(cell_size=cell_size)
    msgs3, st3 = send_batch([pickle.dumps((phase1_by_client[i].commitment_point.b,
                                           phase1_by_client[i]._secret_blinding))
                             for i in eligible], cascade, rng)

    p1_by_c, masked_by_c = {}, {}
    for m in msgs1:
        pub, masked = safe_loads(m)
        p1_by_c[pub.commitment_point.b] = pub
        masked_by_c[pub.commitment_point.b] = masked
    p2_by_c = {}
    for m in msgs2:
        c, p2 = safe_loads(m)
        p2_by_c[c] = safe_loads(p2)
    for m in msgs3:
        c, r = safe_loads(m)
        p1_by_c[c]._secret_blinding = r      # the post-acceptance reveal V5 consumes
    if set(p1_by_c) != set(sender_of) or set(p2_by_c) != set(sender_of):
        raise RuntimeError("mixnet delivered a different set of commitments than the clients sent")

    submissions = [(sender_of[c], p1_by_c[c]) for c in p1_by_c]      # delivery order, not client order
    phase2_transported = {sender_of[c]: p2_by_c[c] for c in p2_by_c}
    masked_transported = {sender_of[c]: masked_by_c[c] for c in masked_by_c}
    stats = TransportStats(
        payload_bytes_max=st1.payload_bytes_max + st2.payload_bytes_max + st3.payload_bytes_max,
        fragments_per_client=st1.fragments_per_client + st2.fragments_per_client + st3.fragments_per_client,
        cells_total=st1.cells_total + st2.cells_total + st3.cells_total,
        wire_bytes_per_client=st1.wire_bytes_per_client + st2.wire_bytes_per_client + st3.wire_bytes_per_client,
        seconds=st1.seconds + st2.seconds + st3.seconds,
    )
    return submissions, phase2_transported, masked_transported, stats


def run_training_loop(
    model,
    model_dim: int,
    client_datasets: list,       # indexed by client_idx, each with .images/.labels
    ring: list,                  # list[Point], published ring (len n_clients)
    client_sks: list,            # list[Scalar], one per client, matching `ring`
    pairwise_secrets: dict,      # from precompute_pairwise_secrets
    pk_trace,                    # Point, the committee's PK_trace
    server_root_norms: np.ndarray,
    CFG: dict,
    rounds: int = None,
    lr: float = None,
    epochs: int = None,
    batch_size: int = None,
    momentum: float = None,
    verbose: bool = True,
    secagg_share_threshold: int = None,
    vector_budget_bytes: int = DEFAULT_BUDGET_BYTES,
    sketch_batch_budget_bytes: int = DEFAULT_SKETCH_BATCH_BYTES,
    spill_dir: str = None,
    suspect_tracker: "SuspectTracker" = None,  # FIX.md F7f: what happens to a suspect group. None -> fresh tracker (no history from a previous call to this function). Pass the SAME instance across multiple run_training_loop calls to keep ban/quarantine state across them.
    cheater_client_idx: "int | list[int] | set[int] | None" = None,  # ATTACK SIMULATION ONLY (FIX.md F7e/F7f Colab gate) -- see round_step_phase2's _cheat_zero_sketch docstring. Never set this for a real round. None -> no cheater, the honest default. FIX.md 2026-11-16: generalized from a single int to also accept a list/set of indices, for a malicious-FRACTION run (e.g. 7 of 50 clients) rather than one lone cheater -- a bare int still works exactly as before (every existing call site, F11's gate included, is unaffected), it's just normalized to a one-element set internally. Every named index gets the SAME cheater_force_delta (see below) and the SAME _cheat_zero_sketch treatment; there is currently no way to give different indices different attacks in one call -- for that, call this function with disjoint index sets across SEPARATE attack-type notebooks/cells, not by composing it here.
    cheater_force_delta: "np.ndarray | None" = None,  # ATTACK SIMULATION ONLY (FIX.md F10's follow-up, attacks/a1_scaling.py run through a real round). Only takes effect when cheater_client_idx is also set -- EVERY index named by cheater_client_idx gets round_step_phase1's _force_delta=cheater_force_delta instead of its real (trained-or-zero) delta, so a crafted model-replacement-scale update goes through the REAL masking/sketching/range-proof pipeline alongside genuinely honest clients in the same round, rather than a hand-built submission tested in isolation. None -> no override (default; also a no-op if cheater_client_idx is None). Mutually exclusive with `cheater_delta_transform` (asserted below) -- set at most one.
    cheater_delta_transform: "Callable[[np.ndarray, float], np.ndarray] | None" = None,  # ATTACK SIMULATION ONLY (2026-11-20, alongside the baseline-attack craft functions in attacks/baseline_norm_attacks.py). For an attack that needs this round's REAL trained delta and/or this round's active norm bound rather than a hand-picked replacement (sign-flip, noise injection, scale-to-threshold, low-and-slow evidence evasion) -- unlike cheater_force_delta, which replaces Step 1's output outright. Called as `cheater_delta_transform(real_delta, bound_in_update_units(threshold.B_t, ctx.quant_bits))` (FIX.md 2026-12-07: B_t is a norm of the QUANTIZED update; the float delta must be crafted against B_t / 2**quant_bits) for every index named by cheater_client_idx, where `real_delta` is that client's actual Step-1 output (trained, or zero if not VRF-sampled this round) and `threshold.B_t` is THIS round's active R_norm bound (as it stood before this round's own update, same timing `fl/trace_wiring.py`'s per-round evidence uses) -- plumbed down to `round_step_phase1`'s `_delta_transform` as a single-argument closure over `threshold.B_t`, so `fl/client.py` itself never needs to know what B_t means. None -> no transform (default; also a no-op if cheater_client_idx is None). Mutually exclusive with `cheater_force_delta` (asserted below) -- set at most one.
    revocations: "RevocationRegister | None" = None,  # FIX.md 2026-12-30: fl/revocation.py register. Given -> every round signs and verifies over revocations.ring_for_round(t), so a key opened in round r is out from round r+1 on: honest clients drop it from the ring, the pairwise masks and the share holders. The caller's on_pseudonym_flagged posts the committee's openings to it. None -> the ring never changes.
    attack_schedule: "Callable[[int, int, bool], object] | None" = None,  # ATTACK SIMULATION ONLY: (round, client, revoked) -> None (behave honestly this round), an np.ndarray (send this update) or a callable (delta, B_t in update units) -> delta. For the clients in cheater_client_idx; exclusive with cheater_force_delta / cheater_delta_transform. With `revocations`, a revoked attacker keeps submitting: even-indexed ones sign over the last ring that contained their key, odd-indexed ones over the current ring from a position that is not theirs.
    eval_fn: "callable | None" = None,  # FIX.md F21 (2026-11-17): optional (round_idx, w_t) -> dict|float callback, called once per successfully-completed round, right after this round's w_t is applied -- result stored under history[-1]["eval"]. Lets a caller get an accuracy-vs-round curve (the standard convergence-curve benchmark expected of an FL paper) without this module importing torch/eval logic itself: the caller's notebook already has evaluate_accuracy + model_shapes + the test set, so it closes over those and passes a thin wrapper. None -> no eval, no extra cost, existing callers (tests, attack notebooks that don't pass this) are unaffected. An exception from eval_fn is caught and logged, never allowed to abort training -- an eval bug must not cost a round of already-paid-for GPU + crypto work.
    f7f_share_threshold: int = 4,  # FIX.md F7f (2026-11-15): a SEPARATE, low Shamir threshold for F7f's subgroup reconstruction during bisection -- NEVER the main secagg_share_threshold. The main threshold (default (2n/3)+1, a super-majority chosen for the WHOLE round's dropout/collusion resistance) is almost always bigger than any bisection-floor-sized subgroup, so reusing it for F7f made every leaf group unverifiable and therefore automatically "suspect" regardless of guilt (Gate E caught this: an innocent client got banned, the real cheater never did). This threshold governs a SECOND, independent Shamir sharing of each client's secrets, used ONLY during F7f's subgroup checks -- the main round's security is untouched by this value.
    anon_transport: bool = False,  # FIX.md 2026-12-05 (mixnet in the round): True -> every phase-1 payload, phase-2 payload and post-acceptance blinding reveal crosses a fresh 3-hop onion mix cascade (fl/anon_transport.py) and the server verifies the copies that come out the far end, unordered and unlabeled. False -> previous in-process hand-off (default, unchanged behaviour).
    mix_cell_size: int = 4096,     # onion cell size in bytes when anon_transport=True (configs: mixnet.cell_size_bytes)
    anon_transport_check_equivalence: bool = False,  # 2026-12-05, EVALUATION ONLY: with anon_transport=True, also verify the SAME round's untransported submissions and record in history[-1]["transport_equivalence"] whether both give the same accepted set, abort decision, F7e verdict, unmasked aggregate and V5 opening. Doubles verification cost; never needed in a real deployment.
    checkpoint_path: str = None,  # 2026-11-15, scaling to real multi-hour Colab free-tier runs: if given, save {w_t, threshold, history, suspect_tracker, round} to this path after EVERY round -- a run that spans hours on a free-tier runtime that can disconnect at any time otherwise loses everything on a disconnect. None -> no checkpointing (matches every prior call site's behavior exactly).
    resume_from: dict = None,  # output of load_checkpoint(checkpoint_path) from an earlier, interrupted call. Restores w_t/threshold/history/suspect_tracker and resumes at the round AFTER the checkpointed one, instead of starting over at round 0. None -> fresh start (default, matches every prior call site).
    on_checkpoint_saved: "Callable[[str, int], None] | None" = None,  # 2026-11-16: fires right after save_checkpoint() writes checkpoint_path for a round, with (checkpoint_path, round_idx). Deliberately generic -- this library has no opinion on WHERE durability comes from (Drive, git, S3, nothing); a caller wires up its own persistence (e.g. a notebook's git-commit-and-push helper, for a Colab session where Drive isn't mounted) without this module importing subprocess/git at all. A no-op if checkpoint_path is None (nothing was saved to call back about). Exceptions raised here are NOT caught -- a persistence failure should be visible, not swallowed; the checkpoint itself is already safely on local disk by the time this fires, so a raised exception here costs you a retry next round, not the checkpoint.
    evidence_alpha: float = 0.05,  # 2026-11-19: §6.1 evidence accumulation (fl/trace_wiring.py::EpochEvidenceState), wired into the real per-round loop below. This is the certified Pr[open | honest] bound theta is calibrated to -- see fl/evidence.py::calibrate_theta_from_norms. The real pipeline only ever computes evidence from the ONE cryptographically-verified term (norm_q/B_t, via fl/evidence.py::norm_only_evidence) -- cos_dist and loss_delta both need the raw q_k vector, which the server never sees under the norm-bound ZK proof (see norm_only_evidence's docstring for the full reasoning); this is a deliberate, honest reduction of the full §6.1 formula, not a missing feature.
    evidence_n_permutations: int = 2000,  # passed straight through to calibrate_theta_from_norms; see its docstring.
    evidence_rng: "np.random.Generator | None" = None,  # passed straight through to calibrate_theta_from_norms (None -> a fresh default_rng each call, matching every other calibration call site in this project).
    evidence_board: "object | None" = None,  # FIX.md 2026-12-14c: fl/bulletin.py::EvidenceBoard. If given, every round posts each verified submission's (P_e, v, escrow, escrow_bound) and the round's B_t -- the public data key holders use (fl/trace.py::holder_check_request) to check an opening request before decrypting. None -> nothing posted (earlier runs).
    on_pseudonym_flagged: "Callable[[bytes, int, float, object, int, object], None] | None" = None,  # fires once, the FIRST round a pseudonym's accumulated evidence crosses theta this epoch, with (pseudonym_bytes, t_round, evidence_total, escrow_ciphertext, epoch, calibration_certificate). pseudonym_bytes is clsag.py's real P_k^e epoch pseudonym (phase1_by_client[i].key_image_epoch.b); escrow_ciphertext is THAT round's phase1_by_client[i].escrow_ciphertext (tau_k) for the flagged client -- any round within the epoch decrypts to the same real pk_k, since the epoch pseudonym (and therefore the accusation) is the same client across the whole epoch, so the round the flag fires on is as good as any other; calibration_certificate is fl/trace_wiring.py's EpochEvidenceState.certificate (an fl.evidence.CalibrationCertificate), needed to build fl/trace.py's OpeningRequest. This function deliberately does NOT call fl/trace.py's run_opening_protocol itself (the committee's secret key-holder shares live only in notebook scope, never passed in here; see fl/trace_wiring.py's module docstring for why). A caller that has the real committee (e.g. the notebook that built it via crypto/dkg.py's finalize()) wires this callback to actually open the identity and call revoke(); None -> evidence is still accumulated and recorded in `history`, just nothing acts on a crossing. Exceptions raised here are NOT caught, same convention as on_checkpoint_saved.
):
    """Runs ARCHITECTURE.md §4's round protocol for `rounds` rounds over
    one model: VRF self-sampling -> local train -> DP noise -> quantize
    -> double-mask -> commit -> escrow -> ring-sign (phase 1); sketch ->
    range proof -> R_cons identity binding (phase 2, after the server
    "reveals" the sketch seed); V1-V5 verification + k_min gate +
    aggregation (fl/server.py); an INDEPENDENT V5 re-check
    (verifier/audit.py, deliberately not reusing fl/server.py's own
    computation -- see that module's docstring); apply_update; and a
    robust median/MAD norm threshold that adapts round to round via
    EMA (fl/norm_rule.py).

    Returns (final_w_t, history), history a list of one dict per round
    (round index, aborted/accepted counts, V5 pass/fail, the resulting
    B_t) -- enough to plot convergence and audit-pass-rate afterward
    without re-deriving it from scratch. Also accumulates §6.1 evidence
    per epoch pseudonym (fl/trace_wiring.py::EpochEvidenceState) and
    records which pseudonyms newly crossed the calibrated theta each
    round (history[-1]["evidence_newly_flagged"], etc.) -- see
    on_pseudonym_flagged below for how a caller with the real
    committee (built via crypto/dkg.py, as every run notebook already
    does for escrow) turns a crossing into an actual §6.2 identity
    opening.

    *** PERFORMANCE NOTE -- READ BEFORE LAUNCHING A FULL RUN ***
    This function now calls `crypto/sketch.py`'s `TorchSketchProjector`
    (STATUS.md TODO #3's GPU/torch reimplementation, done but WRITTEN,
    NOT YET COLAB-RUN as of 2026-11-11), not the NumPy
    `SketchProjector` reference (~16 min/client/round extrapolated to
    ResNet-50's real d~23.5M, which would make a full 45-round x
    50-client run take DAYS). Validate `TorchSketchProjector` on Colab
    (`tests/test_sketch_gpu.py`) before trusting this performance note
    is actually resolved -- it is expected to be dramatically faster,
    but "expected" is not the same as "confirmed", and this function
    is still for validating PROTOCOL WIRING with a small `rounds` /
    handful of clients first, not yet confirmed safe for the real
    MVP-scale sweep until that Colab run happens.

    *** ONE REMAINING HONEST PLACEHOLDER: `server_root_norms` ***
    The caller is expected to pass real norms computed from the
    server's own root-set data (ROADMAP.md §3.4: "server root set is
    used for B_t bootstrap at round 0"). Computing those properly means
    running several pseudo-client local-train + sketch passes over
    server-root subsamples BEFORE round 0 -- itself bounded by the same
    sketch performance wall above, so it is not done inside this
    function. If the caller passes synthetic/placeholder norms instead,
    that is a real, flagged simplification affecting only round 0's
    starting B_t (every subsequent round's B_t is the real EMA-updated
    value from real accepted submissions' real sketch norms) -- not a
    fabricated result for the round loop itself. Use
    `bootstrap_norms_from_model_dim` (above) rather than an arbitrary
    constant for this: a placeholder that isn't dimensionally/scale-
    consistent with the real quantize->sketch pipeline will size B_t
    (and therefore `n_bits`) wrong for round 0 regardless of how
    correct the rest of the wiring is -- this is exactly what caused
    "V3_norm_bound_exceeded" for every client even after the two real
    V3 bugs (wrong commitment in server.py; mask/mod-wrapped sketch
    input in client.py) were fixed.
    """
    n_clients = len(client_datasets)
    rounds = rounds if rounds is not None else CFG["mvp_scope"]["rounds_per_run"]
    # FIX.md 2026-11-16: normalize cheater_client_idx to a set once, here,
    # so every use below is a membership test regardless of whether the
    # caller passed a bare int (every existing call site) or a list/set
    # (new: a malicious-FRACTION run with several cheaters at once).
    if cheater_client_idx is None:
        _cheater_indices = set()
    elif isinstance(cheater_client_idx, int):
        _cheater_indices = {cheater_client_idx}
    else:
        _cheater_indices = set(cheater_client_idx)
    assert cheater_force_delta is None or cheater_delta_transform is None, (
        "cheater_force_delta and cheater_delta_transform are mutually exclusive -- "
        "pass at most one (see either parameter's docstring above)."
    )
    assert attack_schedule is None or (cheater_force_delta is None and cheater_delta_transform is None), (
        "attack_schedule is mutually exclusive with cheater_force_delta and cheater_delta_transform.")
    if revocations is not None and [p.b for p in revocations.base_ring] != [p.b for p in ring]:
        raise ValueError("revocations.base_ring must be this run's published ring")
    if suspect_tracker is None:
        suspect_tracker = SuspectTracker()
    # FIX.md F6: local-training hyperparameters now come from CFG's
    # local_training section by default (gold-standard FedAvg: multiple
    # local epochs, each a real mini-batch pass, not one full-batch step
    # repeated `epochs` times) -- explicit args here are an override,
    # e.g. for a smoke test or ablation, not the normal path.
    lt_cfg = CFG.get("local_training", {})
    lr = lr if lr is not None else lt_cfg.get("lr", 0.01)
    epochs = epochs if epochs is not None else lt_cfg.get("local_epochs", 5)
    batch_size = batch_size if batch_size is not None else lt_cfg.get("batch_size", 20)
    momentum = momentum if momentum is not None else lt_cfg.get("momentum", 0.0)
    sampling_rate = CFG["protocol"]["sampling_rate"]
    sigma_dp = CFG["dp"]["sigma"]
    sketch_m = CFG["sketch"]["m"]
    epoch_rounds = CFG["protocol"]["epoch_rounds"]
    k = CFG["norm_rule"]["k"]
    ema_alpha = CFG["norm_rule"]["ema_alpha"]

    # Self-mask secrets are t-of-n Shamir-shared among the clients. Default
    # t = floor(2n/3)+1 (Bonawitz et al.'s honest-majority-of-survivors
    # setting): fewer than t accepted clients means the round cannot be
    # unmasked and aborts, independently of the k_min privacy floor.
    share_t = secagg_share_threshold if secagg_share_threshold is not None else (2 * n_clients) // 3 + 1

    w_t, model_shapes = flatten_state_dict(model)
    sketch_slack = CFG["norm_rule"].get("sketch_slack", 0.0)
    # FIX.md 2026-12-12: "median_clip" (default in configs/mvp_3day.yaml) is
    # the rule the paper describes; "ema_mad" reproduces the earlier runs.
    bound_rule = CFG["norm_rule"].get("rule", "ema_mad")
    if bound_rule not in ("median_clip", "ema_mad"):
        raise ValueError(f"unknown norm_rule.rule {bound_rule!r}")
    bound_lam = float(CFG["norm_rule"].get("lam", 1.5))
    clip_margin = float(CFG["norm_rule"].get("clip_margin", 0.10))
    if bound_rule == "median_clip":
        threshold = median_rule_threshold(server_root_norms, lam=bound_lam)
    else:
        threshold = with_sketch_slack(bootstrap_from_server_root(server_root_norms, k=k), sketch_slack)
    # 2026-11-19: reuses server_root_norms (the SAME array B_t's own
    # bootstrap above just consumed) to calibrate theta -- see
    # fl/evidence.py::calibrate_theta_from_norms's docstring for why
    # the same root-set norms are the right honest-population stand-in
    # here too, and this function's own evidence_alpha/evidence_n_permutations
    # docstring above for what's deliberately NOT computed (cos_dist,
    # loss_delta) and why.
    evidence_state = EpochEvidenceState(
        epoch_rounds=epoch_rounds, sampling_rate=sampling_rate,
        server_root_norms=server_root_norms, alpha=evidence_alpha,
        n_permutations=evidence_n_permutations, rng=evidence_rng,
        worst_case_ev_cap=(1.0 if bound_rule == "median_clip" else None),
    )
    history = []
    start_round = 0

    # 2026-11-15, scaling to multi-hour free-tier Colab runs: resume from a
    # checkpoint saved by an earlier, interrupted call instead of starting
    # over. `resume_from` is exactly what load_checkpoint(checkpoint_path)
    # returns -- see that function's docstring for the dict's keys. This
    # restores every piece of mutable state the loop below reads or updates
    # (w_t, threshold/B_t, history, suspect_tracker) and resumes at the
    # round AFTER the last one that was successfully checkpointed, rather
    # than re-running rounds whose cost (real GPU time + crypto) was
    # already paid for.
    if resume_from is not None:
        # GPU fix (2026-11-16): load_checkpoint() now always lands w_t
        # on CPU (map_location="cpu") regardless of what device it was
        # saved from -- move it onto wherever `model`'s parameters
        # actually live NOW (set once by the notebook's model-build
        # cell before this function is ever called), so a resumed run
        # keeps training on GPU exactly like a fresh run does, instead
        # of silently falling back to CPU for the rest of the session.
        w_t = resume_from["w_t"].to(next(model.parameters()).device)
        threshold = resume_from["threshold"]
        history = resume_from["history"]
        suspect_tracker = resume_from["suspect_tracker"]
        _saved_reg = resume_from.get("revocations")
        if (_saved_reg is None) != (revocations is None):
            raise ValueError("checkpoint and this call disagree on whether revocation is on")
        if _saved_reg is not None:
            revocations.restore(_saved_reg)
        start_round = resume_start_round(resume_from)
        if verbose and start_round != resume_from["round"] + 1:
            print(f"WARNING: checkpoint says round {resume_from['round']} but history ends at "
                  f"round {start_round - 1} -- an interrupted round was checkpointed as done "
                  f"(pre-2026-12-04 bug); re-running from round {start_round}.")
        # KNOWN GAP (2026-11-19): evidence_state is NOT part of the
        # checkpoint -- a resumed run starts a fresh epoch's
        # accumulator/theta rather than restoring evidence totaled
        # so far this epoch. Harmless for every run so far (all are
        # <= epoch_rounds long, so "this epoch" and "this whole run"
        # coincide, and a resume only loses evidence from the handful
        # of rounds between the last checkpoint and the resume point,
        # not an intra-epoch span worth re-deriving from history
        # retroactively). Would need fixing before a run spans
        # multiple epochs AND gets interrupted mid-epoch.
        if verbose:
            print(f"resuming from checkpoint: round {resume_from['round']} done, "
                  f"continuing at round {start_round} (of {rounds} total)")

    import random as _random
    _mix_rng = _random.SystemRandom()   # mix nodes permute with OS randomness, never a seeded PRG
    for t_round in range(start_round, rounds):
        _prof.snapshot(reset=True)   # 2026-12-06: per-round component timings (cost ladder)
        rho_t = f"round-{t_round}".encode()
        rho_e = f"epoch-{t_round // epoch_rounds}".encode()
        vrf_alpha = rho_t

        # Server commits to this round's sketch seed BEFORE any client
        # commitment is posted -- sketch.py's soundness lemma needs the
        # seed chosen independent of any client's q_k. h_sigma is what
        # would be posted to the bulletin board at this point in a real
        # deployment; this simulation has no separate BB store, so it's
        # just logged for anyone reconstructing the protocol transcript.
        sigma_t = os.urandom(32)
        h_sigma = seed_commitment(sigma_t)

        # Timing instrumentation added 2026-11-12: a real-model
        # (resnet50) round was taking tens of minutes with no visibility
        # into WHERE the time went (local training vs. the per-client EC
        # crypto -- ring signature, Shamir shares, Pedersen commitments,
        # and a range proof with ~n_bits Sigma-protocol components, all
        # real elliptic-curve operations, not numpy). Printing per-round
        # wall time for phase 1 (dominated by local training + most of
        # the crypto) and phase 2 (sketch + range proof) separately turns
        # "it's slow" into an actual number to act on -- e.g. whether the
        # full MVP sweep (45 rounds x 50 clients x 2 models) is hours or
        # days at this rate, and which half of the pipeline to optimize
        # first if it needs to be faster.
        # FIX.md F7f: clients the tracker has banned or currently has
        # quarantined sit this round out entirely -- they submit nothing,
        # rather than being excluded later at the verification stage.
        # FIX.md 2026-12-30: the round's ring follows from the posted openings.
        # `roster` = the clients whose key is in it; everyone on it masks
        # against, and shares secrets with, the roster only.
        if revocations is None:
            ring_t, _revoked = ring, set()
        else:
            if not revocations.verify_all():
                raise RuntimeError("a posted revocation does not verify; honest clients do not sign over this ring")
            ring_t = revocations.ring_for_round(t_round)
            _revoked = set(revocations.revoked_positions(t_round))
        roster = [i for i in range(n_clients) if i not in _revoked]
        _ring_pos = {i: pos for pos, i in enumerate(roster)}
        _stale_ring = ring if not _revoked else revocations.ring_for_round(
            min(o.round_opened for o in revocations.openings))
        round_share_t = (share_t if secagg_share_threshold is not None or not _revoked
                         else (2 * len(roster)) // 3 + 1)
        _not_banned = set(suspect_tracker.eligible(range(n_clients)))
        # A revoked client has no place in the protocol; in an attack
        # simulation it keeps sending anyway, and V1 has to stop it.
        eligible_this_round = [i for i in range(n_clients) if i in _not_banned
                               and (i not in _revoked or i in _cheater_indices)]
        _attack_now = ({} if attack_schedule is None else
                       {i: attack_schedule(t_round, i, i in _revoked) for i in _cheater_indices})
        if verbose and len(eligible_this_round) < n_clients:
            excluded_this_round = sorted(set(range(n_clients)) - set(eligible_this_round))
            print(f"  round {t_round}: {excluded_this_round} sitting out "
                  f"(banned: {sorted(suspect_tracker.banned)}, "
                  f"quarantined: {sorted(suspect_tracker.quarantined)})")
        if verbose and _cheater_indices:
            still_active = sorted(_cheater_indices & set(eligible_this_round))
            excluded_now = sorted(_cheater_indices - set(eligible_this_round))
            print(f"  round {t_round}: cheaters {sorted(_cheater_indices)} -- "
                  f"still submitting: {still_active}"
                  + (f", excluded (tracker caught up): {excluded_now}" if excluded_now else ""))

        _t_phase1_start = time.time()
        ctx_by_client = {}
        phase1_by_client = {}
        self_mask_shares_held = {}   # {k: {holder_id: ShamirShare}} -- held by the OTHER clients, not the server
        blinding_self_mask_shares_held = {}  # FIX.md F7e dropout resilience: same shape, SEPARATE secret
        # FIX.md F7f (2026-11-15): a SECOND, independent Shamir sharing of
        # the SAME two secrets (self_mask_secret_int, blinding_self_mask_secret_int)
        # at the much lower f7f_share_threshold -- a fresh random polynomial
        # each time (crypto/field.py::ShamirPolynomial draws new coefficients
        # per call), so this is cryptographically a completely separate
        # sharing, not a derivative of the main one. Used ONLY by
        # blame_material_provider below, during F7f bisection; the main
        # round's unmask_provider never touches these.
        accountability_self_mask_shares_held = {}
        accountability_blinding_shares_held = {}
        holder_ids = [i + 1 for i in roster]
        # FIX.md F5: q_k and x_k go here instead of staying on the
        # submissions, so peak RAM stops scaling with n_clients. Closed
        # in the `finally` below -- an aborted round must not leave
        # spill files behind across a 45-round sweep.
        store = RoundVectorStore(budget_bytes=vector_budget_bytes, dirpath=spill_dir)
        try:
            # FIX.md F3: NOT enabled here. A naive per-round cache of every
            # pair's expanded vector was measured to cost more memory than
            # it saves in time -- see FIX.md F3 for the numbers (2.5 GB at
            # 8 clients, 39 GB at 30, 110 GB at 50 -- directly worsening the
            # F5 crash this project already hit). pairwise_mask_cached and
            # its tests stay in the repo for a future pair-ordered redesign,
            # but round_loop.py must not pass a cache here until one exists.
            pairwise_mask_cache_this_round = None
            _clip_factors_this_round = {}  # EVALUATION ONLY: client index -> clip factor (honest, sampled)
            for client_idx in eligible_this_round:
                if client_idx not in _revoked:
                    _sign_ring, _sign_pos = ring_t, _ring_pos[client_idx]
                elif client_idx % 2 == 0:      # the last ring that still held its key: a valid signature, wrong ring
                    _sign_ring = _stale_ring
                    _sign_pos = next(p for p, pk in enumerate(_stale_ring) if pk.b == ring[client_idx].b)
                else:                          # the current ring, from a position that is not its own
                    _sign_ring, _sign_pos = ring_t, client_idx % len(ring_t)
                ctx = ClientRoundContext(
                    keys=ClientKeys(sk=client_sks[client_idx], pk=ring[client_idx], index=client_idx,
                                    ring_index=_sign_pos),
                    ring=_sign_ring,
                    pairwise_secrets=(pairwise_secrets[client_idx] if not _revoked else
                                      {j: s for j, s in pairwise_secrets[client_idx].items() if j not in _revoked}),
                    self_mask_secret_int=new_self_mask_secret(),
                    blinding_self_mask_secret_int=new_self_mask_secret(),
                    model_dim=model_dim,
                )
                ctx_by_client[client_idx] = ctx
                self_mask_shares_held[client_idx] = share_self_mask_secret(ctx, holder_ids, round_share_t)
                blinding_self_mask_shares_held[client_idx] = share_blinding_self_mask_secret(ctx, holder_ids, round_share_t)
                # FIX.md F7f: SAME two secrets, SECOND independent sharing at
                # the low f7f_share_threshold -- see this function's docstring
                # on f7f_share_threshold for why this must not reuse share_t.
                accountability_self_mask_shares_held[client_idx] = share_self_mask_secret(ctx, holder_ids, f7f_share_threshold)
                accountability_blinding_shares_held[client_idx] = share_blinding_self_mask_secret(ctx, holder_ids, f7f_share_threshold)

                _planned = _attack_now.get(client_idx)
                _force = cheater_force_delta if client_idx in _cheater_indices else None
                _transform = cheater_delta_transform if client_idx in _cheater_indices else None
                if isinstance(_planned, np.ndarray):
                    _force = _planned
                elif _planned is not None:
                    _transform = _planned

                def _sink(q_k, masked, _k=client_idx):
                    store.put(("q", _k), q_k)
                    store.put(("x", _k), masked)

                phase1_by_client[client_idx] = round_step_phase1(
                    ctx, w_t, rho_t, rho_e, vrf_alpha, sampling_rate, sigma_dp,
                    n_clients, client_datasets[client_idx], model, lr, epochs, pk_trace,
                    batch_size=batch_size, momentum=momentum,
                    _sim_pairwise_mask_cache=pairwise_mask_cache_this_round,
                    vector_sink=_sink,
                    _force_delta=_force,
                    _delta_transform=(
                        (lambda d, _bt=bound_in_update_units(threshold.B_t, ctx.quant_bits), _f=_transform: _f(d, _bt))
                        if _transform is not None else None
                    ),
                    clip_norm_q=(clip_target(threshold.B_t, clip_margin) if bound_rule == "median_clip" else None),
                    eval_sink=_clip_factors_this_round,
                )
            _t_phase1 = time.time() - _t_phase1_start

            # sigma_t "revealed" now that every c_k is committed -- reuse
            # each client's OWN ctx from phase 1 (not a fresh one), since
            # round_step_phase2 needs the SAME ctx.keys.sk for R_cons.
            _t_phase2_start = time.time()
            # FIX.md F7: the sketch is committed coordinate-by-coordinate
            # (crypto.norm_proof.commit_sketch) and never sent in the clear,
            # so F4's cleartext-float-sketch cross-client batching
            # (sketch_phase1_batch) no longer applies to this step -- see
            # that function's updated docstring. Each client pays its own
            # real per-client cost: one project_int() call plus sketch_m
            # per-coordinate square proofs plus the wraparound bindings.
            phase2_by_client = {}
            for client_idx in eligible_this_round:
                phase2_by_client[client_idx] = round_step_phase2(
                    ctx_by_client[client_idx], phase1_by_client[client_idx],
                    sigma_t, sketch_m, threshold.B_t, rho_t, rho_e, vrf_alpha,
                    pk_trace=pk_trace,
                    _secret_q_override=store.get(("q", client_idx)),
                    # FIX.md F11 (2026-11-15): this used to fire unconditionally
                    # for cheater_client_idx -- fine for the original F7e/F7f
                    # "lying zero sketch" demo (Gate D/E), wrong once
                    # cheater_force_delta exists for a DIFFERENT attack (A1):
                    # with both set, client 5 got a genuinely oversized masked
                    # delta AND a lying zero sketch at once, so the sketch
                    # commitment's v=0 regardless of how big cheater_force_delta
                    # was -- V3 was never actually exercised against an
                    # honestly-sketched oversized update, and the round only
                    # ever failed via F7e's "sketch doesn't match the real
                    # masked vector" cross-check, which is a different (true,
                    # but not the intended) finding. Only cheat-zero-sketch
                    # when no cheater_force_delta is given, so the two cheater
                    # mechanisms stay independent. 2026-11-20: same reasoning
                    # extends to cheater_delta_transform -- those clients also
                    # submit a genuinely, honestly-sketched crafted delta (just
                    # built from THEIR OWN real training output rather than a
                    # hand-picked replacement), so they must not get the lying
                    # zero-sketch treatment either.
                    _cheat_zero_sketch=(
                        client_idx in _cheater_indices
                        and cheater_force_delta is None
                        and cheater_delta_transform is None
                        and attack_schedule is None
                    ),
                )
            _t_phase2 = time.time() - _t_phase2_start

            _t_verify_start = time.time()
            _transport_stats = None
            _direct_phase2_by_client = phase2_by_client
            if anon_transport:
                (submissions, phase2_by_client, _transported_masked,
                 _transport_stats) = _send_through_mixnet(
                    eligible_this_round, phase1_by_client, phase2_by_client, store,
                    mix_cell_size, _mix_rng)
                _masked_provider = lambda k, _m=_transported_masked: _m[k]
            else:
                submissions = [(i, phase1_by_client[i]) for i in eligible_this_round]
                _masked_provider = lambda k: store.get(("x", k))

            def unmask_provider(accepted_idx, excluded_idx, _held=self_mask_shares_held,
                                 _bheld=blinding_self_mask_shares_held, _rho=rho_t):
                # Simulates the accepted (alive) clients' replies in the
                # unmasking round. One ShareReleasePolicy for the round
                # stands in for every honest client applying the same rule:
                # about any client, release self-mask shares OR pairwise
                # seeds, never both.
                policy = ShareReleasePolicy()
                shares = {}
                blinding_shares = {}
                for k in accepted_idx:
                    policy.release_self_share(k)
                    shares[k] = [_held[k][h + 1] for h in accepted_idx]
                    # FIX.md F7e dropout resilience: same shares-held-by-the-
                    # OTHER-accepted-clients pattern, SEPARATE secret -- these
                    # are released regardless of whether client k itself is
                    # still reachable, which is the actual dropout fix.
                    blinding_shares[k] = [_bheld[k][h + 1] for h in accepted_idx]
                seeds = {}
                for k in excluded_idx:
                    policy.release_pairwise_seed(k)
                    for j in accepted_idx:
                        seeds[(j, k)] = pairwise_round_seed(pairwise_secrets[j][k], _rho)
                return UnmaskingMaterial(shares, seeds, round_share_t, blinding_shares)

            def blame_material_provider(group, _held=accountability_self_mask_shares_held,
                                         _bheld=accountability_blinding_shares_held,
                                         _acc_t=f7f_share_threshold,
                                         _rho=rho_t, _store=store):
                """FIX.md F7f. Simulates what the clients IN `group`
                release when the server bisects a failed F7e check:
                their per-round pair seeds about every accepted client
                OUTSIDE the group (`fl/client.py::release_straddling_pair_seeds`).
                With those, the subgroup's partial aggregate is
                computable by running the ordinary unmasking path on the
                subgroup -- which is exactly the privacy cost `localize_fault`'s
                min_group_size floor bounds; see fl/server.py's F7f comment.

                FIX.md F7f (2026-11-15): reconstructs using the SECOND,
                low-threshold (`f7f_share_threshold`) share sets
                (`accountability_self_mask_shares_held` /
                `accountability_blinding_shares_held`), NOT the main
                round's `self_mask_shares_held` / `share_t` -- those are a
                super-majority threshold sized for the WHOLE round's
                dropout tolerance, almost always bigger than any subgroup
                bisection ever reaches, which is what made every leaf
                group unverifiable (and therefore automatically flagged
                suspect) regardless of guilt. This accountability-only
                sharing is a genuinely separate Shamir sharing of the
                SAME secrets, at a threshold chosen to actually be
                reachable by a bisection-floor-sized subgroup; the main
                round's security is untouched by it.

                Returns None when the subgroup is too small for even
                THIS lower threshold's shares to reconstruct (below
                `f7f_share_threshold`), so the server leaves that group
                suspect rather than clearing it on evidence it could not
                actually check.

                Returns (partial_q, straddling, group_blinding_self_mask_shares,
                group_share_threshold) -- the third element is the SAME
                shares-held-by-the-other-group-members pattern, for the
                blinding vector's self-mask secret, so
                `_check_F7e_aggregate_sketch`'s subgroup test can
                reconstruct that subgroup's blinding sum too; the fourth
                is the threshold THIS provider actually used, so the
                caller never has to independently guess/match it.
                """
                group = list(group)
                group_set = set(group)
                if len(group) < _acc_t:
                    return None
                outside = [k for k in roster if k not in group_set]
                straddling = {}
                for j in group:
                    for k in outside:
                        straddling[(j, k)] = pairwise_round_seed(pairwise_secrets[j][k], _rho)
                partial_masked = aggregate_masked(_store.get(("x", k)) for k in group)
                shares = {k: [_held[k][h + 1] for h in group] for k in group}
                try:
                    partial_q = unmask_aggregate(
                        partial_masked, group, shares, _acc_t, straddling, _rho, model_dim,
                    )
                except ValueError:
                    return None
                blinding_shares = {k: [_bheld[k][h + 1] for h in group] for k in group}
                return partial_q, straddling, blinding_shares, _acc_t

            outcome = run_round(submissions, phase2_by_client, rho_t, rho_e, vrf_alpha, threshold.B_t, n_clients, model_dim,
                                unmask_provider=unmask_provider,
                                masked_vector_provider=_masked_provider,
                                sketch_dim=sketch_m, sigma_t=sigma_t,
                                sketch_projector=TorchSketchProjector(seed=sigma_t, m=sketch_m, d=model_dim),
                                blame_material_provider=blame_material_provider,
                                f7f_share_threshold=f7f_share_threshold,
                                # FIX.md F20: without this the aggregate is
                                # divided by len(accepted), which counts the
                                # ~(1-p)*n dummy (q_k=0) submissions and
                                # shrinks every update by ~1/p.
                                sampling_rate=sampling_rate, pk_trace=pk_trace,
                                ring=ring_t, roster=roster)
            _t_verify = time.time() - _t_verify_start

            _transport_equivalence = None
            if anon_transport and anon_transport_check_equivalence:
                _t_direct_start = time.time()
                _direct = run_round([(i, phase1_by_client[i]) for i in eligible_this_round],
                                    _direct_phase2_by_client, rho_t, rho_e, vrf_alpha, threshold.B_t,
                                    n_clients, model_dim,
                                    unmask_provider=unmask_provider,
                                    masked_vector_provider=lambda k: store.get(("x", k)),
                                    sketch_dim=sketch_m, sigma_t=sigma_t,
                                    sketch_projector=TorchSketchProjector(seed=sigma_t, m=sketch_m, d=model_dim),
                                    blame_material_provider=blame_material_provider,
                                    f7f_share_threshold=f7f_share_threshold,
                                    sampling_rate=sampling_rate, pk_trace=pk_trace,
                                    ring=ring_t, roster=roster)
                _transport_equivalence = _compare_round_outcomes(outcome, _direct)
                _transport_equivalence["direct_verify_seconds"] = time.time() - _t_direct_start
                _transport_equivalence["transported_verify_seconds"] = _t_verify
                if verbose:
                    print(f"  transport equivalence (mixnet vs direct, same round): "
                          f"{'IDENTICAL' if _transport_equivalence['identical'] else 'DIFFERENT'} "
                          f"{ {k: v for k, v in _transport_equivalence.items() if k != 'identical'} }")

            # FIX.md F7f: what happens to a suspect group. Record whatever
            # groups F7f attributed THIS round (a no-op if there were none),
            # then tick quarantines down -- once per round, win or lose, so
            # a round where nobody was reported still counts toward letting
            # an earlier quarantine expire.
            suspect_tracker.record(outcome.aggregate_sketch_suspect_groups)
            suspect_tracker.tick()

            if verbose:
                print(f"  round {t_round} timing: phase1(train+most-crypto)={_t_phase1:.1f}s, "
                      f"phase2(sketch+rangeproof)={_t_phase2:.1f}s, verify={_t_verify:.1f}s, "
                      f"total={_t_phase1 + _t_phase2 + _t_verify:.1f}s "
                      f"(n_clients={n_clients}, ~{(_t_phase1 + _t_phase2 + _t_verify) / n_clients:.2f}s/client)")

            if outcome.aborted:
                if verbose:
                    print(f"round {t_round}: ABORTED -- {outcome.abort_reason}")
                    for client_idx, reasons in outcome.rejected_reasons.items():
                        print(f"  client {client_idx} rejected: {reasons}")
                    if outcome.aggregate_sketch_check_passed is False:
                        # FIX.md F7f: say WHO, when the bisection managed to
                        # narrow it. An unattributed abort is the DoS this
                        # replaced, so the distinction matters in the log.
                        print(f"  F7e suspect groups: {outcome.aggregate_sketch_suspect_groups or 'none (not localized)'}")
                history.append({
                    "transport": (None if _transport_stats is None else vars(_transport_stats)),
                    "transport_equivalence": _transport_equivalence,
                    "profile": _prof.snapshot(reset=False),
                    "round": t_round, "aborted": True, "reason": outcome.abort_reason,
                    "rejected_reasons": outcome.rejected_reasons,
                    "f7e_passed": outcome.aggregate_sketch_check_passed,
                    "f7e_bad_coordinates": outcome.aggregate_sketch_bad_coordinates,
                    "f7e_suspect_groups": outcome.aggregate_sketch_suspect_groups,
                })
                continue

            accepted_commitments = [phase1_by_client[i].commitment_point for i in outcome.accepted_client_indices]
            audit = independent_v5_check(accepted_commitments, outcome.published_sum_value, outcome.published_sum_blinding)

            # SIMULATION-ONLY self-check: this process happens to hold every
            # client's plaintext q_k, so it can confirm the unmasked aggregate
            # is exactly sum_{accepted} q_k. No party in the real protocol can
            # run this (nobody holds the q_k). It exists because the previous
            # version of this loop applied a never-unmasked aggregate for every
            # round while still printing V5=PASS.
            expected_aggregate = aggregate_masked(
                store.get(("q", i)) for i in outcome.accepted_client_indices
            )
            aggregate_exact = bool(np.array_equal(outcome.aggregate_quantized, expected_aggregate))
            del expected_aggregate
            if not aggregate_exact:
                if verbose:
                    print(f"round {t_round}: AGGREGATE MISMATCH -- unmasked aggregate != sum of accepted q_k; update NOT applied")
                history.append({"round": t_round, "aborted": True, "reason": "aggregate mismatch after unmasking"})
                continue

            w_t = apply_update(w_t, outcome.aggregated_delta)

            # FIX.md F7: the sketch is never in the clear any more, but
            # the committed norm-squared v = <y_k,y_k> IS public
            # (`phase2.sketch_commitment.v`), so B_t's next-round median
            # still comes from the same public quantity it always did --
            # just recovered via int_sketch_norm instead of np.linalg.norm
            # on an array that no longer exists on the submission.
            _sketch_density = TorchSketchProjector(seed=sigma_t, m=sketch_m, d=model_dim).density
            next_round_norms = np.array([
                int_sketch_norm(phase2_by_client[i].sketch_commitment.v, sketch_m, _sketch_density)
                for i in outcome.accepted_client_indices
            ])

            # 2026-11-19: §6.1 evidence accumulation, over EVERY eligible
            # client this round (accepted AND rejected alike -- see
            # fl/trace_wiring.py::EpochEvidenceState.record_round's
            # docstring for why excluding rejected clients would be
            # wrong), keyed by the real epoch pseudonym clsag.py already
            # attaches to every submission (phase1_by_client[i] IS the
            # submission -- see fl/client.py's key_image_epoch field).
            # Uses threshold.B_t as it stood for THIS round (before the
            # EMA update two lines below reassigns it), matching the B_t
            # every eligible client's norm was actually measured against
            # this round.
            _evidence_B_t_this_round = threshold.B_t
            pseudonym_norm_pairs = []
            pseudonym_to_escrow = {}
            for i in eligible_this_round:
                # FIX.md 2026-12-30: only a submission that passed V1 and V4 is
                # proven to come from the pseudonym's owner; anything else must
                # not add to its total (the holders apply the same rule).
                if not escrow_bound_from_reasons(outcome.rejected_reasons.get(i)):
                    continue
                _pseudonym = phase1_by_client[i].key_image_epoch.b
                pseudonym_norm_pairs.append((
                    _pseudonym,
                    int_sketch_norm(phase2_by_client[i].sketch_commitment.v, sketch_m, _sketch_density),
                ))
                # Last-writer-wins is fine here: every eligible client
                # keeps the SAME key_image_epoch (and therefore the
                # same escrowed pk_k) for the whole epoch, so any
                # round's escrow_ciphertext for this pseudonym decrypts
                # to the same identity -- see on_pseudonym_flagged's
                # docstring above.
                pseudonym_to_escrow[_pseudonym] = phase1_by_client[i].escrow_ciphertext
            if evidence_board is not None:
                from .bulletin import BoardEntry
                evidence_board.post_round(t_round, t_round // epoch_rounds, _evidence_B_t_this_round, [
                    BoardEntry(pseudonym=phase1_by_client[i].key_image_epoch.b,
                               v=int(phase2_by_client[i].sketch_commitment.v),
                               escrow=phase1_by_client[i].escrow_ciphertext,
                               escrow_bound=escrow_bound_from_reasons(outcome.rejected_reasons.get(i)))
                    for i in eligible_this_round])
            newly_flagged = evidence_state.record_round(t_round, pseudonym_norm_pairs, _evidence_B_t_this_round)
            if newly_flagged:
                if verbose:
                    print(f"  round {t_round}: §6.2 TRACEABILITY -- {len(newly_flagged)} pseudonym(s) "
                          f"crossed theta={evidence_state.theta:.3f} this epoch (epoch {evidence_state.epoch})")
                if on_pseudonym_flagged is not None:
                    for pseudonym in newly_flagged:
                        on_pseudonym_flagged(
                            pseudonym, t_round, evidence_state.total_for(pseudonym),
                            pseudonym_to_escrow[pseudonym], evidence_state.epoch, evidence_state.certificate,
                        )

            # FIX.md 2026-12-08: unsampled clients submit all-zero updates
            # (V6 enforces sampled <=> v != 0), so ~(1-p) of the accepted
            # norms are 0; feeding them in drove median and MAD to 0 and
            # made B_t decay by (1 - ema_alpha) every round until it cut
            # into honest clients. Only sampled (non-zero) norms update B_t.
            # FIX.md 2026-12-12 (median_clip): every sampled submission of this
            # round counts, accepted or rejected -- learning only from accepted
            # norms let the bound fall behind growing honest updates (frozen on
            # small_resnet+MNIST). Dummies (v = 0) are dropped inside the rule.
            _sampled_norms_this_round = [
                int_sketch_norm(phase2_by_client[i].sketch_commitment.v, sketch_m, _sketch_density)
                for i in eligible_this_round
            ]
            _B_t_used_this_round = threshold.B_t
            # FIX.md 2026-12-12b: only submissions that PROVED they were sampled
            # count -- accepted ones, and ones rejected by V3 alone (V3 fails only
            # after V4 proved the VRF tag and V6 confirmed sampled & non-empty).
            # Without this filter an UNSAMPLED attacker could send a large update
            # every round: V6 rejects it, but its norm would still enter the
            # median, every round, while honest clients enter only when sampled
            # (~p of rounds) -- 10 attackers of 50 would be ~half of the norms.
            # Submissions failing V1/V2/V4/V6 are excluded: their claimed v is
            # not tied to a proven-sampled ring member.
            _bound_norms_this_round = [
                n for i, n in zip(eligible_this_round, _sampled_norms_this_round)
                if _counts_toward_bound(outcome.rejected_reasons.get(i))
            ]
            if bound_rule == "median_clip":
                threshold = update_threshold_median_rule(threshold, np.array(_bound_norms_this_round), lam=bound_lam)
            else:
                threshold = with_sketch_slack(
                    update_threshold_from_sampled(threshold, next_round_norms, k=k, alpha=ema_alpha), sketch_slack)

            if verbose:
                v5_msg = "PASS" if audit.v5_passed else f"FAIL: {audit.detail}"
                # F7e: PASS / NOT-RUN are different outcomes and must read
                # differently -- NOT-RUN means the check could not be
                # performed (missing material), never that it passed.
                f7e_msg = {True: "PASS", None: "NOT-RUN"}.get(outcome.aggregate_sketch_check_passed, "FAIL")
                print(f"round {t_round}: accepted={len(outcome.accepted_client_indices)}/{n_clients}, "
                      f"V5={v5_msg}, F7e={f7e_msg}, aggregate=EXACT, next B_t={threshold.B_t:.3f}")

            history.append({
                "round": t_round,
                "aborted": False,
                "accepted": len(outcome.accepted_client_indices),
                "accepted_client_indices": outcome.accepted_client_indices,  # 2026-11-15: added alongside cheater_force_delta so a per-round attack's rejection is visible without re-deriving it from the count alone -- symmetric with the aborted branch above, which already logs this detail.
                "rejected_reasons": outcome.rejected_reasons,  # client_index -> list[str]; empty dict on an all-honest round, matches the aborted branch's own key name
                "v5_passed": audit.v5_passed,
                "ring_size": len(ring_t),                   # keys this round's signatures were checked against
                "revoked_client_indices": sorted(_revoked),  # EVALUATION ONLY (the server sees keys, not indices)
                "f7e_passed": outcome.aggregate_sketch_check_passed,   # True / None (not run); False never reaches here, it aborts above
                "aggregate_exact": aggregate_exact,
                "B_t": threshold.B_t,
                # FIX.md 2026-12-12: the bound this round was checked against, every
                # eligible client's sketched norm (0 = unsampled dummy), and (EVALUATION
                # ONLY, from the simulation, never seen by the server) the factor each
                # sampled honest update was clipped by.
                "bound_rule": bound_rule,
                "B_t_used": _B_t_used_this_round,
                "sampled_norms": {int(i): float(n) for i, n in zip(eligible_this_round, _sampled_norms_this_round)},
                "n_norms_in_bound": len([n for n in _bound_norms_this_round if n > 0]),
                "clip_factors": {int(i): float(f) for i, f in _clip_factors_this_round.items()},
                # 2026-11-19: §6.1/§6.2 traceability -- which pseudonyms
                # (if any) newly crossed theta THIS round, as hex strings
                # (bytes aren't JSON/checkpoint-friendly), plus theta and
                # the epoch index they were calibrated against, so a
                # post-hoc notebook cell can plot "traceability happened
                # at round N" without re-deriving it from raw history.
                "evidence_newly_flagged": [p.hex() for p in newly_flagged],
                "evidence_theta": evidence_state.theta,
                "evidence_epoch": evidence_state.epoch,
                "transport": (None if _transport_stats is None else vars(_transport_stats)),  # 2026-12-05: mixnet cost this round (anon_transport=True only)
                "transport_equivalence": _transport_equivalence,  # 2026-12-05: anon_transport_check_equivalence=True only
                "profile": _prof.snapshot(reset=False),  # 2026-12-06: seconds per component this round (fl/profiling.py)
            })

            # FIX.md F21: per-round accuracy, if the caller asked for it.
            # w_t is already this round's real aggregated global update
            # (apply_update ran above) -- eval_fn gets the actual
            # federated result for this round, not a stray last-client
            # overfit (see this function's own docstring note below for
            # why `model` itself can't be trusted mid-loop). Routed
            # through fl.eval_hook.run_eval_fn_safely (its own module --
            # see that module's docstring for why) so a real eval
            # failure vs. "no eval_fn given" are distinguishable, and so
            # this one line is unit-testable without torch -- this loop
            # itself cannot run in a sandbox with no torch installed.
            _eval_result = run_eval_fn_safely(eval_fn, t_round, w_t, verbose)
            if _eval_result is not None and _eval_result is not EVAL_FAILED:
                history[-1]["eval"] = _eval_result
        finally:
            # Releases this round's resident arrays and deletes any
            # spill files -- on the normal path and on every `continue`
            # above (aborted round, aggregate mismatch) alike.
            _st = store.stats()
            if verbose and _st["spills"]:
                print(f"  round {t_round} vectors: {_st['resident_arrays']} held in RAM "
                      f"(peak {_st['peak_resident_bytes']/2**30:.2f} GiB), "
                      f"{_st['spilled_arrays']} spilled to disk "
                      f"({_st['bytes_written']/2**30:.2f} GiB written, "
                      f"{_st['bytes_read']/2**30:.2f} GiB read back)")
            store.close()
            # Checkpoint AFTER store.close() releases this round's spill
            # files, and on every path through the try block above
            # (normal completion, aggregate-mismatch abort, F7/F7e abort)
            # alike, since `finally` always runs and `history` already
            # has this round's entry appended by the time we get here.
            # Cheap insurance against a Colab free-tier disconnect losing
            # hours of already-paid-for GPU + crypto work -- see
            # load_checkpoint()'s docstring for the resume path.
            if checkpoint_path and round_completed(history, t_round):
                save_checkpoint(checkpoint_path, t_round, w_t, threshold, history, suspect_tracker, revocations)
                if on_checkpoint_saved is not None:
                    on_checkpoint_saved(checkpoint_path, t_round)

    # IMPORTANT: every call to local_train_delta (inside round_step_phase1,
    # once per client per round) reloads `model` with THAT client's own
    # locally-trained weights -- so by the time this loop finishes,
    # `model`'s in-memory state is whichever client trained LAST that
    # round, not the real aggregated global update. Sync it back to the
    # actual final w_t this function is returning, so a caller that
    # evaluates `model` directly (both notebooks' evaluation cells do
    # exactly this) gets the real federated result, not a stray
    # last-client overfit.
    model.load_state_dict(unflatten_to_state_dict(w_t, model_shapes))

    return w_t, history
