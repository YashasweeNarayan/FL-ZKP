"""Plaintext benchmark of norm-bound rules (T4, FIX.md 2026-12-12).

Question: under the same data, the same client sampling and the same local
training, how do JANUS-FL's median_clip bound and the alternatives from the
literature compare on (a) honest clients rejected or clipped, (b) accuracy,
(c) what attackers get through, and (d) how far attackers can push the bound?

No cryptography: the V3 decision is "norm <= bound", which in the protocol is
evaluated on a sketch whose squared-norm error is <= 0.045 at m = 8192; here
on the exact norm. Local training is fl/client.py::local_train_delta, the
function the protocol's clients call, so differences come from the rule alone.

Rules (all in float update units):
  none          plain FedAvg, no bound.
  fixed         B = lam * median(server-root norms at w0), never updated;
                honest clients clip to it (a static bound; RoFL discusses why
                a static bound is too loose early or too tight later).
  ema_accepted  JANUS-FL's earlier rule: B = (median + 3 * 1.4826 * MAD) of
                ACCEPTED sampled norms, EMA alpha = 0.3, widened by sqrt(1.05);
                no clipping; reject above B.
  server_ref    B = lam * ||server's own update at w_t|| (one training run on a
                root subset per round), the public-data reference of EIFFeL /
                FLTrust; honest clients clip to it; reject above B.
  flame_clip    FLAME's clipping step: the server scales every sampled update
                above the round's median norm down to it; nothing rejected.
                (Needs the server to see individual updates -- plaintext only.)
  median_clip   JANUS-FL's rule: B_{t+1} = lam * median of round t's
                proven-sampled norms; honest clients clip to B_t/sqrt(1+m).

Scenarios: clean; model_replacement (7 of 50, gamma = 100 towards a random
target, as in the final-protocol check); scale_to_bound (10 of 50, 0.95 x the
round's bound); sign_flip (10 of 50). Only sampled clients submit (an
unsampled client's update is rejected by V6 in the protocol and, under
median_clip, never enters the bound).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

RULES = ("none", "fixed", "ema_accepted", "server_ref", "flame_clip", "median_clip")
SCENARIOS = ("clean", "model_replacement", "scale_to_bound", "sign_flip")
N_ATTACKERS = {"clean": 0, "model_replacement": 7, "scale_to_bound": 10, "sign_flip": 10}


# ---------------------------------------------------------------------------
# Rule logic -- pure numpy, unit-tested in tests/test_bound_rule_benchmark.py
# ---------------------------------------------------------------------------

@dataclass
class RuleState:
    rule: str
    root_norms: np.ndarray            # server-root bootstrap norms at w0 (float units)
    lam: float = 1.5
    clip_margin: float = 0.10
    k: float = 3.0
    ema_alpha: float = 0.3
    sketch_slack: float = 0.05
    B: float = float("inf")
    _ema_median: float = 0.0
    _ema_mad: float = 0.0

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}")
        med = float(np.median(self.root_norms))
        if self.rule in ("fixed", "median_clip", "server_ref"):
            self.B = self.lam * med
        elif self.rule == "ema_accepted":
            mad = float(np.median(np.abs(self.root_norms - med)))
            self._ema_median, self._ema_mad = med, mad
            self.B = self._ema_bound()

    def _ema_bound(self) -> float:
        return (self._ema_median + self.k * 1.4826 * self._ema_mad) * np.sqrt(1.0 + self.sketch_slack)

    def has_bound(self) -> bool:
        return self.rule in ("fixed", "ema_accepted", "server_ref", "median_clip")

    def client_clip_target(self) -> "float | None":
        """What an honest client clips its update to before submitting."""
        if self.rule in ("fixed", "server_ref", "median_clip"):
            return self.B / np.sqrt(1.0 + self.clip_margin)
        return None

    def set_server_reference(self, ref_norm: float) -> None:
        """server_ref only: called at the start of each round with the norm
        of the server's own update at the current model."""
        if self.rule == "server_ref":
            self.B = self.lam * float(ref_norm)

    def decide(self, norms: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
        """Server decision for one round's sampled norms -> (accepted mask,
        scale factor applied by the server, 1.0 = unchanged)."""
        norms = np.asarray(norms, dtype=np.float64)
        scale = np.ones_like(norms)
        if self.rule == "none" or norms.size == 0:
            return np.ones(norms.size, dtype=bool), scale
        if self.rule == "flame_clip":
            s_t = float(np.median(norms))
            over = norms > s_t
            scale[over] = s_t / norms[over]
            return np.ones(norms.size, dtype=bool), scale
        return norms <= self.B, scale

    def update(self, norms: np.ndarray, accepted: np.ndarray) -> None:
        """Bound for the next round from this round's sampled norms."""
        norms = np.asarray(norms, dtype=np.float64)
        accepted = np.asarray(accepted, dtype=bool)
        if self.rule == "median_clip":
            pos = norms[norms > 0]
            if pos.size:
                # fl/norm_rule.py::update_threshold_median_rule: lam * min(median, B_t)
                self.B = self.lam * min(float(np.median(pos)), self.B)
        elif self.rule == "ema_accepted":
            acc = norms[accepted & (norms > 0)]
            if acc.size:
                med = float(np.median(acc))
                mad = float(np.median(np.abs(acc - med)))
                a = self.ema_alpha
                self._ema_median = (1 - a) * self._ema_median + a * med
                self._ema_mad = (1 - a) * self._ema_mad + a * mad
                self.B = self._ema_bound()


def clip_to(delta: np.ndarray, target: float) -> "tuple[np.ndarray, float]":
    n = float(np.linalg.norm(delta))
    if target is None or n <= target or n == 0.0:
        return delta, 1.0
    f = target / n
    return delta * f, f


# ---------------------------------------------------------------------------
# Training loop (torch)
# ---------------------------------------------------------------------------

@dataclass
class BenchRun:
    rule: str
    scenario: str
    seed: int
    rounds: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def run_bound_benchmark(model, client_datasets: list, root_data, root_norms: np.ndarray, CFG: dict,
                        rule: str, scenario: str, rounds: int, seed: int, eval_fn,
                        attack_target: "np.ndarray | None" = None, root_subset_size: int = 950,
                        verbose: bool = True) -> BenchRun:
    """One (rule, scenario, seed) run. `root_norms` in float units (the
    protocol's bootstrap_norms_from_server_root output / 2**bits).
    `eval_fn(model) -> accuracy`."""
    import torch

    from attacks.baseline_norm_attacks import craft_scale_to_threshold, craft_sign_flip
    from fl.client import local_train_delta
    from fl.models import flatten_state_dict, unflatten_to_state_dict
    from fl.round_loop import _RootSubset

    lt = CFG["local_training"]
    p = float(CFG["protocol"]["sampling_rate"])
    nr = CFG["norm_rule"]
    n_clients = len(client_datasets)
    attackers = set(range(N_ATTACKERS[scenario]))
    st = RuleState(rule, np.asarray(root_norms, dtype=np.float64), lam=float(nr.get("lam", 1.5)),
                   clip_margin=float(nr.get("clip_margin", 0.10)), k=float(nr.get("k", 3.0)),
                   ema_alpha=float(nr.get("ema_alpha", 0.3)), sketch_slack=float(nr.get("sketch_slack", 0.05)))
    rng = np.random.default_rng(10_000 + seed)
    attack_rng = np.random.default_rng(20_000 + seed)
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    w0, shapes = flatten_state_dict(model)
    w = w0.detach().cpu().numpy().astype(np.float64)
    mr_delta = None
    if scenario == "model_replacement":
        if attack_target is None:
            attack_target = np.random.default_rng(99).normal(0.0, 1.0, size=w.size)
        mr_delta = 100.0 * (attack_target - w)            # attacks/a1_scaling.py::craft_scaled_update
    prev_median = float(np.median(root_norms))
    run = BenchRun(rule, scenario, seed)
    diverged_at = None
    t_start = time.perf_counter()

    def _train(ds, s):
        return local_train_delta(model, torch.tensor(w, dtype=dtype, device=dev), ds, lt["lr"], lt["local_epochs"],
                                 lt["batch_size"], momentum=lt.get("momentum", 0.0), seed=s)

    for t in range(rounds):
        if rule == "server_ref":
            n_root = int(root_data.labels.shape[0])
            idx = torch.as_tensor(np.random.default_rng(30_000 + 97 * seed + t).choice(
                n_root, size=min(root_subset_size, n_root), replace=False))
            ref = _train(_RootSubset(images=root_data.images[idx], labels=root_data.labels[idx]), 40_000 + t)
            st.set_server_reference(float(np.linalg.norm(np.asarray(ref, dtype=np.float64))))
        B_used = st.B
        bound_for_attack = B_used if st.has_bound() else st.lam * prev_median
        sampled = [i for i in range(n_clients) if rng.random() < p]
        deltas, norms, is_att, clip_f = [], [], [], []
        try:
            trained = [np.asarray(_train(client_datasets[i], seed * 1_000_003 + t * 1009 + i), dtype=np.float64)
                       for i in sampled]
        except FloatingPointError:
            # The global model is already destroyed (e.g. a 100x model-replacement
            # update accepted with no bound): local training from it gives NaN.
            # That is the outcome of the run, recorded as such -- not an error.
            diverged_at = t
        if diverged_at is not None:
            run.rounds.append({"round": t, "diverged": True, "acc": None, "n_sampled": len(sampled),
                               "n_attackers_sampled": sum(1 for i in sampled if i in attackers)})
            if verbose:
                print(f"  [{rule:12s} {scenario:17s} s{seed}] r{t:2d} DIVERGED: local training from the global model gives NaN")
            break
        for i, d in zip(sampled, trained):
            if i in attackers:
                if scenario == "model_replacement":
                    d = mr_delta.copy()
                elif scenario == "scale_to_bound":
                    d = np.asarray(craft_scale_to_threshold(d, bound_for_attack, rng=attack_rng), dtype=np.float64)
                elif scenario == "sign_flip":
                    d = np.asarray(craft_sign_flip(d), dtype=np.float64)
                f = 1.0
            else:
                d, f = clip_to(d, st.client_clip_target())
            deltas.append(d); norms.append(float(np.linalg.norm(d))); is_att.append(i in attackers); clip_f.append(f)
        norms_a = np.array(norms); is_att_a = np.array(is_att, dtype=bool)
        accepted, scale = st.decide(norms_a)
        acc_deltas = [deltas[j] * scale[j] for j in range(len(deltas)) if accepted[j]]
        if acc_deltas:
            w = w + np.mean(acc_deltas, axis=0)
        if not np.all(np.isfinite(w)):
            diverged_at = t
            run.rounds.append({"round": t, "diverged": True, "acc": None, "n_sampled": len(sampled),
                               "n_attackers_sampled": int(is_att_a.sum())})
            break
        honest_norms = norms_a[~is_att_a]
        st.update(norms_a, accepted)
        if honest_norms.size:
            prev_median = float(np.median(honest_norms))
        model.load_state_dict(unflatten_to_state_dict(torch.tensor(w, dtype=dtype, device=dev), shapes))
        acc = float(eval_fn(model))
        inflation = (st.B / (st.lam * float(np.median(honest_norms)))
                     if (st.has_bound() and rule != "fixed" and honest_norms.size) else None)
        rec = {
            "round": t, "acc": acc, "B_used": None if not np.isfinite(B_used) else B_used,
            "n_sampled": len(sampled), "n_attackers_sampled": int(is_att_a.sum()),
            "honest_rejected": int(np.sum(~accepted & ~is_att_a)),
            "honest_clipped_by_client": int(sum(1 for j, f in enumerate(clip_f) if f < 1.0 and not is_att[j])),
            "honest_scaled_by_server": int(np.sum((scale < 1.0) & ~is_att_a)),
            "attackers_accepted": int(np.sum(accepted & is_att_a)),
            "attacker_mass_accepted": float(sum(norms[j] * scale[j] for j in range(len(norms)) if accepted[j] and is_att[j])),
            "median_honest_norm": float(np.median(honest_norms)) if honest_norms.size else None,
            "bound_inflation": inflation,
        }
        run.rounds.append(rec)
        if verbose:
            print(f"  [{rule:12s} {scenario:17s} s{seed}] r{t:2d} acc={acc:.4f} B={rec['B_used'] if rec['B_used'] is not None else float('nan'):.4f} "
                  f"sampled={rec['n_sampled']:2d} att={rec['n_attackers_sampled']} hon_rej={rec['honest_rejected']} "
                  f"clip={rec['honest_clipped_by_client']}/{rec['honest_scaled_by_server']} att_acc={rec['attackers_accepted']}")
    R = [r for r in run.rounds if not r.get("diverged")]
    hs = sum(r["n_sampled"] - r["n_attackers_sampled"] for r in R)
    infl = [r["bound_inflation"] for r in R if r["bound_inflation"] is not None]
    run.summary = {
        "final_acc": (None if diverged_at is not None or not R else R[-1]["acc"]),
        "diverged_at_round": diverged_at,
        "acc_curve": [r["acc"] for r in R],
        "honest_submissions": hs,
        "honest_rejected": sum(r["honest_rejected"] for r in R),
        "honest_clipped": sum(r["honest_clipped_by_client"] + r["honest_scaled_by_server"] for r in R),
        "attacker_submissions": sum(r["n_attackers_sampled"] for r in R),
        "attackers_accepted": sum(r["attackers_accepted"] for r in R),
        "median_bound_inflation": float(np.median(infl)) if infl else None,
        "max_bound_inflation": float(np.max(infl)) if infl else None,
        "seconds": time.perf_counter() - t_start,
    }
    model.load_state_dict(unflatten_to_state_dict(w0.to(dev), shapes))   # leave the model as found
    return run
