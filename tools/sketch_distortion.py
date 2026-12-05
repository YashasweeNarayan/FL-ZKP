"""Sketch distortion on REAL client updates, and proof cost vs model size
(2026-12-06). TORCH-DEPENDENT; run on Kaggle
(notebooks/RUN_SKETCH_DISTORTION_AND_SCALE.ipynb).

Part 1 -- distortion. V3 accepts an update when its sketch norm satisfies
v = ||Pi q||^2 <= floor(B_t^2 * m * density) (crypto/sketch.py::
int_sketch_norm_sq_bound), i.e. it treats ||Pi q||^2 / (m * density) as
||q||^2. The ratio

    r(q) = ||Pi q||^2 / (m * density * ||q||^2)

is 1 in expectation; its spread is what an honest client near the bound
risks (r > 1 => wrongly rejected) and what a cheater can exploit (r < 1
=> a larger update accepted). Measured on the 16-bit quantized updates
the real clients compute (fl/client.py::local_train_delta + quantize), at
the initial weights and after a few plain FedAvg rounds, for every model
x dataset combination and m in {1024, ..., 16384}.

Part 2 -- cost vs model size d (novelty claim N7). The norm proof is
always over the m-coordinate sketch, so its cost does not depend on d;
only the projection Pi q does. Measured: projection time for d = 20,586
(tiny_cnn), 263,290 (small_resnet) and 23,528,522 (ResNet-50 at 10
classes), and the norm proof at m = 8192 once.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESNET50_PARAMS = 23_528_522   # torchvision resnet50 with a 10-class head (25,557,032 at 1000 classes)


def ratios(q_list, m: int, seeds, density: float = 1.0 / 3.0):
    """r(q) for every quantized update in q_list (np.int64 vectors) and
    every sketch seed."""
    from crypto.sketch import TorchSketchProjector
    out = []
    d = len(q_list[0])
    for seed in seeds:
        proj = TorchSketchProjector(seed=seed, m=m, d=d, density=density)
        for q in q_list:
            qq = float(np.dot(q.astype(np.float64), q.astype(np.float64)))
            if qq == 0.0:
                continue
            y = np.asarray(proj.project_int(q), dtype=np.float64)
            out.append(float(np.dot(y, y)) / (m * density * qq))
    return np.asarray(out)


def summarize_ratios(r: np.ndarray) -> dict:
    return {"n": int(r.size), "mean": float(r.mean()), "std": float(r.std()),
            "p01": float(np.percentile(r, 1)), "p50": float(np.percentile(r, 50)),
            "p99": float(np.percentile(r, 99)), "min": float(r.min()), "max": float(r.max()),
            "max_abs_dev": float(np.max(np.abs(r - 1.0))),
            "frac_above_1.05": float(np.mean(r > 1.05)), "frac_below_0.95": float(np.mean(r < 0.95)),
            "frac_above_1.10": float(np.mean(r > 1.10)), "frac_below_0.90": float(np.mean(r < 0.90))}


def real_quantized_updates(model, client_datasets, lr, epochs, batch_size, fedavg_rounds_before: int,
                           n_clients: int, seed: int = 0, quant_bits: int = 16):
    """Quantized updates of n_clients real clients at the model's current
    weights, after `fedavg_rounds_before` plain FedAvg rounds over all of
    them (mean aggregation). Mutates `model` (the caller passes a fresh one)."""
    import torch
    from fl.client import center_mod_p_mask, local_train_delta, quantize
    from fl.models import flatten_state_dict, unflatten_to_state_dict
    w, shapes = flatten_state_dict(model)
    for r in range(fedavg_rounds_before):
        deltas = [local_train_delta(model, w, client_datasets[k], lr, epochs, batch_size, seed=seed + 7919 * r + k)
                  for k in range(n_clients)]
        w = w + torch.as_tensor(np.mean(deltas, axis=0), dtype=w.dtype, device=w.device)
    model.load_state_dict(unflatten_to_state_dict(w, shapes))
    qs = []
    for k in range(n_clients):
        d = local_train_delta(model, w, client_datasets[k], lr, epochs, batch_size, seed=seed + 104729 + k)
        qs.append(center_mod_p_mask(quantize(d, bits=quant_bits)).astype(np.int64))   # signed, as fl/client.py sketches it
    return qs


def projection_time(d: int, m: int = 8192, reps: int = 3, seed: bytes = b"scale") -> dict:
    import torch
    from crypto.sketch import TorchSketchProjector
    rng = np.random.default_rng(0)
    q = rng.integers(-2 ** 15, 2 ** 15, size=d, dtype=np.int64)
    proj = TorchSketchProjector(seed=seed, m=m, d=d)
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        proj.project_int(q)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return {"d": d, "m": m, "median_s": float(np.median(ts)), "reps": reps}


def norm_proof_time(m: int = 8192, reps: int = 1) -> dict:
    """Commit + square proofs + verify for an m-coordinate sketch; the
    same for every model size, which is the point of N7."""
    from crypto.norm_proof import commit_sketch, verify_sketch_commitment
    rng = np.random.default_rng(1)
    y = [int(v) for v in rng.integers(-2 ** 20, 2 ** 20, size=m)]
    tp, tv = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        sc, _, _ = commit_sketch(y, b"scale")
        tp.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        assert verify_sketch_commitment(sc, b"scale", sum(v * v for v in y))
        tv.append(time.perf_counter() - t0)
    return {"m": m, "prove_s": float(np.median(tp)), "verify_s": float(np.median(tv))}
