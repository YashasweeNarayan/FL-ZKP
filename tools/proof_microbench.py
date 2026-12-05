"""Per-primitive cost of JANUS-FL's zero-knowledge proofs and protocol
cryptography: wall-clock time and wire size, measured on the real
implementation (crypto/*). Added 2026-12-05 (FIX.md "proof
microbenchmarks").

Usage:
    python3 tools/proof_microbench.py --reps 20 --out results/microbench.json
    python3 tools/proof_microbench.py --quick          # small sizes, for tests

What "size" means: every proof object is measured by `wire_size`, which
counts each ristretto255 point and each scalar at its canonical 32-byte
encoding, integers at their minimal byte length, and raw bytes at their
length. Public inputs the verifier already holds (the ring of public
keys, the bases) are NOT counted. This is the size a compact binary
encoding would put on the wire; Python pickling overhead is excluded.

What "time" means: median and interquartile range over `--reps`
repetitions, single-threaded, on whatever group backend is active
(rbcl/libsodium on Kaggle; the pure-Python test backend in this
repository's tests, whose timings are meaningless and must not be
reported).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import fields, is_dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto.ristretto import Point, Scalar, backend_name, scalar_mul_base  # noqa: E402

POINT_BYTES = 32
SCALAR_BYTES = 32
_PUBLIC_FIELDS = {"ring"}          # verifier already has these


def wire_size(obj) -> int:
    """Canonical encoded size in bytes (see module docstring)."""
    if obj is None:
        return 0
    if isinstance(obj, Point):
        return POINT_BYTES
    if isinstance(obj, Scalar):
        return SCALAR_BYTES
    if isinstance(obj, bool):
        return 1
    if isinstance(obj, int):
        return max(1, (abs(obj).bit_length() + 8) // 8)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, (list, tuple)):
        return sum(wire_size(x) for x in obj)
    if isinstance(obj, dict):
        return sum(wire_size(v) for v in obj.values())
    if is_dataclass(obj):
        return sum(wire_size(getattr(obj, f.name)) for f in fields(obj) if f.name not in _PUBLIC_FIELDS)
    if hasattr(obj, "point"):
        return wire_size(obj.point)
    raise TypeError(f"wire_size: unhandled type {type(obj)!r}")


def timed(fn, reps: int):
    """Returns (last result, {median_ms, q1_ms, q3_ms, reps})."""
    ts, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    q = statistics.quantiles(ts, n=4) if len(ts) >= 4 else [ts[0], statistics.median(ts), ts[-1]]
    return out, {"median_ms": statistics.median(ts), "q1_ms": q[0], "q3_ms": q[2], "reps": reps}


def bench(reps: int, ring_size: int, range_bits: list, sketch_ms: list, n_c: int, t: int,
          ring_sizes: list = (), wrap_tests: list = (), wrap_model_dim: int = 20586, wrap_m: int = 8192) -> dict:
    from crypto import clsag, elgamal_threshold as eg, rangeproof, vrf
    from crypto.dkg import finalize, generate_contribution, pk_share_for
    from crypto.norm_proof import commit_sketch, verify_sketch_commitment
    from crypto.pedersen import commit
    from crypto.r_cons import prove_consistency, verify_consistency
    from crypto.elgamal_threshold import encrypt as _enc
    from crypto.reshare import reshare_verifiable

    res = {}
    rho_t, rho_e, alpha, msg = b"bench-round", b"bench-epoch", b"bench-vrf", b"m" * 64

    # Pedersen commitment to one scalar
    _, res["pedersen_commit"] = timed(lambda: commit(Scalar.random(), Scalar.random()), reps)

    # Dual-tag linkable ring signature over a ring of `ring_size` keys
    sks = [Scalar.random() for _ in range(ring_size)]
    ring = [scalar_mul_base(s) for s in sks]
    sig, res["ring_sign"] = timed(lambda: clsag.sign(sks[3], 3, ring, msg, rho_t, rho_e), reps)
    ok, res["ring_verify"] = timed(lambda: clsag.verify_with_scopes(sig, msg, rho_t, rho_e), reps)
    assert ok
    res["ring_sign"]["bytes"] = wire_size(sig)
    res["ring_sign"]["ring_size"] = ring_size

    # Ring-size scaling of the ring signature (linear in n by construction)
    res["ring_scaling"] = {}
    for n in ring_sizes:
        sks_n = [Scalar.random() for _ in range(n)]
        ring_n = [scalar_mul_base(s) for s in sks_n]
        sig_n, tp = timed(lambda: clsag.sign(sks_n[0], 0, ring_n, msg, rho_t, rho_e), max(1, reps // 4))
        ok, tv = timed(lambda: clsag.verify_with_scopes(sig_n, msg, rho_t, rho_e), max(1, reps // 4))
        assert ok
        res["ring_scaling"][str(n)] = {"sign": tp, "verify": tv, "bytes": wire_size(sig_n)}

    # VRF self-sampling
    vo, res["vrf_eval"] = timed(lambda: vrf.evaluate(sks[3], ring[3], alpha), reps)
    ok, res["vrf_verify"] = timed(lambda: vrf.verify(vo, ring[3], alpha), reps)
    assert ok
    res["vrf_eval"]["bytes"] = wire_size(vo)

    # Cross-component consistency proof R_cons (V4)
    # R_cons (escrow encrypts the signer's key; statement = key images + escrow)
    tx = b"r_cons:bench"
    _pkt = scalar_mul_base(Scalar.random())
    _e = Scalar.random()
    _ct = _enc(ring[3], _pkt, ephemeral=_e)
    rc, res["rcons_prove"] = timed(lambda: prove_consistency(sks[3], _e, sig.key_image_round, sig.key_image_epoch,
                                                             _ct, rho_t, rho_e, _pkt, tx), reps)
    ok, res["rcons_verify"] = timed(lambda: verify_consistency(rc, sig.key_image_round, sig.key_image_epoch,
                                                               _ct, rho_t, rho_e, _pkt, tx), reps)
    assert ok
    res["rcons_prove"]["bytes"] = wire_size(rc)

    # Committee key generation (Pedersen DKG, no dealer) and identity escrow
    ids = list(range(1, n_c + 1))

    def _dkg():
        cs = [generate_contribution(h, t, ids) for h in ids]
        pk, shares = finalize(cs, ids)
        return cs, pk, shares
    (contribs, pk_trace, shares), res["dkg_total"] = timed(_dkg, max(1, reps // 5))
    res["dkg_total"].update({"n_c": n_c, "t": t})
    pk_shares = {i: pk_share_for(i, contribs) for i in ids}
    ct, res["escrow_encrypt"] = timed(lambda: eg.encrypt(ring[3], pk_trace), reps)
    res["escrow_encrypt"]["bytes"] = wire_size(ct)

    # Threshold opening: t partial decryptions with Chaum-Pedersen proofs
    ptx = b"open:bench"
    pd, res["opening_partial"] = timed(lambda: eg.compute_partial(ct, shares[1], pk_shares[1], ptx), reps)
    ok, res["opening_partial_verify"] = timed(lambda: eg.verify_partial(pd, ct, pk_shares[1], ptx), reps)
    assert ok
    res["opening_partial"]["bytes"] = wire_size(pd)
    partials = [eg.compute_partial(ct, shares[i], pk_shares[i], ptx) for i in ids[:t]]
    pt, res["opening_combine"] = timed(lambda: eg.combine_partials(ct, partials), reps)
    assert pt == ring[3]

    # Proactive resharing to a new committee (PK_trace unchanged)
    new_ids = list(range(101, 101 + n_c))
    _, res["reshare_total"] = timed(lambda: reshare_verifiable(shares, t, new_ids), max(1, reps // 5))

    # Bit-decomposition range proofs (the building block for the wraparound tests)
    res["range_proof"] = {}
    for nb in range_bits:
        val = (1 << (nb - 1)) + 12345 % (1 << (nb - 1))
        (rp, _), tp = timed(lambda: rangeproof.prove_range(val, nb), reps)
        ok, tv = timed(lambda: rangeproof.verify_range(rp), reps)
        assert ok
        res["range_proof"][str(nb)] = {"prove": tp, "verify": tv, "bytes": wire_size(rp)}

    # Hidden-sketch norm proof (V3): per-coordinate commitments + square proofs
    import random
    rng = random.Random(0)
    res["sketch_norm_proof"] = {}
    for m in sketch_ms:
        y = [rng.randint(-2**20, 2**20) for _ in range(m)]
        bound = sum(v * v for v in y)
        r_reps = max(1, reps // 10)
        (sc, _, _), tp = timed(lambda: commit_sketch(y, b"norm:bench"), r_reps)
        ok, tv = timed(lambda: verify_sketch_commitment(sc, b"norm:bench", bound), r_reps)
        assert ok
        res["sketch_norm_proof"][str(m)] = {"prove": tp, "verify": tv, "bytes": wire_size(sc),
                                            "bytes_per_coordinate": wire_size(sc) / m}
    # Wraparound tests (V3's binding of the sketch to small integers):
    # n_tests range proofs + Schnorr bindings, weights derived after the
    # commitments. Model dimension of tiny_cnn+MNIST fixes the window.
    from crypto import norm_proof as NP
    from crypto.rangeproof import prove_range, verify_range, recompose_commitment
    res["wraparound"] = {}
    m_w = wrap_m
    y = [rng.randint(-2**10, 2**10) for _ in range(m_w)]
    tx = b"norm:bench-wrap"
    sc, y_bl, _ = commit_sketch(y, tx)
    for n_tests in wrap_tests:
        weights = NP.subset_sum_challenge(seed=NP.wraparound_seed(b"sigma", sc, tx), m=m_w, n_tests=n_tests)
        window = NP.wraparound_window(m_w, wrap_model_dim, 1.0 / 3.0, 16)
        n_bits = max(8, (2 * window + 2).bit_length())

        def _prove():
            out = []
            for j, w in enumerate(weights):
                s = sum(wi * yi for wi, yi in zip(w, y))
                rp, ab = prove_range(s + window, n_bits)
                out.append((rp, NP.prove_wraparound_binding(y, y_bl, w, window, tx + bytes([j]),
                                                            recompose_commitment(rp), ab)))
            return out

        def _verify_single(pf):
            return all(verify_range(rp) and NP.verify_wraparound_binding(
                recompose_commitment(rp), bp, w, sc.y_commitments, window, tx + bytes([j]))
                for j, ((rp, bp), w) in enumerate(zip(pf, weights)))

        def _verify(pf):          # what fl/server.py runs since 2026-12-06
            if not all(verify_range(rp) for rp, _ in pf):
                return False
            return NP.verify_wraparound_bindings_batch(
                [recompose_commitment(rp) for rp, _ in pf], [bp for _, bp in pf], weights,
                sc.y_commitments, window, [tx + bytes([j]) for j in range(len(pf))])
        pf, tp = timed(_prove, 1)
        ok, tv = timed(lambda: _verify(pf), 1)
        assert ok
        ok1, tv1 = timed(lambda: _verify_single(pf), 1)
        assert ok1
        res["wraparound"][str(n_tests)] = {"prove": tp, "verify": tv, "verify_unbatched": tv1,
                                           "bytes": wire_size([list(x) for x in pf]),
                                           "n_bits": n_bits, "m": m_w, "soundness_bits_per_attempt": n_tests}
    return res


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count(),
           "group_backend": backend_name()}
    try:
        import torch
        env["cuda"] = torch.cuda.is_available()
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        env["cuda"] = None
    return env


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="tiny sizes; correctness only")
    ap.add_argument("--out", default="results/microbench.json")
    a = ap.parse_args(argv)
    if a.quick:
        cfg = dict(reps=2, ring_size=5, range_bits=[8], sketch_ms=[8], n_c=4, t=3, ring_sizes=[3],
                   wrap_tests=[2], wrap_model_dim=100, wrap_m=8)
    else:
        cfg = dict(reps=a.reps, ring_size=50, range_bits=[16, 32, 64],
                   sketch_ms=[1024, 2048, 4096, 8192, 16384], n_c=10, t=7,
                   ring_sizes=[10, 25, 50, 100, 200], wrap_tests=[8, 40], wrap_model_dim=20586)
    out = {"environment": environment(), "config": cfg, "results": bench(**cfg)}
    if out["environment"]["group_backend"] != "rbcl":
        out["warning"] = "non-rbcl group backend: timings are not representative and must not be reported"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
