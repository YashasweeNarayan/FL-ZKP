"""Analytical proof-size comparison between JANUS-FL's implemented
Sigma-protocol proofs and the published sizes of Bulletproofs, PLONK and
Groth16 for the same statements. Added 2026-12-05 (FIX.md "proof-system
comparison").

Only SIZES are computed here, and only from formulas stated in the
original papers (verified 2026-12-05 against the papers themselves):

  Bulletproofs (Buenz et al., IEEE S&P 2018; full version ePrint 2017/1066)
    single range proof, n bits ......... 2*ceil(log2 n) + 4 G  +  5 Zp   (sec. 4.2)
    aggregated, m values of n bits ..... 2*ceil(log2 nm) + 4 G +  5 Zp   (sec. 4.3)
    arithmetic circuit, N mult. gates .. 2*ceil(log2 N) + 9 G  +  6 Zp   (sec. 5.2)
      (the sec. 5 introduction says "2 log2 N + 13 elements"; sec. 5.2's
      itemised count, 15 + 2 log2 N, is the one used here)
  PLONK (Gabizon, Williamson, Ciobotaru, ePrint 2019/953)
    any circuit ........................ 9 G1 + 6 Fr
  Groth16 (Groth, EUROCRYPT 2016)
    any circuit ........................ 2 G1 + 1 G2

Element sizes (compressed): ristretto255 point / scalar 32 B; BN254 G1 32 B,
G2 64 B, Fr 32 B; BLS12-381 G1 48 B, G2 96 B, Fr 32 B.

Timing is NOT modelled: published prover/verifier times come from other
hardware and implementations, and are quoted in the paper with their
source, never mixed with this repository's measurements.

The comparison is per statement JANUS-FL actually proves:
  * the 64-bit range proof (bit decomposition, CDS OR-proofs);
  * V3, the hidden-sketch norm bound over an m-coordinate sketch. In every
    alternative the m per-coordinate Pedersen commitments C_{y_i} are KEPT,
    because F7e's aggregate sketch check multiplies them across clients;
    what an alternative replaces is the m square-commitments and m
    square proofs. The SNARK rows assume the circuit takes the C_{y_i} as
    public inputs, which in practice needs a commit-and-prove adapter
    (e.g. LegoSNARK) -- an extra cost not counted here, so the SNARK rows
    are lower bounds.
"""
from __future__ import annotations

import json
import math
import sys

RISTRETTO = {"G": 32, "Zp": 32}
BN254 = {"G1": 32, "G2": 64, "Fr": 32}
BLS12_381 = {"G1": 48, "G2": 96, "Fr": 32}


def _clog2(x: int) -> int:
    return math.ceil(math.log2(x))


# ---- this repository's proofs (must match tools/proof_microbench.py) ------

def ours_range_proof_bytes(n_bits: int) -> int:
    """Per bit: commitment C_i (1 G) + CDS OR-proof (R0, R1 = 2 G; s0, s1, c0 = 3 Zp)."""
    return n_bits * (3 * RISTRETTO["G"] + 3 * RISTRETTO["Zp"])


def ours_norm_proof_bytes(m: int, v_bytes: int = 8) -> int:
    """Per coordinate: C_{y_i}, C_{y_i^2} (2 G) + square proof (D, E = 2 G; u, v1, v2 = 3 Zp);
    plus the public v and the aggregate blinding (1 Zp)."""
    per = 4 * RISTRETTO["G"] + 3 * RISTRETTO["Zp"]
    return m * per + v_bytes + RISTRETTO["Zp"]


def ours_norm_commitments_only_bytes(m: int) -> int:
    """The part every alternative keeps: m commitments C_{y_i}."""
    return m * RISTRETTO["G"]


# ---- published systems ------------------------------------------------------

def bp_range_bytes(n_bits: int, m_values: int = 1) -> int:
    return (2 * _clog2(n_bits * m_values) + 4) * RISTRETTO["G"] + 5 * RISTRETTO["Zp"]


def bp_circuit_bytes(n_mult_gates: int) -> int:
    return (2 * _clog2(n_mult_gates) + 9) * RISTRETTO["G"] + 6 * RISTRETTO["Zp"]


def plonk_bytes(curve=BN254) -> int:
    return 9 * curve["G1"] + 6 * curve["Fr"]


def groth16_bytes(curve=BN254) -> int:
    return 2 * curve["G1"] + curve["G2"]


def norm_alternatives(m: int, slack_bits: int = 64) -> dict:
    """V3 statement: sum_i y_i^2 <= bound, y committed coordinate-wise.
    Bulletproofs: an m-gate circuit for the squares + one range proof on
    (bound - sum) -- both over ristretto255, so the same group as ours."""
    keep = ours_norm_commitments_only_bytes(m)
    return {
        "m": m,
        "ours_sigma": ours_norm_proof_bytes(m),
        "bulletproofs_circuit_plus_range": keep + bp_circuit_bytes(m) + bp_range_bytes(slack_bits),
        "plonk_bn254_lower_bound": keep + plonk_bytes(BN254),
        "plonk_bls12_381_lower_bound": keep + plonk_bytes(BLS12_381),
        "groth16_bn254_lower_bound": keep + groth16_bytes(BN254),
        "groth16_bls12_381_lower_bound": keep + groth16_bytes(BLS12_381),
        "kept_commitments": keep,
    }


def table(sketch_ms=(1024, 2048, 4096, 8192, 16384), range_bits=(16, 32, 64)) -> dict:
    return {
        "range_proof": [{"n_bits": n, "ours_sigma": ours_range_proof_bytes(n),
                         "bulletproofs": bp_range_bytes(n),
                         "plonk_bn254": plonk_bytes(BN254), "groth16_bn254": groth16_bytes(BN254)}
                        for n in range_bits],
        "norm_proof": [norm_alternatives(m) for m in sketch_ms],
    }


if __name__ == "__main__":
    json.dump(table(), sys.stdout, indent=1)
    print()
