"""Per-component wall-clock accounting for the overhead cost ladder
(2026-12-06). Hot paths call `add(name, t0)` with `t0 = now()` taken
before the block; nothing is printed or stored per call beyond two dict
updates, so the overhead is a few hundred nanoseconds per block.

The cost ladder in notebooks/RUN_OVERHEAD_LADDER_*.ipynb reads
`snapshot()` after each round. Component names, by layer:

  local training ............ client.train
  + masking (secure agg) .... client.quantize_mask, server.unmask
  + ring signature/escrow ... client.vrf, client.commit_ck, client.escrow,
                              client.ring_sign, client.rcons_prove,
                              server.V1, server.V2, server.V4_V6
  + norm proof .............. client.sketch, client.norm_commit,
                              client.wraparound_prove, client.blinding_mask,
                              server.V3_sketch, server.V3_wraparound,
                              server.F7e
  full system ............... everything above + server.V5 + the rest of
                              the round (bookkeeping, evidence, transport)
"""
from __future__ import annotations

import collections
import time

now = time.perf_counter
_T = collections.defaultdict(float)
_N = collections.defaultdict(int)


def add(name: str, t0: float) -> None:
    _T[name] += now() - t0
    _N[name] += 1


def snapshot(reset: bool = True) -> dict:
    out = {k: {"seconds": _T[k], "calls": _N[k]} for k in sorted(_T)}
    if reset:
        _T.clear()
        _N.clear()
    return out
