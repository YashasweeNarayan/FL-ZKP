"""Anonymous submission transport: every client payload crosses the 3-hop
onion mix cascade (crypto/mixnet.py) before the server sees it
(ARCHITECTURE.md §2.3). Added 2026-12-05 (FIX.md "Mixnet in the round
loop").

What this module does, per protocol phase (phase 1 = commitments and
signatures, phase 2 = norm/consistency proofs after the sketch seed is
revealed):

  1. Each client serializes ONLY the public part of its submission
     (`public_phase1_bytes` / `public_phase2_bytes`) -- every
     `_secret_*` field is dropped, so nothing the server should not see
     can ride along by accident.
  2. The payload is split into fixed-size fragments. Every payload in the
     batch is padded to the same fragment count, so all clients emit the
     same number of identical-size cells.
  3. Each fragment is onion-wrapped for the round's 3 mix nodes
     (`build_onion`). Fragments carry a random 16-byte message id, not a
     sender identity.
  4. Each mix node peels its layer off the whole batch and forwards the
     batch in a fresh random order.
  5. The server reassembles messages by message id and deserializes them
     with an allowlisting unpickler. It receives an unordered list of
     submissions with no sender labels.

Phase-2 messages are matched to phase-1 messages by the update
commitment c_k, which both phases bind (the phase-2 proofs' transcripts
start with c_k), so the server can pair them without any identity.

What this does NOT model, stated plainly:
  * real network timing and batching windows (a single-process
    simulation has no network);
  * re-padding of peeled cells at each hop (an on-the-wire concern only;
    see `crypto.mixnet.peel_layer`);
  * the unmasking round of secure aggregation. Cancelling the pairwise
    masks of a REJECTED submission requires the surviving clients to
    release their pairwise seeds with its author, which identifies that
    author as a set member to the server. The round loop therefore keeps
    a harness-only map from commitment to sender, used solely to drive
    that simulated unmasking round and to label results for evaluation;
    see `fl/round_loop.py`.
"""
from __future__ import annotations

import io
import os
import pickle
import random
from dataclasses import dataclass, fields

from crypto.mixnet import (
    CELL_SIZE, WRAP_OVERHEAD, LEN_PREFIX, MixKeypair, build_onion, final_payload, peel_layer,
)

N_HOPS = 3
MSG_ID_BYTES = 16
FRAG_HEADER = MSG_ID_BYTES + 4 + 4          # msg_id | index | total


def fragment_capacity(cell_size: int = CELL_SIZE, n_hops: int = N_HOPS) -> int:
    """Bytes of payload one fragment can carry inside one onion cell.
    `build_onion` reserves n_hops * WRAP_OVERHEAD plus its own inner
    length prefix; the fragment header comes out of what is left."""
    return cell_size - n_hops * WRAP_OVERHEAD - LEN_PREFIX - FRAG_HEADER


# ---------------------------------------------------------------------------
# Public-only serialization
# ---------------------------------------------------------------------------

_ALLOWED_MODULE_PREFIXES = ("crypto.", "fl.", "numpy", "builtins", "collections", "copyreg", "_codecs")


class _AllowlistUnpickler(pickle.Unpickler):
    """Server-side deserializer for client payloads: only classes from this
    project's own crypto/fl packages and numpy/builtins may be built, so a
    malicious payload cannot instantiate arbitrary callables."""

    def find_class(self, module, name):
        if module == "builtins" and name in ("eval", "exec", "compile", "open", "__import__", "getattr"):
            raise pickle.UnpicklingError(f"refused builtins.{name}")
        if not module.startswith(_ALLOWED_MODULE_PREFIXES) and module not in ("numpy",):
            raise pickle.UnpicklingError(f"refused class {module}.{name}")
        return super().find_class(module, name)


def safe_loads(data: bytes):
    return _AllowlistUnpickler(io.BytesIO(data)).load()


def _public_copy(obj, drop_fields: tuple = ()):
    """A shallow copy of a dataclass with every `_secret*` field (and any
    explicitly dropped field) set to None."""
    kwargs = {}
    for f in fields(obj):
        if f.name.startswith("_secret") or f.name in drop_fields:
            kwargs[f.name] = None
        else:
            kwargs[f.name] = getattr(obj, f.name)
    return type(obj)(**kwargs)


def public_phase1_bytes(phase1, masked_vector) -> bytes:
    """What a client actually transmits in phase 1: the public submission
    fields, plus its masked update vector q_k + m_k (which secure
    aggregation sends to the server by design). `was_sampled` (b_k) is
    private and dropped."""
    pub = _public_copy(phase1, drop_fields=("was_sampled",))
    return pickle.dumps((pub, masked_vector), protocol=pickle.HIGHEST_PROTOCOL)


def public_phase2_bytes(phase2) -> bytes:
    return pickle.dumps(_public_copy(phase2), protocol=pickle.HIGHEST_PROTOCOL)


# ---------------------------------------------------------------------------
# Fragmentation
# ---------------------------------------------------------------------------

def fragment(payload: bytes, n_fragments: int, cap: int) -> list[bytes]:
    """Split one payload into exactly `n_fragments` fragments under one fresh
    random message id. Fragments beyond the payload's own length carry
    zero data bytes (padding), so every client in a batch can emit the
    same number of cells."""
    if len(payload) > n_fragments * cap:
        raise ValueError(f"payload {len(payload)} B does not fit in {n_fragments} fragments of {cap} B")
    msg_id = os.urandom(MSG_ID_BYTES)
    out = []
    for i in range(n_fragments):
        chunk = payload[i * cap:(i + 1) * cap]
        out.append(msg_id + i.to_bytes(4, "big") + n_fragments.to_bytes(4, "big") + chunk)
    return out


def reassemble(fragments: list[bytes]) -> list[bytes]:
    """Group fragments by message id, order them by index, concatenate.
    Returns the messages in an order unrelated to any sender."""
    groups: dict[bytes, dict[int, bytes]] = {}
    totals: dict[bytes, int] = {}
    for fr in fragments:
        mid = fr[:MSG_ID_BYTES]
        idx = int.from_bytes(fr[MSG_ID_BYTES:MSG_ID_BYTES + 4], "big")
        total = int.from_bytes(fr[MSG_ID_BYTES + 4:FRAG_HEADER], "big")
        if totals.setdefault(mid, total) != total:
            raise ValueError("inconsistent fragment count within one message")
        if idx in groups.setdefault(mid, {}):
            raise ValueError("duplicate fragment")
        groups[mid][idx] = fr[FRAG_HEADER:]
    messages = []
    for mid, parts in groups.items():
        if len(parts) != totals[mid]:
            raise ValueError(f"message incomplete: {len(parts)}/{totals[mid]} fragments")
        messages.append(b"".join(parts[i] for i in range(totals[mid])))
    return messages


# ---------------------------------------------------------------------------
# The cascade
# ---------------------------------------------------------------------------

@dataclass
class MixCascade:
    """One round's 3 mix nodes. In deployment nodes are rotated per round
    using public randomness from the bulletin board; here a fresh cascade
    per round plays that role."""
    nodes: list
    addresses: list
    cell_size: int = CELL_SIZE

    @staticmethod
    def fresh(n_hops: int = N_HOPS, cell_size: int = CELL_SIZE) -> "MixCascade":
        return MixCascade([MixKeypair.generate() for _ in range(n_hops)],
                          [f"mix{i + 1}" for i in range(n_hops)], cell_size)

    def wrap(self, fragments: list[bytes]) -> list[bytes]:
        pks = [n.public_key for n in self.nodes]
        return [build_onion(fr, pks, self.addresses, cell_size=self.cell_size) for fr in fragments]

    def run(self, cells: list[bytes], rng: random.Random) -> list[bytes]:
        """Every node peels the whole batch, then permutes it. Returns the
        plaintext fragments as the server receives them."""
        batch = list(cells)
        for hop, node in enumerate(self.nodes):
            nxt = []
            expected = self.addresses[hop + 1] if hop + 1 < len(self.nodes) else "__SERVER__"
            for cell in batch:
                addr, inner = peel_layer(cell, node)
                if addr != expected:
                    raise ValueError(f"cell routed to {addr!r}, expected {expected!r}")
                nxt.append(inner)
            rng.shuffle(nxt)
            batch = nxt
        return [final_payload(c) for c in batch]


@dataclass
class TransportStats:
    payload_bytes_max: int = 0
    fragments_per_client: int = 0
    cells_total: int = 0
    wire_bytes_per_client: int = 0
    seconds: float = 0.0


def send_batch(payloads: list[bytes], cascade: MixCascade, rng: random.Random) -> tuple[list[bytes], TransportStats]:
    """Clients' payloads in, the server's unordered reassembled messages out.
    `payloads` order is the clients' order; the output order is not."""
    import time
    t0 = time.time()
    cap = fragment_capacity(cascade.cell_size, len(cascade.nodes))
    n_frag = max(1, max(-(-len(p) // cap) for p in payloads))
    cells = []
    for p in payloads:
        cells.extend(cascade.wrap(fragment(p, n_frag, cap)))
    rng.shuffle(cells)       # arrival order at hop 1 carries no meaning either
    delivered = cascade.run(cells, rng)
    messages = reassemble(delivered)
    stats = TransportStats(
        payload_bytes_max=max(len(p) for p in payloads),
        fragments_per_client=n_frag,
        cells_total=len(cells),
        wire_bytes_per_client=n_frag * cascade.cell_size,
        seconds=time.time() - t0,
    )
    return messages, stats
