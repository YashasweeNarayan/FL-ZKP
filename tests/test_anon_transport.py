"""fl/anon_transport.py: payloads cross the real crypto/mixnet.py code
(3-hop onion, peel + permute per hop) and come out intact, unlabeled and
reordered. Uses tests/_fake_nacl.py only when pynacl is missing."""
import os
import pickle
import random
import sys
from dataclasses import dataclass, field

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fake_nacl  # noqa: E402

_fake_nacl.install()

from fl import anon_transport as at  # noqa: E402


def _payloads(n, rng, lo=5_000, hi=20_000):
    return [os.urandom(rng.randint(lo, hi)) for _ in range(n)]


def test_fragment_reassemble_roundtrip_any_order():
    rng = random.Random(1)
    cap = at.fragment_capacity()
    ps = _payloads(6, rng)
    n = max(-(-len(p) // cap) for p in ps)
    frs = [f for p in ps for f in at.fragment(p, n, cap)]
    rng.shuffle(frs)
    got = at.reassemble(frs)
    assert sorted(got) == sorted(ps)


def test_every_client_emits_the_same_number_of_identical_size_cells():
    rng = random.Random(2)
    cascade = at.MixCascade.fresh()
    ps = _payloads(4, rng, lo=100, hi=30_000)
    cap = at.fragment_capacity()
    n = max(-(-len(p) // cap) for p in ps)
    per_client = [cascade.wrap(at.fragment(p, n, cap)) for p in ps]
    assert {len(c) for c in per_client} == {n}
    assert {len(cell) for c in per_client for cell in c} == {cascade.cell_size}


def test_send_batch_delivers_every_payload_intact_and_unordered():
    rng = random.Random(3)
    cascade = at.MixCascade.fresh()
    ps = _payloads(8, rng)
    got, stats = at.send_batch(ps, cascade, rng)
    assert sorted(got) == sorted(ps)
    assert got != ps                     # order is not the clients' order (8! orders; fixed seed)
    assert stats.cells_total == 8 * stats.fragments_per_client


def test_a_cell_routed_to_the_wrong_node_is_refused():
    rng = random.Random(4)
    cascade = at.MixCascade.fresh()
    other = at.MixCascade.fresh()
    cells = other.wrap(at.fragment(b"x" * 100, 1, at.fragment_capacity()))
    with pytest.raises(Exception):
        cascade.run(cells, rng)


def test_incomplete_message_is_rejected():
    cap = at.fragment_capacity()
    frs = at.fragment(os.urandom(3 * cap), 3, cap)
    with pytest.raises(ValueError):
        at.reassemble(frs[:2])


@dataclass
class _Sub:
    commitment: bytes
    was_sampled: bool = False
    _secret_q: object = field(default=None)
    _secret_blinding: object = field(default=None)


def test_public_copy_drops_every_secret_field():
    s = _Sub(b"c", True, np.arange(3), 7)
    pub = at._public_copy(s, drop_fields=("was_sampled",))
    assert pub.commitment == b"c" and pub.was_sampled is None
    assert pub._secret_q is None and pub._secret_blinding is None
    assert s._secret_q is not None       # original untouched


def test_allowlist_unpickler_accepts_numpy_and_refuses_arbitrary_callables():
    ok = pickle.dumps((np.arange(5, dtype=np.int64), {"a": [1, 2]}))
    arr, d = at.safe_loads(ok)
    assert arr.tolist() == [0, 1, 2, 3, 4] and d == {"a": [1, 2]}

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    with pytest.raises(pickle.UnpicklingError):
        at.safe_loads(pickle.dumps(Evil()))
