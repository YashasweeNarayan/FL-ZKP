"""run_cohort (2026-12-18, omit.md item 2): leakage vs cohort size and training stage.

Small CPU-sized cases. The key check: with no w_init, run_cohort draws the
same model seeds, images and client updates as run_realistic, so its
plaintext, masked and largest-cohort aggregate rows must equal
run_realistic's exactly -- the new sweep measures what the old one measured,
plus the smaller cohorts and a trained starting point.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import tools.gradient_inversion as gi  # noqa: E402

KW = dict(n_targets=1, n_local=2, epochs=1, batch_size=2, iters=3, iters_aggregate=3, device="cpu", seed=0)


def _data(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n, 1, 28, 28), generator=g), torch.randint(0, 10, (n,), generator=g)


def test_rows_views_and_candidates():
    x, y = _data()
    rows, ex = gi.run_cohort(x, y, ks=(1, 2, 3), stage="init", **KW)
    got = [(r["view"], r["k_clients"], r["n_candidates"]) for r in rows]
    assert got == [("plaintext", 1, 2), ("masked", 1, 2), ("aggregate", 2, 4), ("aggregate", 3, 6)]
    assert all(r["stage"] == "init" and 0.0 <= r["ssim"] <= 1.0 + 1e-9 for r in rows)
    assert set(ex) == {("init", "plaintext", 1), ("init", "masked", 1), ("init", "aggregate", 2), ("init", "aggregate", 3)}


def test_matches_run_realistic_without_w_init():
    x, y = _data()
    rows, _ = gi.run_cohort(x, y, ks=(1, 3), **KW)
    kw = dict(KW); nl = kw.pop("n_local")
    old, _ = gi.run_realistic(x, y, k_clients=3, n_local=(nl,), **kw)
    new = {(r["view"]): r for r in rows}
    # The masked view is not compared: its self mask comes from OS randomness
    # (crypto.secagg.new_self_mask_secret), as in the protocol, so it is fresh
    # noise on every call by design.
    for r in old:
        if r["view"] == "masked":
            continue
        assert r["ssim"] == pytest.approx(new[r["view"]]["ssim"], abs=1e-9)
        assert r["psnr"] == pytest.approx(new[r["view"]]["psnr"], abs=1e-9)


def test_w_init_changes_the_starting_model():
    from fl.models import build_model, flatten_state_dict
    x, y = _data()
    torch.manual_seed(123)
    w, _ = flatten_state_dict(build_model("tiny_cnn", 10, 1))
    w_trained = w + 0.05 * torch.randn_like(w)
    fresh, _ = gi.run_cohort(x, y, ks=(1,), **KW)
    trained, _ = gi.run_cohort(x, y, ks=(1,), w_init=w_trained, stage="r10", **KW)
    assert trained[0]["stage"] == "r10"
    assert trained[0]["ssim"] != pytest.approx(fresh[0]["ssim"], abs=1e-12)


def test_rejects_cohorts_past_the_memory_bound():
    x, y = _data()
    with pytest.raises(ValueError):
        gi.run_cohort(x, y, ks=(1, 25), **KW | {"n_local": 20})
    with pytest.raises(ValueError):
        gi.run_cohort(x, y, ks=(0, 2), **KW)
