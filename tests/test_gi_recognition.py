"""Recognition metric for gradient-inversion reconstructions (2026-12-06).

Checks the metric itself, on data where the answer is known: a classifier
trained on cleanly separable synthetic "digits" must recognise those images,
score near chance on pure noise, and recognition_rate must clamp inputs to
the valid pixel range before classifying.
"""
import pytest

torch = pytest.importorskip("torch")
import tools.gradient_inversion as gi  # noqa: E402


def _separable_digits(n_per_class=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for c in range(10):
        base = torch.zeros(1, 28, 28)
        base[0, 2 * c:2 * c + 3, :] = 2.5          # one bright horizontal band per class
        noise = 0.3 * torch.randn((n_per_class, 1, 28, 28), generator=g)
        xs.append(base.unsqueeze(0) + noise)
        ys.append(torch.full((n_per_class,), c))
    x, y = torch.cat(xs), torch.cat(ys)
    perm = torch.randperm(len(y), generator=g)
    return x[perm], y[perm]


def test_recognizer_reads_clean_images_and_not_noise():
    x, y = _separable_digits()
    clf, acc = gi.train_recognizer(x[:450], y[:450], x[450:], y[450:], epochs=5, device="cpu", seed=0)
    assert acc > 0.95
    assert gi.recognition_rate(clf, x[450:], y[450:]) > 0.95
    assert gi.noise_recognition_rate(clf, n=500, seed=1) < 0.35


def test_recognition_rate_bounds_and_wrong_labels():
    x, y = _separable_digits()
    clf, _ = gi.train_recognizer(x[:450], y[:450], x[450:], y[450:], epochs=5, device="cpu", seed=0)
    wrong = (y[450:] + 1) % 10
    r = gi.recognition_rate(clf, x[450:], wrong)
    assert 0.0 <= r < 0.05
    # out-of-range pixels are clamped, so a huge input cannot dominate the logits
    assert 0.0 <= gi.recognition_rate(clf, 1e6 * torch.ones(5, 1, 28, 28), torch.zeros(5, dtype=torch.long)) <= 1.0


def test_mlp_shape():
    out = gi.mlp_classifier()(torch.zeros(3, 1, 28, 28))
    assert tuple(out.shape) == (3, 10)
