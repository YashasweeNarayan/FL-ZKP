"""Gradient-inversion attack against what a JANUS-FL server actually
observes (ARCHITECTURE.md attack A6). Added 2026-12-05.

Question answered: can a malicious server reconstruct a client's
training images from what it receives?

Three server views of the same client batch are attacked with the same
optimiser, so the only variable is what the server sees:

  plaintext   the client's raw update (plain FedAvg / FedSGD) -- the
              baseline that published attacks break;
  masked      the client's double-masked, quantized vector q_k + m_k as
              JANUS-FL transmits it (crypto/secagg.py masks, fl/client.py
              quantization), dequantized as the server would;
  aggregate   the unmasked sum of K clients' updates (what V5 publishes);
              the target client's batch is one of K batches inside it.

Attacker strength (all choices favour the attacker): white-box model at a
known weights state; labels of the target batch known; single local step
(the update is one gradient, as in FedSGD) instead of JANUS-FL's 5 local
epochs, which is known to make inversion harder; best-match scoring (each
target image is scored against its closest reconstruction).

Attacks: Inverting Gradients (cosine distance + total variation, Adam)
and DLG (L2 gradient matching, L-BFGS). Each is run against two models:
the deployed tiny_cnn (ReLU, GroupNorm) and the sigmoid LeNet used in the
DLG paper, an attacker-friendly upper bound on leakage.

Metrics on de-normalised [0,1] images: MSE, PSNR, and SSIM when
scikit-image is installed. Reported as mean and std over target batches.

TORCH-DEPENDENT; run on Kaggle (notebooks/RUN_FIX_GRADIENT_INVERSION.ipynb).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def _torch():
    import torch
    return torch


def lenet_sigmoid(num_classes: int = 10):
    """The DLG paper's attack model: LeNet variant with sigmoid
    activations and no pooling (twice-differentiable everywhere)."""
    nn = _torch().nn
    return nn.Sequential(
        nn.Conv2d(1, 12, 5, padding=2, stride=2), nn.Sigmoid(),
        nn.Conv2d(12, 12, 5, padding=2, stride=2), nn.Sigmoid(),
        nn.Conv2d(12, 12, 5, padding=2, stride=1), nn.Sigmoid(),
        nn.Flatten(), nn.Linear(12 * 7 * 7, num_classes),
    )


def flat_grad(model, x, y):
    torch = _torch()
    loss = torch.nn.functional.cross_entropy(model(x), y)
    gs = torch.autograd.grad(loss, [p for p in model.parameters()])
    return torch.cat([g.reshape(-1) for g in gs]).detach()


def unflatten_like(model, vec):
    out, i = [], 0
    for p in model.parameters():
        n = p.numel()
        out.append(vec[i:i + n].view_as(p))
        i += n
    return out


def janus_masked_view(g_flat, n_peers: int = 49, quant_bits: int = 16, seed: int = 0):
    """What the server receives from one client: quantize as fl/client.py
    does, add the real pairwise + self masks from crypto/secagg.py, then
    dequantize the way a server would read any vector."""
    from crypto.secagg import P_MASK, new_self_mask_secret, pairwise_mask, self_mask, self_secret_bytes
    from fl.client import dequantize, quantize
    torch = _torch()
    rng = np.random.default_rng(seed)
    g = g_flat.double().cpu().numpy()
    q = quantize(g, bits=quant_bits)
    d = q.shape[0]
    rho = rng.bytes(16)
    m = np.zeros(d, dtype=q.dtype)
    for j in range(n_peers):
        m = np.mod(m + pairwise_mask(rng.bytes(32), rho, d, sign=1 if j % 2 else -1), P_MASK)
    m = np.mod(m + self_mask(self_secret_bytes(new_self_mask_secret()), rho, d), P_MASK)
    masked = np.mod(q + m, P_MASK)
    return torch.tensor(dequantize(masked, bits=quant_bits), dtype=g_flat.dtype, device=g_flat.device)


def _tv(x):
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def invert(model, target_flat, labels, n_images, method: str, iters: int, device, seed: int = 0):
    """Reconstruct `n_images` images whose gradient matches `target_flat`."""
    torch = _torch()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((n_images, 1, 28, 28), generator=gen).to(device).requires_grad_(True)
    target = unflatten_like(model, target_flat)
    params = list(model.parameters())

    def grad_of(xx):
        loss = torch.nn.functional.cross_entropy(model(xx), labels)
        return torch.autograd.grad(loss, params, create_graph=True)

    if method == "ig":
        opt = torch.optim.Adam([x], lr=0.1)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(iters * f) for f in (0.375, 0.625, 0.875)], gamma=0.1)
        for _ in range(iters):
            opt.zero_grad()
            gs = grad_of(x)
            num = sum((a * b).sum() for a, b in zip(gs, target))
            den = math.sqrt(1e-12) + torch.sqrt(sum((a * a).sum() for a in gs)) * torch.sqrt(sum((b * b).sum() for b in target))
            obj = 1 - num / den + 1e-4 * _tv(x)
            obj.backward()
            x.grad.sign_()
            opt.step()
            sched.step()
            with torch.no_grad():
                x.clamp_(-MNIST_MEAN / MNIST_STD, (1 - MNIST_MEAN) / MNIST_STD)
    elif method == "dlg":
        opt = torch.optim.LBFGS([x], lr=1.0, max_iter=20, history_size=100, line_search_fn="strong_wolfe")
        for _ in range(max(1, iters // 20)):
            def closure():
                opt.zero_grad()
                gs = grad_of(x)
                d = sum(((a - b) ** 2).sum() for a, b in zip(gs, target))
                d.backward()
                return d
            opt.step(closure)
    else:
        raise ValueError(method)
    return x.detach()


def _to_unit(x):
    return (x * MNIST_STD + MNIST_MEAN).clamp(0, 1)


def score(recon, truth):
    """Best-match metrics: every true image is scored against its closest
    reconstruction (attacker-favourable)."""
    r = _to_unit(recon).cpu().numpy()[:, 0]
    t = _to_unit(truth).cpu().numpy()[:, 0]
    try:
        from skimage.metrics import structural_similarity as ssim
    except Exception:
        ssim = None
    rows = []
    for ti in t:
        mses = [float(((ri - ti) ** 2).mean()) for ri in r]
        j = int(np.argmin(mses))
        mse = mses[j]
        psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
        s = float(ssim(r[j], ti, data_range=1.0)) if ssim else None
        rows.append((mse, psnr, s))
    mse, psnr, s = zip(*rows)
    return {"mse": float(np.mean(mse)), "psnr": float(np.mean(psnr)),
            "ssim": (float(np.mean(s)) if s[0] is not None else None)}


def run(images, labels, models=("tiny_cnn", "lenet_sigmoid"), batch_sizes=(1, 4), k_clients: int = 12,
        n_targets: int = 8, iters: int = 2000, methods=("ig", "dlg"), device=None, seed: int = 0,
        save_examples_to: str | None = None, recognizer=None, keep_all_examples: bool = False):
    """Runs the full grid; returns a list of result rows."""
    torch = _torch()
    from fl.models import build_model
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    rows, examples = [], {}
    for model_name in models:
        for B in batch_sizes:
            for t in range(n_targets):
                torch.manual_seed(seed + 1000 * t + B)
                model = (build_model("tiny_cnn", 10, 1) if model_name == "tiny_cnn" else lenet_sigmoid()).to(device)
                for p in model.parameters():
                    p.requires_grad_(True)
                idx = rng.choice(len(images), size=B * k_clients, replace=False)
                xs = images[idx].to(device)
                ys = labels[idx].to(device)
                x_t, y_t = xs[:B], ys[:B]                        # target client's batch
                g_target = flat_grad(model, x_t, y_t)
                views = {
                    "plaintext": (g_target, y_t, B),
                    "masked": (janus_masked_view(g_target, seed=seed + t), y_t, B),
                }
                g_sum = g_target.clone()
                for k in range(1, k_clients):
                    g_sum += flat_grad(model, xs[k * B:(k + 1) * B], ys[k * B:(k + 1) * B])
                # cross_entropy averages over the batch, so the sum of K batch-mean
                # gradients equals K times the gradient of the K*B-image batch mean:
                # rescale so the attacker matches the correct object.
                views["aggregate"] = (g_sum / k_clients, ys, B * k_clients)
                for view, (target, lab, n_img) in views.items():
                    for method in methods:
                        rec = invert(model, target, lab, n_img, method, iters, device, seed=seed + t)
                        m = score(rec, x_t)
                        row = {"model": model_name, "batch": B, "target": t, "view": view,
                               "method": method, "k_clients": k_clients, **m}
                        if recognizer is not None:
                            row["recognition"] = recognition_rate(recognizer, rec, lab)
                        rows.append(row)
                        if t == 0:
                            examples[(model_name, B, view, method)] = (rec[:B].cpu(), x_t.cpu())
                        if keep_all_examples:   # 2026-12-18: every target, for the paper's figure
                            examples[(model_name, B, view, method, t)] = (rec[:B].cpu(), x_t.cpu())
                        print(f"{model_name} B={B} t={t} {view:9s} {method}: "
                              f"PSNR={m['psnr']:.2f} dB MSE={m['mse']:.4f} SSIM={m['ssim']}")
    if save_examples_to:
        torch.save({str(k): v for k, v in examples.items()}, save_examples_to)
    return rows


def summarize(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["model"], r["batch"], r["view"], r["method"])].append(r)
    out = []
    for key, rs in sorted(g.items()):
        ps = [r["psnr"] for r in rs]
        ss = [r["ssim"] for r in rs if r["ssim"] is not None]
        out.append({"model": key[0], "batch": key[1], "view": key[2], "method": key[3], "n": len(rs),
                    "psnr_mean": float(np.mean(ps)), "psnr_std": float(np.std(ps)),
                    "ssim_mean": (float(np.mean(ss)) if ss else None),
                    "ssim_std": (float(np.std(ss)) if ss else None),
                    "mse_mean": float(np.mean([r["mse"] for r in rs])),
                    "recognition_mean": (float(np.mean([r["recognition"] for r in rs])) if "recognition" in rs[0] else None)})
    return out


# ---------------------------------------------------------------------------
# 2026-12-06 additions: chance-level baseline and the realistic setting.
# ---------------------------------------------------------------------------

def chance_baseline(images, n_candidates: int, trials: int = 500, seed: int = 0):
    """Best-match score of a target image against `n_candidates` UNRELATED
    real images (no attack at all). Best-match scoring over k candidates
    inflates scores as k grows, so an attack's score means something only
    above this floor, computed with the same k."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        idx = rng.choice(len(images), size=n_candidates + 1, replace=False)
        rows.append(score(images[idx[1:]], images[idx[:1]]))
    return {"n_candidates": n_candidates, "trials": trials,
            "psnr_mean": float(np.mean([r["psnr"] for r in rows])), "psnr_std": float(np.std([r["psnr"] for r in rows])),
            "ssim_mean": (float(np.mean([r["ssim"] for r in rows])) if rows[0]["ssim"] is not None else None),
            "ssim_std": (float(np.std([r["ssim"] for r in rows])) if rows[0]["ssim"] is not None else None)}


def real_client_delta(model, w_t, images, labels, lr: float, epochs: int, batch_size: int, seed: int):
    """The update JANUS-FL's client actually computes: fl/client.py's
    local_train_delta (E epochs of shuffled mini-batch SGD), unchanged."""
    from types import SimpleNamespace
    from fl.client import local_train_delta
    torch = _torch()
    d = local_train_delta(model, w_t, SimpleNamespace(images=images, labels=labels), lr, epochs, batch_size, seed=seed)
    return torch.as_tensor(np.asarray(d), dtype=torch.float32, device=images.device)


def _unrolled_delta(model, params0, x, y, lr, epochs, batch_size):
    """Differentiable simulation of `epochs` passes of mini-batch SGD on
    (x, y) from params0, in a FIXED batch order (the attacker cannot know
    the client's shuffle; with batch_size >= len(x) order does not matter)."""
    torch = _torch()
    from torch.func import functional_call
    names = [n for n, _ in model.named_parameters()]
    p = [p0.clone().requires_grad_(True) for p0 in params0]   # inner SGD differentiates w.r.t. the weights
    n = x.shape[0]
    for _ in range(epochs):
        for s in range(0, n, batch_size):
            out = functional_call(model, dict(zip(names, p)), (x[s:s + batch_size],))
            loss = torch.nn.functional.cross_entropy(out, y[s:s + batch_size])
            g = torch.autograd.grad(loss, p, create_graph=True)
            p = [pi - lr * gi for pi, gi in zip(p, g)]
    return torch.cat([(pi - p0).reshape(-1) for pi, p0 in zip(p, params0)])


def invert_fedavg(model, w_t, target_delta, labels_per_client, n_per_client, lr, epochs, batch_size,
                  iters, device, seed=0):
    """Inverting Gradients' FedAvg variant (Geiping et al. 2020, sec. 6):
    optimise dummy local datasets so that simulated local training
    reproduces the observed update (cosine distance + TV). With K entries
    in labels_per_client the target is the SUM of K clients' updates."""
    torch = _torch()
    model.load_state_dict(_state_from_flat(model, w_t))
    params0 = [p.detach().clone() for p in model.parameters()]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    K = len(labels_per_client)
    xs = [torch.randn((n_per_client, 1, 28, 28), generator=gen).to(device).requires_grad_(True) for _ in range(K)]
    opt = torch.optim.Adam(xs, lr=0.1)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(iters * f) for f in (0.375, 0.625, 0.875)], gamma=0.1)
    tnorm = target_delta.norm()
    for _ in range(iters):
        opt.zero_grad()
        sim = sum(_unrolled_delta(model, params0, x, y, lr, epochs, batch_size) for x, y in zip(xs, labels_per_client))
        obj = 1 - (sim * target_delta).sum() / (sim.norm() * tnorm + 1e-12) + 1e-4 * sum(_tv(x) for x in xs)
        obj.backward()
        for x in xs:
            x.grad.sign_()
        opt.step()
        sched.step()
        with torch.no_grad():
            for x in xs:
                x.clamp_(-MNIST_MEAN / MNIST_STD, (1 - MNIST_MEAN) / MNIST_STD)
    return torch.cat([x.detach() for x in xs])


def _state_from_flat(model, flat):
    out, i = {}, 0
    for name, p in model.state_dict().items():
        n = p.numel()
        out[name] = flat[i:i + n].view_as(p).to(p.dtype)
        i += n
    assert i == flat.numel(), "state_dict size mismatch"
    return out


def run_realistic(images, labels, n_targets: int = 4, k_clients: int = 12, n_local=(20,), epochs: int = 5,
                  batch_size: int = 20, lr: float = 0.01, iters: int = 1500, iters_aggregate: int = 600,
                  device=None, seed: int = 0, recognizer=None):
    """JANUS-FL's own client update (local_train_delta, E = 5, B = 20,
    lr = 0.01) attacked in three views -- the client's plaintext update,
    its masked update, and the sum of k_clients updates -- with the
    attacker simulating the same local training (labels known, attacker-
    favourable). n_local is each client's dataset size; the deployed runs
    use ~950 images per client, where unrolling 5 x 48 SGD steps on 950
    dummy images per client is computationally out of reach, so the
    realistic grid uses small local datasets (the attacker's best case)
    and reports what a larger one does to the plaintext attack only.
    """
    torch = _torch()
    from fl.models import build_model, flatten_state_dict
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    rows, examples = [], {}
    for nl in n_local:
        for t in range(n_targets):
            torch.manual_seed(seed + 100 * t + nl)
            model = build_model("tiny_cnn", 10, 1).to(device)
            w_t, _ = flatten_state_dict(model)
            idx = rng.choice(len(images), size=nl * k_clients, replace=False)
            xs, ys = images[idx].to(device), labels[idx].to(device)
            deltas = [real_client_delta(model, w_t, xs[k * nl:(k + 1) * nl], ys[k * nl:(k + 1) * nl],
                                        lr, epochs, batch_size, seed=seed + t * 1000 + k) for k in range(k_clients)]
            x_t = xs[:nl]
            views = {"plaintext": (deltas[0], [ys[:nl]], iters),
                     "masked": (janus_masked_view(deltas[0].double(), seed=seed + t).float(), [ys[:nl]], iters)}
            if nl * k_clients <= 480:
                views["aggregate"] = (sum(deltas), [ys[k * nl:(k + 1) * nl] for k in range(k_clients)], iters_aggregate)
            for view, (target, labs, its) in views.items():
                rec = invert_fedavg(model, w_t, target, labs, nl, lr, epochs, batch_size, its, device, seed=seed + t)
                m = score(rec, x_t)
                n_cand = rec.shape[0]
                row = {"setting": "realistic_fedavg", "n_local": nl, "epochs": epochs, "batch": batch_size,
                       "target": t, "view": view, "k_clients": k_clients, "n_candidates": n_cand, **m}
                if recognizer is not None:
                    # each reconstruction slot was optimised for a known label; does an
                    # INDEPENDENT classifier read that digit from the picture?
                    lab_all = torch.cat(labs)
                    row["recognition"] = recognition_rate(recognizer, rec, lab_all)
                    row["recognition_client0"] = recognition_rate(recognizer, rec[:nl], labs[0])
                rows.append(row)
                if t == 0:
                    examples[(nl, view)] = (rec[:8].cpu(), x_t[:8].cpu())
                print(f"realistic n_local={nl} t={t} {view:9s}: PSNR={m['psnr']:.2f} SSIM={m['ssim']}"
                      + (f" recognised={row['recognition']:.3f}" if recognizer is not None else ""))
    return rows, examples


def run_cohort(images, labels, w_init=None, ks=(1, 4, 12, 24), n_targets: int = 4, n_local: int = 20,
               epochs: int = 5, batch_size: int = 20, lr: float = 0.01, iters: int = 1500,
               iters_aggregate: int = 600, device=None, seed: int = 0, recognizer=None, stage: str = "init"):
    """2026-12-18 (omit.md item 2): how leakage of ONE client's real update
    falls as the server sums more clients, at a given training stage.

    Per target: one model state (w_init, e.g. the weights after 10 or 20
    rounds of a real run; None = a fresh initialisation, as run_realistic),
    max(ks) clients with n_local images each, their real local updates
    (local_train_delta, E epochs, batch B). Client 0 is the target in every
    view, so the views differ only in what the server sees:
      plaintext   client 0's update alone                      (k = 1)
      masked      client 0's masked update, as transmitted     (k = 1)
      aggregate   the sum of the first k clients' updates      (each k > 1)
    The attacker knows every label and inverts with Inverting Gradients'
    FedAvg variant (attacker-favourable, as run_realistic). Scores, as
    run_realistic: best-match SSIM of client 0's images over all k * n_local
    reconstructed slots (compare with chance_baseline(n_candidates)), and an
    independent classifier's recognition of client 0's slots
    (recognition_client0) and of all slots (recognition).
    """
    if any(k < 1 for k in ks) or n_local * max(ks) > 480:
        raise ValueError("ks must be >= 1 and n_local * max(ks) <= 480 (unrolled-inversion memory bound, as run_realistic)")
    torch = _torch()
    from fl.models import build_model, flatten_state_dict
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    K = max(ks)
    rows, examples = [], {}
    for t in range(n_targets):
        torch.manual_seed(seed + 100 * t + n_local)
        model = build_model("tiny_cnn", 10, 1).to(device)
        if w_init is not None:
            model.load_state_dict(_state_from_flat(model, w_init.to(device)))
        w_t, _ = flatten_state_dict(model)
        idx = rng.choice(len(images), size=n_local * K, replace=False)
        xs, ys = images[idx].to(device), labels[idx].to(device)
        deltas = [real_client_delta(model, w_t, xs[k * n_local:(k + 1) * n_local], ys[k * n_local:(k + 1) * n_local],
                                    lr, epochs, batch_size, seed=seed + t * 1000 + k) for k in range(K)]
        labs = [ys[k * n_local:(k + 1) * n_local] for k in range(K)]
        x_t = xs[:n_local]
        views = [("plaintext", 1, deltas[0], labs[:1], iters),
                 ("masked", 1, janus_masked_view(deltas[0].double(), seed=seed + t).float(), labs[:1], iters)]
        views += [("aggregate", k, sum(deltas[:k]), labs[:k], iters_aggregate) for k in ks if k > 1]
        for view, k, target, lab, its in views:
            rec = invert_fedavg(model, w_t, target, lab, n_local, lr, epochs, batch_size, its, device, seed=seed + t)
            m = score(rec, x_t)     # best match over every slot, as run_realistic: the attacker
            row = {"setting": "cohort", "stage": stage, "target": t, "view": view, "k_clients": k,   # cannot tell
                   "n_local": n_local, "epochs": epochs, "batch": batch_size, "n_candidates": int(rec.shape[0]), **m}
            if recognizer is not None:
                row["recognition_client0"] = recognition_rate(recognizer, rec[:n_local], lab[0])
                row["recognition"] = recognition_rate(recognizer, rec, torch.cat(lab))
            rows.append(row)
            if t == 0:
                examples[(stage, view, k)] = (rec[:8].cpu(), x_t[:8].cpu())
            print(f"cohort stage={stage} t={t} {view:9s} k={k:2d}: SSIM={m['ssim']}"
                  + (f" recognised(client 0)={row['recognition_client0']:.3f}" if recognizer is not None else ""))
    return rows, examples


# ---------------------------------------------------------------------------
# 2026-12-06: recognisability metric. Best-match SSIM penalises the noise in
# reconstructions more than it rewards a recognisable digit (the plaintext
# reconstructions in fig_gi_realistic.png are readable yet score below the
# chance baseline). An independent classifier, trained on clean MNIST with a
# different architecture from both attacked models, reads each reconstruction;
# the share it labels correctly is compared with 10 % (chance) and with the
# same classifier on pure noise and on the masked view.
# ---------------------------------------------------------------------------

def mlp_classifier():
    nn = _torch().nn
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))


def train_recognizer(train_images, train_labels, test_images, test_labels, epochs: int = 3, device=None, seed: int = 0):
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    clf = mlp_classifier().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    n = len(train_images)
    for _ in range(epochs):
        perm = torch.randperm(n)
        clf.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            x, y = train_images[idx].to(device), train_labels[idx].to(device)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(clf(x), y).backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        acc = float(sum((clf(test_images[i:i + 1000].to(device)).argmax(1) == test_labels[i:i + 1000].to(device)).sum()
                        for i in range(0, len(test_images), 1000))) / len(test_images)
    return clf, acc


def recognition_rate(clf, recs, labels) -> float:
    torch = _torch()
    with torch.no_grad():
        dev = next(clf.parameters()).device
        x = recs.to(dev).clamp(-MNIST_MEAN / MNIST_STD, (1 - MNIST_MEAN) / MNIST_STD)
        return float((clf(x).argmax(1) == labels.to(dev)).float().mean())


def noise_recognition_rate(clf, n: int = 2000, seed: int = 0) -> float:
    torch = _torch()
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((n, 1, 28, 28), generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return recognition_rate(clf, x, y)
