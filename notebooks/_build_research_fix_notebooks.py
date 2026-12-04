"""Generates the three Kaggle notebooks for the 2026-12-05 research fixes
(FIX.md "research fixes 1, 4, 5, 6"):

  RUN_FIX_MIXNET_TRANSPORT.ipynb     fix 1: every submission crosses the
                                     3-hop onion cascade inside the real
                                     round loop (tiny_cnn + MNIST, 50
                                     clients, 3 rounds); paired equivalence
                                     against the direct hand-off in the SAME
                                     round; transport cost; attack7 via the
                                     mixnet with the live identity check.
  RUN_FIX_GRADIENT_INVERSION.ipynb   fix 4: Inverting Gradients and DLG
                                     against plaintext / JANUS-masked /
                                     aggregate views of the same batch.
  RUN_FIX_PROOF_MICROBENCH.ipynb     fix 6 (+5): per-primitive time and wire
                                     size on rbcl, ring-size and sketch-size
                                     ablations, analytical Bulletproofs /
                                     PLONK / Groth16 sizes.

Every notebook prints the accelerator and CPU (fix 5) and pushes a results
JSON to its own `results-fix-*` branch with the same git helper as the
checkpointed run notebooks. Training, crypto and run cells are reused from
_build_mvp_run_notebooks.py; nothing here re-implements protocol code.

Run with:  python3 notebooks/_build_research_fix_notebooks.py
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402

KAGGLE_REPO_DIR = "/kaggle/working/FL-ZKP-checkpoints"

TINY_CNN_MNIST = {
    "case_prefix": "case1", "dataset_label": "MNIST", "model": "tiny_cnn", "num_classes": 10,
    "model_note": "~20.6K params (fl/models.py build_tiny_cnn) -- the headline small model.",
    "ckpt_branch": "results-fix-mixnet",
}

GPU_CELL = """\
# Hardware record (paper's experimental-setup section): accelerator + CPU.
import os, platform, subprocess
try:
    import torch
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}:", torch.cuda.get_device_name(i))
except Exception as e:
    print("torch not importable:", e)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                     capture_output=True, text=True).stdout)
print(subprocess.run("lscpu | grep -E 'Model name|^CPU\\\\(s\\\\)|Thread'", shell=True,
                     capture_output=True, text=True).stdout)
print("python", platform.python_version(), "| os.cpu_count():", os.cpu_count())
from crypto.ristretto import backend_name
print("group backend:", backend_name())
assert backend_name() == "rbcl", "timings are only reportable on the rbcl backend"
HARDWARE = {
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    "cpu": subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip(),
    "cpu_count": os.cpu_count(), "python": platform.python_version(), "group_backend": backend_name(),
}
"""

GI_INSTALL_CELL = gen.INSTALL_CELL + "!pip install -q scikit-image\n"


def _results_push_cell(filename, obj_expr):
    return f"""\
# Save the results JSON and push it to this notebook's results branch.
import json, os
os.makedirs(f"{{CKPT_REPO_DIR}}/_results", exist_ok=True)
_path = f"{{CKPT_REPO_DIR}}/_results/{filename}"
with open(_path, "w") as f:
    json.dump({obj_expr}, f, indent=1, default=str)
print("wrote", _path)
push_checkpoint_to_git(_path, "{filename}")
"""


# ---------------------------------------------------------------------------
# Notebook 1: mixnet in the round loop
# ---------------------------------------------------------------------------

MIX_TITLE = """\
# Fix 1 -- submissions through the 3-hop mixnet, inside the real round loop

Until now the onion cascade (`crypto/mixnet.py`) was tested on its own and
the round loop handed submissions to the server in-process. Here every
client's phase-1 payload (commitment, escrow, ring signature, key images,
masked vector), phase-2 payload (sketch commitments, norm proof, range
proofs, R_cons, masked blindings) and post-acceptance blinding reveal is
fragmented into fixed 4096-byte cells, onion-wrapped for 3 mix nodes,
peeled and shuffled hop by hop, and reassembled by the server **unordered
and unlabelled** (`fl/anon_transport.py`, `run_training_loop(anon_transport=True)`).
The server verifies only what came out of the cascade.

Setting: tiny_cnn + MNIST, 50 clients, 3 rounds, same protocol parameters
as the headline runs.

Three runs, all in this one session:

| run | transport | attackers | what it shows |
|---|---|---|---|
| A | mixnet, **paired** | none | each round is verified twice -- once on the mixnet copies, once on the direct hand-off of the *same* submissions -- and every protocol output is compared (accepted set, rejections, F7e verdict, unmasked aggregate, V5 opening) |
| B | mixnet, paired | 7 (A1 scaling) | V3 still rejects all 7 when they arrive anonymously; any identity opening is checked against the real attacker list |
| C | direct | none | wall-clock and accuracy baseline for A |

**Expected**: A and B report `IDENTICAL` for every round; A has no
rejections and V5 = PASS with an exact aggregate; B rejects every attacker
every round and opens nobody honest.

**Not modelled** (stated in the paper): network latency between hops,
per-hop re-padding against traffic analysis, and the unmasking round,
where cancelling a *rejected* submission's pairwise masks requires the
accepted clients to release seeds shared with that submission's author --
so the server learns which client authored a rejected submission (never
an accepted one). The harness keeps a commitment-to-client map only to
drive the simulated clients' replies; the server code never reads it.

This is also the first live run of the 2026-12-05 protocol fixes (FIX.md
"Research fixes 1-6 ..."): R_cons now proves the escrow encrypts the
signer's key with no public key on the wire, every Sigma-protocol uses
strong Fiat-Shamir, and V3's 40 wraparound tests take their weights from
the committed sketch. Expect phase 2 to take somewhat longer per client
than in the headline runs (40 instead of 8 wraparound range proofs).

Hardware: Kaggle, Accelerator **GPU T4 x2** (one GPU is used). ~2.5-3 h.
Results are pushed to branch `results-fix-mixnet` (`_results/fix_mixnet_transport.json`).
"""

MIX_RUN_CELL = """\
# Runs A, B, C (see the table above). Each run starts from the SAME initial
# weights and torch/numpy seeds.
import time
import numpy as np
import torch
from fl.round_loop import run_training_loop, bootstrap_norms_from_model_dim, release_gpu_memory
from fl.models import unflatten_to_state_dict
from attacks.a1_scaling import craft_scaled_update
from fl.attacks.mvp_matrix import CHEATER_INDICES

MIX_ROUNDS = 3
CELL = CFG['mixnet']['cell_size_bytes']
_w0 = flat_w.detach().clone()
_eval_images, _eval_labels = case1_data['test']


def _eval_fn(round_idx, w_t_now):
    device = next(model.parameters()).device
    model.load_state_dict(unflatten_to_state_dict(w_t_now.to(device), model_shapes))
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(_eval_images), 512):
            bi = _eval_images[i:i + 512].to(device)
            bl = _eval_labels[i:i + 512].to(device)
            correct += (model(bi).argmax(dim=1) == bl).sum().item()
    return {"acc": correct / len(_eval_images)}


def _fresh_start():
    global _n_opened_so_far, _opening_ring
    torch.manual_seed(CFG['seed']); np.random.seed(CFG['seed'])
    model.load_state_dict(unflatten_to_state_dict(_w0.to(next(model.parameters()).device), model_shapes))
    traceability_log.clear(); _opened_identity_checks.clear()
    _n_opened_so_far = 0; _opening_ring = list(ring)


def _root_norms(tag):
    return bootstrap_norms_from_model_dim(
        model_dim=dim, sketch_dim=CFG['sketch']['m'],
        sketch_seed=f"bootstrap-{REAL_MODEL}-case1-{tag}".encode(), quant_bits=16,
        rng=np.random.default_rng(CFG['seed']))


def _run(tag, transport, cheaters=None, force_delta=None):
    global CHEATER_CLIENT_IDX
    CHEATER_CLIENT_IDX = list(cheaters or [])
    _fresh_start()
    t0 = time.time()
    _, hist = run_training_loop(
        model=model, model_dim=dim, client_datasets=case1_data['client_train'],
        ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets, pk_trace=PK_trace,
        server_root_norms=_root_norms(tag), CFG=CFG, rounds=MIX_ROUNDS,
        anon_transport=transport, anon_transport_check_equivalence=transport, mix_cell_size=CELL,
        cheater_client_idx=(CHEATER_CLIENT_IDX or None), cheater_force_delta=force_delta,
        eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged)
    release_gpu_memory()
    return {"tag": tag, "transport": "mixnet" if transport else "direct",
            "cheaters": CHEATER_CLIENT_IDX, "wall_seconds": time.time() - t0, "history": hist,
            "identity_checks": list(_opened_identity_checks), "traceability_log": list(traceability_log)}


RESULTS = {"hardware": HARDWARE, "rounds": MIX_ROUNDS, "cell_size": CELL, "runs": {}}
print("=" * 70, "\\nRUN A: clean, mixnet, paired equivalence\\n" + "=" * 70)
RESULTS["runs"]["A"] = _run("A", True)

w_target = np.random.default_rng(CFG['seed'] + 99).normal(0, 1.0, size=dim)
malicious_delta = craft_scaled_update(flat_w.cpu().numpy().astype(np.float64), w_target)
print("=" * 70, f"\\nRUN B: {len(CHEATER_INDICES)} attackers {list(CHEATER_INDICES)}, mixnet, paired\\n" + "=" * 70)
RESULTS["runs"]["B"] = _run("B", True, cheaters=list(CHEATER_INDICES), force_delta=malicious_delta)

print("=" * 70, "\\nRUN C: clean, direct hand-off (baseline)\\n" + "=" * 70)
RESULTS["runs"]["C"] = _run("C", False)
"""

MIX_VERIFY_CELL = """\
# PASS/FAIL against the criteria in the first cell, plus the cost table.
def _rounds(r):
    return RESULTS["runs"][r]["history"]

checks = {}
A, B, C = _rounds("A"), _rounds("B"), _rounds("C")
checks["A: every round completed (not aborted)"] = all(not h["aborted"] for h in A) and len(A) == MIX_ROUNDS
checks["A: mixnet == direct in every round"] = all((h.get("transport_equivalence") or {}).get("identical") for h in A)
checks["A: V5 PASS and aggregate exact every round"] = all(h.get("v5_passed") and h.get("aggregate_exact") for h in A if not h["aborted"])
checks["A: nobody rejected"] = all(not h.get("rejected_reasons") for h in A)
checks["B: mixnet == direct in every round"] = all((h.get("transport_equivalence") or {}).get("identical") for h in B)
_att = set(CHEATER_INDICES)
checks["B: every attacker rejected every round"] = all(_att <= set(map(int, h.get("rejected_reasons", {}).keys())) for h in B)
checks["B: no attacker ever accepted"] = all(not (_att & set(h.get("accepted_client_indices", []))) for h in B)
checks["B: no honest client de-anonymized"] = all(c[2] for c in RESULTS["runs"]["B"]["identity_checks"])
checks["C: every round completed"] = all(not h["aborted"] for h in C) and len(C) == MIX_ROUNDS
checks["A/C: no client opened in clean runs"] = not RESULTS["runs"]["A"]["identity_checks"] and not RESULTS["runs"]["C"]["identity_checks"]
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
RESULTS["checks"] = checks
RESULTS["all_pass"] = all(checks.values())
print("\\nOVERALL:", "PASS" if RESULTS["all_pass"] else "FAIL")

print("\\nper-round transport cost (run A):")
print(" round | cells | fragments/client | wire KiB/client | mixnet s | verify s (mixnet / direct)")
for h in A:
    tr, eq = h.get("transport") or {}, h.get("transport_equivalence") or {}
    print(f" {h['round']:5d} | {tr.get('cells_total')} | {tr.get('fragments_per_client')} | "
          f"{(tr.get('wire_bytes_per_client') or 0)/1024:.1f} | {tr.get('seconds', 0):.1f} | "
          f"{eq.get('transported_verify_seconds', 0):.1f} / {eq.get('direct_verify_seconds', 0):.1f}")
acc = lambda hs: [h.get("eval", {}).get("acc") for h in hs]
print("\\naccuracy per round  A (mixnet):", acc(A), " C (direct):", acc(C), " B (attack, mixnet):", acc(B))
print("wall clock (s): A", round(RESULTS["runs"]["A"]["wall_seconds"]), "(includes the paired direct re-verification)",
      "| B", round(RESULTS["runs"]["B"]["wall_seconds"]), "| C", round(RESULTS["runs"]["C"]["wall_seconds"]))
print("identity openings in B (round, client, real attacker?):", RESULTS["runs"]["B"]["identity_checks"])
"""


def build_mixnet_nb():
    cfg = TINY_CNN_MNIST
    return gen.nb([
        ("md", MIX_TITLE),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("code", gen.dataset_cell(cfg)),
        ("code", gen.RING_CELL),
        ("code", gen.OPENING_HANDLER_CELL),
        ("code", gen.model_cell(cfg)),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell(cfg["ckpt_branch"], ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", MIX_RUN_CELL),
        ("code", MIX_VERIFY_CELL),
        ("code", _results_push_cell("fix_mixnet_transport.json", "RESULTS")),
    ])


# ---------------------------------------------------------------------------
# Notebook 2: gradient inversion (A6)
# ---------------------------------------------------------------------------

GI_TITLE = """\
# Fix 4 -- gradient inversion against what the JANUS-FL server sees (A6)

Same attacker, same optimiser, same target batch; only the server's view
changes (`tools/gradient_inversion.py`):

| view | what the attacker matches against |
|---|---|
| `plaintext` | the client's own update (plain FedAvg/FedSGD) -- the baseline published attacks break |
| `masked` | the client's 16-bit-quantized update plus the real pairwise and self masks of `crypto/secagg.py` (49 peers), exactly as transmitted |
| `aggregate` | the unmasked sum of 12 clients' updates, which is all V5 publishes; the target batch is one of the 12 |

Attacks: **Inverting Gradients** (Geiping et al. 2020: cosine distance + TV,
signed Adam) and **DLG** (Zhu et al. 2019: L2 gradient matching, L-BFGS).
Models: the deployed `tiny_cnn`, and the sigmoid LeNet of the DLG paper
(the attacker's best case). Batch sizes 1 and 4, 8 target batches each.

Everything favours the attacker: white-box model, known labels, a single
gradient step instead of JANUS-FL's 5 local epochs, best-match scoring.

**Expected**: plaintext B=1 is reconstructed (high PSNR/SSIM); `masked`
is at the level of an unrelated image; `aggregate` is far below plaintext.
Metrics: PSNR (dB), SSIM, MSE on [0,1] pixels, mean +/- std over targets.

Hardware: Kaggle GPU T4 x2 (one used). ~1.5-3 h for the full grid;
set `QUICK = True` for a 10-minute smoke run.
Results: branch `results-fix-gradient-inversion`.
"""

GI_DATA_CELL = """\
# MNIST test images (normalised exactly as in training: mean 0.1307, std 0.3081).
import torch
from fl.data_iid import load_mnist_from_torchvision
(_, _), (test_images, test_labels) = load_mnist_from_torchvision(root="/kaggle/working/mnist_data")
print(test_images.shape, test_labels.shape)
"""

GI_RUN_CELL = """\
import importlib, time
import tools.gradient_inversion as gi
importlib.reload(gi)

QUICK = False
grid = dict(models=("tiny_cnn", "lenet_sigmoid"), batch_sizes=(1, 4), k_clients=12,
            n_targets=8, iters=2000, methods=("ig", "dlg"))
if QUICK:
    grid.update(n_targets=1, iters=200)
t0 = time.time()
rows = gi.run(test_images, test_labels, seed=CFG['seed'],
              save_examples_to="/kaggle/working/gi_examples.pt", **grid)
GI_RESULTS = {"hardware": HARDWARE, "grid": grid, "quick": QUICK, "seconds": time.time() - t0,
              "rows": rows, "summary": gi.summarize(rows)}
print(f"done in {GI_RESULTS['seconds']/60:.1f} min")
print("\\nmodel          B  view       method  n   PSNR dB         SSIM")
for s in GI_RESULTS["summary"]:
    ss = "n/a" if s["ssim_mean"] is None else f"{s['ssim_mean']:.3f}+/-{s['ssim_std']:.3f}"
    print(f"{s['model']:14s} {s['batch']}  {s['view']:9s}  {s['method']:5s}  {s['n']}  "
          f"{s['psnr_mean']:6.2f}+/-{s['psnr_std']:.2f}   {ss}")
"""

GI_FIGURE_CELL = """\
# Example reconstructions (target 0, B=1): true image vs each view, both attacks.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ex = torch.load("/kaggle/working/gi_examples.pt")
views, methods = ("plaintext", "masked", "aggregate"), ("ig", "dlg")
for model_name in grid["models"]:
    fig, axes = plt.subplots(len(methods), 1 + len(views), figsize=(2.0 * (1 + len(views)), 2.1 * len(methods)))
    for r, mth in enumerate(methods):
        rec, truth = ex[str((model_name, 1, "plaintext", mth))]
        axes[r, 0].imshow((truth[0, 0] * 0.3081 + 0.1307).clamp(0, 1), cmap="gray"); axes[r, 0].set_title("true" if r == 0 else "")
        axes[r, 0].set_ylabel(mth.upper())
        for c, v in enumerate(views, start=1):
            rec, _ = ex[str((model_name, 1, v, mth))]
            axes[r, c].imshow((rec[0, 0] * 0.3081 + 0.1307).clamp(0, 1), cmap="gray")
            if r == 0:
                axes[r, c].set_title(v)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{model_name}, batch size 1")
    fig.tight_layout()
    out = f"{CKPT_REPO_DIR}/_results/fig_gradient_inversion_{model_name}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print("saved", out)
"""


def build_gi_nb():
    return gen.nb([
        ("md", GI_TITLE),
        ("code", gen.CLONE_CELL),
        ("code", GI_INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell("results-fix-gradient-inversion", ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", GI_DATA_CELL),
        ("code", GI_RUN_CELL),
        ("code", GI_FIGURE_CELL),
        ("code", _results_push_cell("fix_gradient_inversion.json", "GI_RESULTS")),
    ])


# ---------------------------------------------------------------------------
# Notebook 3: proof microbenchmarks + proof-system comparison
# ---------------------------------------------------------------------------

MB_TITLE = """\
# Fix 6 -- cost of every proof, and how it compares to Bulletproofs / PLONK / Groth16

**Measured here, on rbcl (libsodium ristretto255), single thread**
(`tools/proof_microbench.py`): median and IQR time and wire size of the
ring signature (n = 50, plus n in {10, 25, 50, 100, 200}), VRF, R_cons,
escrow encryption, threshold-opening partial (Chaum-Pedersen) and its
verification, combine, Pedersen DKG and proactive resharing (7-of-10),
bit-decomposition range proofs (16/32/64 bits), the hidden-sketch
norm proof for m in {1024, ..., 16384} (the sketch-size ablation), and
V3's wraparound tests at n_tests = 8 vs 40 (m = 8192, tiny_cnn's window).

**Computed, not measured** (`tools/proof_system_comparison.py`): proof
sizes of Bulletproofs, PLONK and Groth16 for the same statements, from the
formulas in the original papers. Published *timings* of those systems are
quoted in the paper with their own hardware, never placed in the same
column as these measurements.

Hardware: Kaggle GPU T4 x2 session -- the proofs run on the **CPU**; the
GPU is unused here and recorded only for completeness. ~30-60 min.
Results: branch `results-fix-microbench`.
"""

MB_RUN_CELL = """\
import importlib, sys
sys.path.insert(0, "tools")
import proof_microbench as mb
import proof_system_comparison as psc
importlib.reload(mb); importlib.reload(psc)

MB_RESULTS = mb.main(["--reps", "20", "--out", "/kaggle/working/microbench.json"])
MB_RESULTS["hardware"] = HARDWARE
MB_RESULTS["analytical_comparison"] = psc.table()
"""

MB_TABLE_CELL = """\
r = MB_RESULTS["results"]
fmt = lambda d: f"{d['median_ms']:9.2f} ms [{d['q1_ms']:.2f}, {d['q3_ms']:.2f}]"
print("primitive                         time (median [IQR])              bytes")
for k in ("pedersen_commit", "ring_sign", "ring_verify", "vrf_eval", "vrf_verify", "rcons_prove", "rcons_verify",
          "escrow_encrypt", "opening_partial", "opening_partial_verify", "opening_combine", "dkg_total", "reshare_total"):
    print(f"{k:32s} {fmt(r[k])}   {r[k].get('bytes', '')}")
print("\\nring size n:   sign / verify / bytes")
for n, v in r["ring_scaling"].items():
    print(f"  {n:>4s}: {fmt(v['sign'])} / {fmt(v['verify'])} / {v['bytes']}")
print("\\nrange proof bits: prove / verify / bytes (ours)  vs  Bulletproofs bytes")
bp = {row["n_bits"]: row for row in MB_RESULTS["analytical_comparison"]["range_proof"]}
for nb, v in r["range_proof"].items():
    print(f"  {nb:>3s}: {fmt(v['prove'])} / {fmt(v['verify'])} / {v['bytes']}   vs {bp[int(nb)]['bulletproofs']}")
print("\\nwraparound tests (m=8192): prove / verify / bytes")
for nt, v in r["wraparound"].items():
    print(f"  n_tests={nt:>3s}: {fmt(v['prove'])} / {fmt(v['verify'])} / {v['bytes']:,}  (n_bits={v['n_bits']})")
print("\\nsketch m: prove / verify / bytes (ours)  |  Bulletproofs / PLONK(BN254) / Groth16(BN254) lower bounds")
alt = {row["m"]: row for row in MB_RESULTS["analytical_comparison"]["norm_proof"]}
for m, v in r["sketch_norm_proof"].items():
    a = alt[int(m)]
    print(f"  {m:>6s}: {fmt(v['prove'])} / {fmt(v['verify'])} / {v['bytes']:,}  |  "
          f"{a['bulletproofs_circuit_plus_range']:,} / {a['plonk_bn254_lower_bound']:,} / {a['groth16_bn254_lower_bound']:,}")
"""


def build_mb_nb():
    return gen.nb([
        ("md", MB_TITLE),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell("results-fix-microbench", ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", MB_RUN_CELL),
        ("code", MB_TABLE_CELL),
        ("code", _results_push_cell("fix_proof_microbench.json", "MB_RESULTS")),
    ])


NOTEBOOKS = {
    "RUN_FIX_MIXNET_TRANSPORT.ipynb": build_mixnet_nb,
    "RUN_FIX_GRADIENT_INVERSION.ipynb": build_gi_nb,
    "RUN_FIX_PROOF_MICROBENCH.ipynb": build_mb_nb,
}

if __name__ == "__main__":
    for name, fn in NOTEBOOKS.items():
        with open(os.path.join(NB_DIR, name), "w") as f:
            json.dump(fn(), f, indent=1)
        print("wrote", name)
