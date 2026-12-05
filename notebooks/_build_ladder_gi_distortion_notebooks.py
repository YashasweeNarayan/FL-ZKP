"""Generates the Kaggle notebooks for the 2026-12-06 follow-up runs
(FIX.md "Follow-up runs after the fix notebooks"):

  RUN_OVERHEAD_LADDER_TINY_CNN_MNIST.ipynb      \
  RUN_OVERHEAD_LADDER_TINY_CNN_FEMNIST.ipynb     | cost ladder FedAvg -> +masking ->
  RUN_OVERHEAD_LADDER_SMALL_RESNET_MNIST.ipynb   | +ring sig/escrow -> +norm proof -> full,
  RUN_OVERHEAD_LADDER_SMALL_RESNET_FEMNIST.ipynb/  one per combination, on the final protocol
  RUN_GI_REALISTIC.ipynb                         chance baselines + realistic FedAvg inversion
  RUN_SKETCH_DISTORTION_AND_SCALE.ipynb          JL distortion on real updates + cost vs d (N7)

All print the hardware, and push a results JSON to their own
`results-*` branch with the same git helper as every other run notebook.

Run with:  python3 notebooks/_build_ladder_gi_distortion_notebooks.py
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
from _build_research_fix_notebooks import GPU_CELL, KAGGLE_REPO_DIR, _results_push_cell  # noqa: E402

COMBOS = {
    "TINY_CNN_MNIST": {"case_prefix": "case1", "dataset_label": "MNIST", "model": "tiny_cnn", "num_classes": 10,
                       "model_note": "~20.6K params (WhiteCloak's MNIST CNN scale).", "est": "~1-1.5 h"},
    "TINY_CNN_FEMNIST": {"case_prefix": "case2", "dataset_label": "FEMNIST", "model": "tiny_cnn", "num_classes": 62,
                         "model_note": "~102K params at 62 classes.", "est": "~1.5-2 h"},
    "SMALL_RESNET_MNIST": {"case_prefix": "case1", "dataset_label": "MNIST", "model": "small_resnet", "num_classes": 10,
                           "model_note": "~263K params (WhiteCloak's ResNet scale).", "est": "~1.5-2 h"},
    "SMALL_RESNET_FEMNIST": {"case_prefix": "case2", "dataset_label": "FEMNIST", "model": "small_resnet",
                             "num_classes": 62, "model_note": "~269K params at 62 classes.", "est": "~2-2.5 h"},
}
LADDER_ROUNDS = 3

# ---------------------------------------------------------------------------
# Overhead ladder
# ---------------------------------------------------------------------------

LADDER_TITLE = """\
# Overhead and cost ladder -- {model} + {dataset} (final protocol)

Re-measures what security costs, on the protocol as it now stands
(R_cons with the VRF tag and V6, strong Fiat-Shamir, 40 wraparound tests
verified in one batch, submissions through the 3-hop mixnet). The
published 33.3x figure predates these changes and is replaced by this.

**One JANUS-FL run, {rounds} rounds, 50 clients, with every component
timed inside the real pipeline** (`fl/profiling.py`), plus plain FedAvg
for {rounds} rounds on the same data. The ladder is cumulative:

| rung | adds |
|---|---|
| FedAvg (same sampled cohort) | local training of the VRF-sampled clients |
| + masking | quantize + double masking, server unmasking |
| + ring signature / escrow | VRF, c_k, escrow, dual-scope ring signature, R_cons, V1, V2, V4/V6 |
| + norm proof | sketch, hidden-sketch norm proof, 40 wraparound tests, blinding masks, V3, F7e |
| full system (measured) | everything, incl. V5, bookkeeping, evidence, mixnet transport |

The first four rungs are sums of measured component times; the last is
the measured round wall-clock, so "full minus rung 4" is everything not
attributed to a component. Also reported: full-participation FedAvg
(all 50 clients train every round, as in the old overhead notebook), the
per-client latency in a real deployment (clients run in parallel), and
bytes on the wire per client.

{model_note} Hardware: Kaggle GPU T4 x2 (one used). Expected time: {est}.
Results: branch `results-ladder-{slug}`.
"""

LADDER_RUN_CELL = """\
import time
import numpy as np
from fl.round_loop import run_training_loop, bootstrap_norms_from_model_dim, release_gpu_memory
from fl import profiling as prof

DATA = {data_var}
rng_boot = np.random.default_rng(CFG['seed'] + 3)
root_norms = bootstrap_norms_from_model_dim(
    model_dim=dim, sketch_dim=CFG['sketch']['m'],
    sketch_seed=b"bootstrap-ladder-{slug}", quant_bits=16, rng=rng_boot)

prof.snapshot(reset=True)
_t0 = time.perf_counter()
_, janus_history = run_training_loop(
    model=model, model_dim=dim, client_datasets=DATA['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=root_norms, CFG=CFG, rounds={rounds},
    anon_transport=True, mix_cell_size=CFG['mixnet']['cell_size_bytes'],
    on_pseudonym_flagged=on_pseudonym_flagged)
janus_total = time.perf_counter() - _t0
release_gpu_memory()
print(f"JANUS-FL: {{janus_total:.1f}} s for {rounds} rounds")
for h in janus_history:
    print(" round", h['round'], "aborted" if h['aborted'] else
          f"accepted={{len(h.get('accepted_client_indices', []))}} rejected={{len(h.get('rejected_reasons') or {{}})}}")
"""

LADDER_FEDAVG_CELL = """\
import time
from baselines.plain_fedavg_loop import run_plain_fedavg_loop
from baselines.aggregation_rules import AGGREGATION_RULES
from fl.models import build_model, flatten_state_dict
plain_model = build_model(REAL_MODEL, num_classes={num_classes}, in_channels=1).to(device)
plain_flat, _ = flatten_state_dict(plain_model)
plain_result = run_plain_fedavg_loop(
    model=plain_model, model_dim=plain_flat.numel(), client_datasets=DATA['client_train'],
    rounds={rounds}, lr=CFG['local_training']['lr'], epochs=CFG['local_training']['local_epochs'],
    batch_size=CFG['local_training']['batch_size'], aggregator=AGGREGATION_RULES["mean_no_defense"],
    seed=CFG['seed'])
fedavg_full_round_s = [r.wall_clock_seconds for r in plain_result.history]
print("full-participation FedAvg s/round:", [round(t, 1) for t in fedavg_full_round_s])
"""

LADDER_SUMMARY_CELL = """\
import numpy as np
R = {rounds}
prof_rounds = [h.get('profile') or {{}} for h in janus_history if not h['aborted']]
def comp(name):
    return float(np.mean([p.get(name, {{}}).get('seconds', 0.0) for p in prof_rounds]))
def calls(name):
    return float(np.mean([p.get(name, {{}}).get('calls', 0) for p in prof_rounds]))
LAYERS = {{
    "fedavg_same_cohort": ["client.train"],
    "+masking": ["client.quantize_mask", "server.unmask"],
    "+ring_sig_escrow": ["client.vrf", "client.commit_ck", "client.escrow", "client.ring_sign",
                         "client.rcons_prove", "server.V1", "server.V2", "server.V4_V6"],
    "+norm_proof": ["client.sketch", "client.norm_commit", "client.wraparound_prove", "client.blinding_mask",
                    "server.V3_sketch", "server.V3_wraparound", "server.F7e"],
}}
full_round = janus_total / R
fedavg_full = float(np.mean(fedavg_full_round_s))
ladder, cum = [], 0.0
for rung, names in LAYERS.items():
    add = sum(comp(n) for n in names)
    cum += add
    ladder.append({{"rung": rung, "adds_s": add, "cumulative_s": cum}})
ladder.append({{"rung": "full_system_measured", "adds_s": full_round - cum, "cumulative_s": full_round}})

# deployment view: clients work in parallel, so per-client latency = client time / clients that did it
n_clients = len(DATA['client_train'])
client_s = sum(comp(n) for n in prof_rounds[0] if n.startswith("client.")) if prof_rounds else 0.0
server_s = sum(comp(n) for n in prof_rounds[0] if n.startswith("server.")) if prof_rounds else 0.0
per_client_crypto = (client_s - comp("client.train")) / n_clients
tr = [h.get('transport') or {{}} for h in janus_history if not h['aborted']]
wire = float(np.mean([t.get('wire_bytes_per_client', 0) for t in tr])) if tr else None
raw_fp32 = 4 * dim

LADDER_RESULTS = {{
    "combo": "{slug}", "hardware": HARDWARE, "rounds": R, "n_clients": n_clients, "model_dim": dim,
    "ladder_s_per_round": ladder, "fedavg_full_participation_s_per_round": fedavg_full,
    "components_s_per_round": {{n: {{"seconds": comp(n), "calls": calls(n)}} for n in (prof_rounds[0] if prof_rounds else {{}})}},
    "deployment_view": {{"per_client_crypto_s": per_client_crypto, "server_s_per_round": server_s,
                        "sampled_clients_trained_per_round": calls("client.train")}},
    "communication": {{"wire_bytes_per_client": wire, "raw_update_fp32_bytes": raw_fp32,
                      "factor_vs_fp32": (wire / raw_fp32) if wire else None}},
    "janus_history": janus_history,
}}
print(f"{{'rung':28s}} {{'adds (s/round)':>15s}} {{'cumulative':>12s}} {{'x FedAvg(cohort)':>17s}}")
base = ladder[0]['cumulative_s']
for row in ladder:
    print(f"{{row['rung']:28s}} {{row['adds_s']:15.1f}} {{row['cumulative_s']:12.1f}} {{row['cumulative_s']/base:17.1f}}")
print(f"\\nfull-participation FedAvg: {{fedavg_full:.1f}} s/round  ->  JANUS full / that = {{full_round/fedavg_full:.1f}}x")
print(f"per-client crypto time (deployment, parallel clients): {{per_client_crypto:.2f}} s")
print(f"server time per round: {{server_s:.1f}} s")
print(f"wire bytes per client per round: {{wire:,.0f}}  (fp32 update: {{raw_fp32:,}}; factor {{wire/raw_fp32:.1f}}x)")
print("\\ncomponents (s/round, calls/round):")
for n, v in sorted(LADDER_RESULTS["components_s_per_round"].items(), key=lambda kv: -kv[1]["seconds"]):
    print(f"  {{n:26s}} {{v['seconds']:9.2f}}  {{v['calls']:.0f}}")
"""


def build_ladder_nb(slug, cfg):
    data_var = f"{cfg['case_prefix']}_data"
    fmt = dict(model=cfg["model"], dataset=cfg["dataset_label"], rounds=LADDER_ROUNDS, slug=slug.lower(),
               model_note=cfg["model_note"], est=cfg["est"], data_var=data_var, num_classes=cfg["num_classes"])
    return gen.nb([
        ("md", LADDER_TITLE.format(**fmt)),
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
        ("code", gen.git_checkpoint_cell(f"results-ladder-{slug.lower()}", ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", LADDER_RUN_CELL.format(**fmt)),
        ("code", LADDER_FEDAVG_CELL.format(**fmt)),
        ("code", LADDER_SUMMARY_CELL.format(**fmt)),
        ("code", _results_push_cell(f"ladder_{slug.lower()}.json", "LADDER_RESULTS")),
    ])


# ---------------------------------------------------------------------------
# Gradient inversion: chance baselines + realistic setting
# ---------------------------------------------------------------------------

GI_TITLE = """\
# Gradient inversion, part 2 -- chance baselines and JANUS-FL's real client updates

Part 1 (`RUN_FIX_GRADIENT_INVERSION`) attacked single gradients, the
attacker's best case. Two things were missing before those numbers can be
reported:

1. **Chance baselines.** Scores are best-match: each true image is scored
   against its closest reconstruction, which inflates scores as the number
   of reconstructions k grows. Here: the same score for k *unrelated real*
   MNIST digits (k = 1, 4, 12, 48 for part 1's cells; k = 20, 240 for part 2
   below). An attack only leaks if it beats its own baseline.
2. **The realistic setting.** The attack against the update JANUS-FL's
   client actually sends: `local_train_delta` with E = 5 local epochs,
   B = 20, lr = 0.01 (the deployed configuration), inverted with Inverting
   Gradients' FedAvg variant (the attacker simulates the 5 epochs of local
   training on dummy data, labels known). Views: the client's plaintext
   update, its masked update, the sum of 12 clients' updates. Local
   dataset of 20 images per client, i.e. the attacker's best case for
   FedAvg; the deployed runs use ~950 images per client, where unrolling
   5 x 48 steps on 950 dummy images is out of reach for this attack.

Hardware: Kaggle GPU T4 x2 (one used). Expected time: ~1.5-2.5 h
(`QUICK = True`: ~10 min). Results: branch `results-gi-realistic`.
"""

GI_DATA_CELL = """\
import torch
from fl.data_iid import load_mnist_from_torchvision
(_, _), (test_images, test_labels) = load_mnist_from_torchvision(root="/kaggle/working/mnist_data")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(test_images.shape)
"""

GI_RUN_CELL = """\
import importlib, time, json
import tools.gradient_inversion as gi
importlib.reload(gi)
QUICK = False
t0 = time.time()
baselines = {k: gi.chance_baseline(test_images, k, trials=(50 if QUICK else 500), seed=CFG['seed'])
             for k in (1, 4, 12, 48, 20, 240)}
for k, b in baselines.items():
    print(f"chance, k={k:3d}: PSNR {b['psnr_mean']:.2f}+/-{b['psnr_std']:.2f} dB  SSIM {b['ssim_mean']:.3f}+/-{b['ssim_std']:.3f}")
rows, examples = gi.run_realistic(
    test_images.to(device), test_labels.to(device), n_targets=(1 if QUICK else 4), k_clients=12, n_local=(20,),
    epochs=CFG['local_training']['local_epochs'], batch_size=CFG['local_training']['batch_size'],
    lr=CFG['local_training']['lr'], iters=(100 if QUICK else 1500), iters_aggregate=(50 if QUICK else 600),
    device=device, seed=CFG['seed'])
GI2 = {"hardware": HARDWARE, "quick": QUICK, "seconds": time.time() - t0, "chance_baselines": baselines,
       "realistic_rows": rows}
import collections, numpy as np
g = collections.defaultdict(list)
for r in rows:
    g[r["view"]].append(r)
print("\\nrealistic (E=5, B=20, n_local=20):  view       n  PSNR            SSIM           chance SSIM (same k)")
for view, rs in g.items():
    k = rs[0]["n_candidates"]
    ps, ss = [r["psnr"] for r in rs], [r["ssim"] for r in rs]
    print(f"   {view:10s} {len(rs)}  {np.mean(ps):6.2f}+/-{np.std(ps):.2f}  {np.mean(ss):.3f}+/-{np.std(ss):.3f}   "
          f"{baselines.get(k, gi.chance_baseline(test_images, k, 200))['ssim_mean']:.3f} (k={k})")
"""

GI_FIG_CELL = """\
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
views = [v for v in ("plaintext", "masked", "aggregate") if (20, v) in examples]
fig, axes = plt.subplots(1 + len(views), 8, figsize=(12, 1.6 * (1 + len(views))))
truth = examples[(20, views[0])][1]
for c in range(8):
    axes[0, c].imshow((truth[c, 0] * 0.3081 + 0.1307).clamp(0, 1), cmap="gray")
for r, v in enumerate(views, start=1):
    rec = examples[(20, v)][0]
    for c in range(8):
        axes[r, c].imshow((rec[c, 0] * 0.3081 + 0.1307).clamp(0, 1), cmap="gray")
for r, name in enumerate(["true"] + views):
    axes[r, 0].set_ylabel(name)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Realistic FedAvg update (E=5, B=20, 20 local images): first 8 of 20")
fig.tight_layout()
out = f"{CKPT_REPO_DIR}/_results/fig_gi_realistic.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200); plt.close(fig)
print("saved", out)
"""


def build_gi_nb():
    return gen.nb([
        ("md", GI_TITLE),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL + "!pip install -q scikit-image\n"),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell("results-gi-realistic", ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", GI_DATA_CELL),
        ("code", GI_RUN_CELL),
        ("code", GI_FIG_CELL),
        ("code", _results_push_cell("gi_realistic.json", "GI2")),
    ])


# ---------------------------------------------------------------------------
# Sketch distortion + cost vs model size
# ---------------------------------------------------------------------------

DIST_TITLE = """\
# Sketch distortion on real updates, and proof cost vs model size (N7)

**Part 1.** V3 reads `||Pi q||^2 / (m * density)` as `||q||^2`. The ratio
r = `||Pi q||^2 / (m * density * ||q||^2)` is 1 on average; its spread is
how far an honest client near the bound can be wrongly rejected (r > 1)
or a cheater can slip a larger update through (r < 1). Measured on the
real clients' 16-bit quantized updates (`local_train_delta` + `quantize`)
at the initial weights and after 2 FedAvg rounds, for all 4 model x
dataset combinations, m in {1024, 2048, 4096, 8192, 16384}, 2 sketch seeds.

**Part 2 (N7).** The norm proof is always over the m = 8192 sketch, so its
cost is the same for every model size; only the projection grows with d.
Measured: projection time for d = 20,586 (tiny_cnn), 263,290
(small_resnet) and 23,528,522 (ResNet-50, 10 classes), and the norm proof
at m = 8192 once.

Hardware: Kaggle GPU T4 x2 (one used). Expected time: ~1.5-2 h.
Results: branch `results-sketch-distortion`.
"""

DIST_RUN_CELL = """\
import importlib, time
import numpy as np
import tools.sketch_distortion as sd
importlib.reload(sd)
from fl.models import build_model
M_LIST = [1024, 2048, 4096, 8192, 16384]
SEEDS = [b"distortion-seed-a", b"distortion-seed-b"]
DIST = {"hardware": HARDWARE, "m_list": M_LIST, "per_combo": {}}
t0 = time.time()
for ds_name, data in (("MNIST", case1_data), ("FEMNIST", case2_data)):
    ncls = 10 if ds_name == "MNIST" else 62
    for model_name in ("tiny_cnn", "small_resnet"):
        key = f"{model_name}+{ds_name}"
        DIST["per_combo"][key] = {}
        for fedavg_before in (0, 2):
            torch.manual_seed(CFG['seed'])
            mdl = build_model(model_name, num_classes=ncls, in_channels=1).to(device)
            qs = sd.real_quantized_updates(mdl, data['client_train'], CFG['local_training']['lr'],
                                           CFG['local_training']['local_epochs'], CFG['local_training']['batch_size'],
                                           fedavg_before, n_clients=len(data['client_train']), seed=CFG['seed'])
            for m in M_LIST:
                s = sd.summarize_ratios(sd.ratios(qs, m, SEEDS))
                DIST["per_combo"][key][f"m{m}_after{fedavg_before}"] = s
                print(f"{key:22s} after {fedavg_before} rounds  m={m:5d}: mean {s['mean']:.4f}  "
                      f"p01 {s['p01']:.4f}  p99 {s['p99']:.4f}  max|r-1| {s['max_abs_dev']:.4f}  "
                      f">1.05: {s['frac_above_1.05']:.3f}  <0.95: {s['frac_below_0.95']:.3f}")
            del mdl
            torch.cuda.empty_cache()
print(f"part 1 done in {(time.time()-t0)/60:.1f} min")
"""

SCALE_CELL = """\
t0 = time.time()
DIST["scale"] = {"projection": [sd.projection_time(d) for d in (20_586, 263_290, sd.RESNET50_PARAMS)],
                 "norm_proof_m8192": sd.norm_proof_time(8192)}
for p in DIST["scale"]["projection"]:
    print(f"projection d={p['d']:>11,}: {p['median_s']:.2f} s")
np_ = DIST["scale"]["norm_proof_m8192"]
print(f"norm proof at m=8192 (any d): prove {np_['prove_s']:.2f} s, verify {np_['verify_s']:.2f} s")
print(f"part 2 done in {(time.time()-t0)/60:.1f} min")
"""


def build_distortion_nb():
    c1 = dict(COMBOS["TINY_CNN_MNIST"])
    c2 = dict(COMBOS["TINY_CNN_FEMNIST"])
    return gen.nb([
        ("md", DIST_TITLE),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("code", gen.dataset_cell(c1)),
        ("code", gen.dataset_cell(c2)),
        ("code", "import torch\ndevice = 'cuda' if torch.cuda.is_available() else 'cpu'\n"),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell("results-sketch-distortion", ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", DIST_RUN_CELL),
        ("code", SCALE_CELL),
        ("code", _results_push_cell("sketch_distortion_and_scale.json", "DIST")),
    ])


NOTEBOOKS = {f"RUN_OVERHEAD_LADDER_{slug}.ipynb": (lambda s=slug, c=cfg: build_ladder_nb(s, c))
             for slug, cfg in COMBOS.items()}
NOTEBOOKS["RUN_GI_REALISTIC.ipynb"] = build_gi_nb
NOTEBOOKS["RUN_SKETCH_DISTORTION_AND_SCALE.ipynb"] = build_distortion_nb

if __name__ == "__main__":
    for name, fn in NOTEBOOKS.items():
        with open(os.path.join(NB_DIR, name), "w") as f:
            json.dump(fn(), f, indent=1)
        print("wrote", name)
