"""Builds notebooks/gi_cohort/RUN_GI_COHORT_{INIT,R10,R20}.ipynb (omit.md item 2).

What Table 8 / Fig. 10 could not say: how leakage of one client's real
update falls as the server sums more clients, and whether that changes once
the model is trained. One notebook per training stage (each ~3-5 h on a T4):

  INIT  a fresh tiny_cnn (as the current Table 8)        + single-gradient B = 1
        examples (attacker's best case) for the redrawn figure
  R10   the global model after 10 rounds of the clean final-code run (T1)
  R20   the global model after 20 rounds of the same run

Per stage: 4 target clients, each with 20 MNIST test images; JANUS-FL's own
client update (E = 5, B = 20, lr = 0.01); views plaintext (k = 1), masked
(k = 1), and the sum of k = 4, 12, 24 clients' updates; Inverting Gradients'
FedAvg variant with every label known (attacker-favourable); best-match SSIM
against the chance baseline for the same number of candidates, and an
independent MNIST classifier's recognition of the reconstructions.

The trained weights come from the checkpoints the T1 run pushed to branch
results-clean-final-tiny-cnn-mnist (after rounds 10 and 20).

Usage: python notebooks/_build_gi_cohort_notebooks.py <commit> <branch>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _build_seeded_final_runs import CKPT_CELL, code, md  # noqa: E402

OUTDIR = os.path.join(HERE, "gi_cohort")
STAGES = {
    "INIT": dict(label="fresh initialisation (round 0)", ckpt=None),
    "R10": dict(label="global model after 10 rounds", ckpt="_checkpoints/case1_tiny_cnn_clean_medianclip_r10.pt"),
    "R20": dict(label="global model after 20 rounds", ckpt="_checkpoints/case1_tiny_cnn_clean_medianclip_r20.pt"),
}
SOURCE_BRANCH = "results-clean-final-tiny-cnn-mnist"
KS = (1, 4, 12, 24)


def clone_cell(commit, branch):
    return f"""
# 1. Clone the repo and pin the code to commit {commit} (branch {branch}).
import os, subprocess
PINNED_COMMIT = "{commit}"
if not os.path.exists('/content/FL-ZKP'):
    !git clone https://github.com/YashasweeNarayan/FL-ZKP.git /content/FL-ZKP
!cd /content/FL-ZKP && git fetch -q origin {branch} && git checkout -q --detach {commit}
%cd /content/FL-ZKP
HEAD_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd="/content/FL-ZKP").stdout.strip()
print("running code at", HEAD_COMMIT)
assert HEAD_COMMIT.startswith(PINNED_COMMIT), f"expected {{PINNED_COMMIT}}, got {{HEAD_COMMIT}}"
"""


TEST_CELL = """
# 2b. The sweep's own tests on this machine; the run starts only if they pass.
!pip install -q scikit-image pytest
r = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "tests/test_gi_cohort.py", "tests/test_gi_recognition.py"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:])
assert r.returncode == 0, "tests failed -- do not run the sweep"
"""

DATA_CELL = """
# 5. MNIST: the attack targets come from the test split; the recognizer trains on the train split.
import torch
from fl.data_iid import load_mnist_from_torchvision
(train_images, train_labels), (test_images, test_labels) = load_mnist_from_torchvision(root="/kaggle/working/mnist_data")
device = "cuda" if torch.cuda.is_available() else "cpu"
print("train", tuple(train_images.shape), "| test", tuple(test_images.shape), "| device", device)
"""

WEIGHTS_CELL = """
# 6. Starting model for this stage.
STAGE = "{stage}"
CKPT_IN_BRANCH = {ckpt!r}
W_INIT = None
if CKPT_IN_BRANCH:
    # Fetch only that file from the run's results branch (public read, no token needed).
    _p = subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "{source}"], cwd="/content/FL-ZKP",
                        capture_output=True, text=True)
    assert _p.returncode == 0, _p.stderr
    _local = "/kaggle/working/" + os.path.basename(CKPT_IN_BRANCH)
    with open(_local, "wb") as f:
        f.write(subprocess.run(["git", "show", "FETCH_HEAD:" + CKPT_IN_BRANCH], cwd="/content/FL-ZKP",
                               capture_output=True, check=True).stdout)
    from fl.round_loop import load_checkpoint
    _ck = load_checkpoint(_local)
    W_INIT = _ck["w_t"].float()
    print(f"loaded {{CKPT_IN_BRANCH}}: global model after round index {{_ck['round']}} "
          f"({{_ck['round'] + 1}} rounds), {{W_INIT.numel()}} parameters")
    # Its accuracy on the full test set, so the paper can say how trained it is.
    from fl.models import build_model
    import tools.gradient_inversion as gi
    _m = build_model("tiny_cnn", 10, 1).to(device)
    _m.load_state_dict(gi._state_from_flat(_m, W_INIT.to(device)))
    _m.eval()
    with torch.no_grad():
        STAGE_ACC = sum((_m(test_images[i:i + 1000].to(device)).argmax(1) == test_labels[i:i + 1000].to(device)).sum().item()
                        for i in range(0, len(test_images), 1000)) / len(test_images)
    print(f"test accuracy of this model: {{STAGE_ACC:.4f}}")
else:
    STAGE_ACC = None
    print("fresh tiny_cnn initialisation, as the current Table 8")
"""

RUN_CELL = """
# 7. The sweep. QUICK = True is a ~10-minute check of the whole notebook, not a result.
import importlib, time, collections
import numpy as np
import tools.gradient_inversion as gi
importlib.reload(gi)
QUICK = False
KS = {ks}
N_LOCAL = 20
t0 = time.time()
recognizer, rec_acc = gi.train_recognizer(train_images, train_labels, test_images, test_labels,
                                          epochs=3, device=device, seed=CFG['seed'])
noise_rec = gi.noise_recognition_rate(recognizer, n=2000, seed=CFG['seed'])
print(f"recognizer test accuracy {{rec_acc:.4f}} | recognition of pure noise {{noise_rec:.3f}} (chance 0.1)")
baselines = {{N_LOCAL * k: gi.chance_baseline(test_images, N_LOCAL * k, trials=(50 if QUICK else 500), seed=CFG['seed'])
             for k in KS}}
rows, examples = gi.run_cohort(
    test_images.to(device), test_labels.to(device), w_init=W_INIT, ks=KS, n_targets=(1 if QUICK else 4),
    n_local=N_LOCAL, epochs=CFG['local_training']['local_epochs'], batch_size=CFG['local_training']['batch_size'],
    lr=CFG['local_training']['lr'], iters=(100 if QUICK else 1500), iters_aggregate=(50 if QUICK else 600),
    device=device, seed=CFG['seed'], recognizer=recognizer, stage=STAGE)
single_rows = []
if STAGE == "INIT":
    # Attacker's best case for the figure's first panel: one image, one gradient (Table 8's B = 1 row).
    single_rows = gi.run(test_images.to(device), test_labels.to(device), models=("tiny_cnn",), batch_sizes=(1,),
                         k_clients=12, n_targets=(2 if QUICK else 8), iters=(100 if QUICK else 2000), methods=("ig",),
                         device=device, seed=CFG['seed'], recognizer=recognizer, keep_all_examples=True,
                         save_examples_to="/kaggle/working/gi_single_examples.pt")
seconds = time.time() - t0

g = collections.defaultdict(list)
for r in rows:
    g[(r["view"], r["k_clients"])].append(r)
print(f"\\nstage {{STAGE}} (test acc {{STAGE_ACC}}): view       k   SSIM            chance SSIM   recognised (client 0)")
summary = []
for (view, k), rs in g.items():
    ss = [r["ssim"] for r in rs]; rc = [r["recognition_client0"] for r in rs]
    ch = baselines[rs[0]["n_candidates"]]["ssim_mean"]
    summary.append({{"view": view, "k_clients": k, "n_targets": len(rs), "ssim_mean": float(np.mean(ss)),
                    "ssim_std": float(np.std(ss)), "chance_ssim": ch, "n_candidates": rs[0]["n_candidates"],
                    "recognition_client0_mean": float(np.mean(rc))}})
    print(f"   {{view:10s}} {{k:2d}}  {{np.mean(ss):.3f}}+/-{{np.std(ss):.3f}}   {{ch:.3f}}         {{np.mean(rc):.3f}}")
print(f"{{seconds/3600:.2f}} h")
"""

FIG_CELL = """
# 8. Working figure for this stage (the paper's figure is redrawn from the saved tensors).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
keys = [("plaintext", 1), ("masked", 1)] + [("aggregate", k) for k in KS if k > 1]
fig, axes = plt.subplots(1 + len(keys), 8, figsize=(9, 1.2 * (1 + len(keys))))
truth = examples[(STAGE, "plaintext", 1)][1]
show = lambda a, img: (a.imshow((img[0] * 0.3081 + 0.1307).clamp(0, 1), cmap="gray", vmin=0, vmax=1))
for c in range(8):
    show(axes[0, c], truth[c])
for r, (v, k) in enumerate(keys, start=1):
    for c in range(8):
        show(axes[r, c], examples[(STAGE, v, k)][0][c])
for r, name in enumerate(["true"] + [f"{{v}}" + (f" k={{k}}" if v == "aggregate" else "") for v, k in keys]):
    axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"{label}: first 8 of client 0's 20 images", fontsize=9)
fig.tight_layout()
os.makedirs(f"{{CKPT_REPO_DIR}}/_results", exist_ok=True)
fig.savefig(f"{{CKPT_REPO_DIR}}/_results/fig_gi_cohort_{{STAGE.lower()}}.png", dpi=200); plt.close(fig)
"""

SAVE_CELL = """
# 9. Save rows, summary and example tensors; push to this notebook's results branch.
import shutil
RESULT = {{"stage": STAGE, "stage_label": "{label}", "stage_checkpoint": CKPT_IN_BRANCH,
          "stage_checkpoint_branch": "{source}" if CKPT_IN_BRANCH else None, "stage_test_acc": STAGE_ACC,
          "commit": HEAD_COMMIT, "hardware": HARDWARE, "quick": QUICK, "seconds": seconds,
          "settings": {{"model": "tiny_cnn", "data": "MNIST test split", "n_local": N_LOCAL, "ks": list(KS),
                       "epochs": CFG['local_training']['local_epochs'], "batch": CFG['local_training']['batch_size'],
                       "lr": CFG['local_training']['lr'], "attack": "Inverting Gradients, FedAvg variant, labels known",
                       "iters": 100 if QUICK else 1500, "iters_aggregate": 50 if QUICK else 600}},
          "recognizer_test_acc": rec_acc, "noise_recognition": noise_rec,
          "chance_baselines": baselines, "summary": summary, "rows": rows, "single_gradient_rows": single_rows}}
_path = f"{{CKPT_REPO_DIR}}/_results/gi_cohort_{{STAGE.lower()}}.json"
with open(_path, "w") as f:
    json.dump(RESULT, f, indent=1, default=str)
torch.save({{str(k): v for k, v in examples.items()}}, f"{{CKPT_REPO_DIR}}/_results/gi_cohort_{{STAGE.lower()}}_examples.pt")
if os.path.exists("/kaggle/working/gi_single_examples.pt"):
    shutil.copy("/kaggle/working/gi_single_examples.pt", f"{{CKPT_REPO_DIR}}/_results/gi_single_examples.pt")
print("wrote", _path)
push_checkpoint_to_git(_path, f"gi cohort {{STAGE}}")
"""


def build(commit, branch, stage):
    st = STAGES[stage]
    out_branch = f"results-gi-cohort-{stage.lower()}"
    base = json.load(open(os.path.join(HERE, "RUN_FINAL_CHECK_RECHECK_TINY_CNN_MNIST.ipynb")))
    c = base["cells"]
    heads = ["".join(x["source"]).split("\n")[0] for x in c]
    assert heads[2].startswith("# 2. Install") and heads[4].startswith("# 3. Sanity") and heads[6].startswith("# Hardware")
    assert heads[7].startswith("# 4. Load config")
    cells = [md(f"""
# Gradient inversion vs cohort size: {st['label']} (commit {commit})

How much of ONE client's real update can a server reconstruct, when it sees that
update alone (plaintext), masked (what JANUS-FL transmits), or summed with
k = 4, 12 or 24 other clients' updates? Client update as deployed (E = 5, B = 20,
lr = 0.01), 20 MNIST images per client, attacker knows every label (best case).
Starting model: {st['label']}.

**Before you start:** GPU on (T4 is enough), Add-ons -> Secrets -> `GITHUB_TOKEN` on.
Time: about 3-5 h (`QUICK = True` in cell 7: ~10 min, a check only).
Results: branch `{out_branch}`, files `_results/gi_cohort_{stage.lower()}.*`.
"""), code(clone_cell(commit, branch)), c[2], c[3], c[4], code(TEST_CELL), c[6], c[7],
             code(CKPT_CELL.format(branch=out_branch)),
             code(DATA_CELL), code(WEIGHTS_CELL.format(stage=stage, ckpt=st["ckpt"], source=SOURCE_BRANCH)),
             code(RUN_CELL.format(ks=KS)), code(FIG_CELL.format(label=st["label"])),
             code(SAVE_CELL.format(label=st["label"], source=SOURCE_BRANCH))]
    base["cells"] = cells
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"RUN_GI_COHORT_{stage}.ipynb")
    json.dump(base, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    for s in STAGES:
        print(build(sys.argv[1], sys.argv[2], s))
