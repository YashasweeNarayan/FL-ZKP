"""Generates RUN_FINAL_PROTOCOL_CHECK.ipynb (2026-12-06): one Kaggle notebook
that re-checks, on the protocol as it now stands, the two things the
manuscript reports from runs made before the last fixes:

  Part A  tiny_cnn + MNIST, 7 of 50 clients attacking (A1 model replacement),
          4 rounds, every submission through the 3-hop mixnet, with the final
          R_cons (VRF tag), V6 sampling check, strong Fiat-Shamir and batched
          wraparound verification. PASS/FAIL: every attacker rejected every
          round it submits (by V3 if sampled, by V6 if not), every opened
          identity is a real attacker, no honest client opened, accuracy.
          Optional clean comparison (RUN_CLEAN = True, about +1 h).
  Part B  gradient inversion with a recognition metric: an independent MLP
          trained on clean MNIST reads each reconstruction; the share it labels
          correctly is compared with 10 % chance, with the same classifier on
          noise, and across plaintext / masked / aggregate views.

Results: branch `results-final-protocol-check`, file final_protocol_check.json.

Run with:  python3 notebooks/_build_final_protocol_check_notebook.py
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
from _build_research_fix_notebooks import GPU_CELL, KAGGLE_REPO_DIR, _results_push_cell  # noqa: E402

BRANCH = "results-final-protocol-check"
CFG_TINY_MNIST = {"case_prefix": "case1", "dataset_label": "MNIST", "model": "tiny_cnn", "num_classes": 10,
                  "model_note": "~20.6K params (WhiteCloak's MNIST CNN scale)."}
ROUNDS = 4

TITLE = f"""\
# Final-protocol check -- attack run + gradient-inversion recognition metric

**Why this run.** The headline attack runs (7 of 50 attackers, 20 rounds,
3 seeds) were made before the last protocol changes: R_cons now carries the
public VRF tag, the server enforces V6 (sampled <=> non-empty update),
every proof uses strong Fiat-Shamir, the 40 wraparound tests are verified
in one batch, and submissions cross the 3-hop mixnet. This notebook shows
the reported security behaviour still holds on that final protocol.

**Part A -- attack run.** tiny_cnn + MNIST, 50 clients, {ROUNDS} rounds,
clients 7 of 50 (`fl/attacks/mvp_matrix.py`) submit the A1 model-replacement
update every round through the real pipeline, `anon_transport=True`.
PASS needs all of:
1. no attacker update is ever accepted;
2. each attacker rejection names V3 (sampled) or V6 (not sampled);
3. every identity the committee opens is a real attacker;
4. no honest client is ever opened;
5. accuracy is reported every round (honest clients keep training).

`RUN_CLEAN = True` adds the same {ROUNDS} rounds with no attacker, for the
accuracy comparison and a 0-false-opening check (about +1 h).

**Part B -- recognisability of gradient-inversion reconstructions.**
Best-match SSIM rated readable plaintext reconstructions below the chance
baseline. Here an independent 784-512-256-10 MLP, trained on clean MNIST
train (a different architecture from both attacked models), labels each
reconstruction; the score is the share labelled with the true digit.
Baselines: 10 % (uniform chance), the MLP on pure noise, and the masked view.
Settings: realistic FedAvg update (E = 5, B = 20, 20 images/client, 12
clients), same as `RUN_GI_REALISTIC`; and a subset of part 1's single-
gradient grid (tiny_cnn, B = 1 and 4, Inverting Gradients, 8 targets).

**Hardware:** Kaggle GPU T4 x2 (one used).
**Expected GPU time:** about 2 h (Part A about 65 min, Part B about 40 min,
setup about 10 min); about 3 h with `RUN_CLEAN = True`.
Results: branch `{BRANCH}`, file `final_protocol_check.json`.
"""

ATTACK_CELL = f"""\
# Part A: 7 of 50 attackers on the final protocol, through the mixnet.
import copy, time
import numpy as np
import torch
from fl.round_loop import run_training_loop, bootstrap_norms_from_model_dim, release_gpu_memory
from fl.models import unflatten_to_state_dict
from attacks.a1_scaling import craft_scaled_update
from fl.attacks.mvp_matrix import CHEATER_INDICES

ROUNDS = {ROUNDS}
RUN_CLEAN = False          # True -> also run {ROUNDS} clean rounds (about +1 h)
INIT_STATE = copy.deepcopy(model.state_dict())   # the clean comparison starts from the same weights
_eval_images, _eval_labels = case1_data['test']

def _eval_fn(round_idx, w_t_now):
    dev = next(model.parameters()).device
    model.load_state_dict(unflatten_to_state_dict(w_t_now.to(dev), model_shapes))
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(_eval_images), 512):
            correct += (model(_eval_images[i:i + 512].to(dev)).argmax(1) == _eval_labels[i:i + 512].to(dev)).sum().item()
    return {{"acc": correct / len(_eval_images)}}

def _root_norms(tag):
    return bootstrap_norms_from_model_dim(model_dim=dim, sketch_dim=CFG['sketch']['m'],
                                          sketch_seed=f"bootstrap-final-check-{{tag}}".encode(),
                                          quant_bits=16, rng=np.random.default_rng(CFG['seed']))

CHEATER_CLIENT_IDX = list(CHEATER_INDICES)
w_target = np.random.default_rng(CFG['seed'] + 99).normal(0, 1.0, size=dim)
malicious_delta = craft_scaled_update(flat_w.cpu().numpy().astype(np.float64), w_target)
print("attackers:", CHEATER_CLIENT_IDX, "| crafted delta norm:", float(np.linalg.norm(malicious_delta)))

_log_start = len(traceability_log)
_t0 = time.perf_counter()
_, attack_history = run_training_loop(
    model=model, model_dim=dim, client_datasets=case1_data['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=_root_norms("attack7"), CFG=CFG, rounds=ROUNDS,
    anon_transport=True, mix_cell_size=CFG['mixnet']['cell_size_bytes'],
    cheater_client_idx=CHEATER_CLIENT_IDX, cheater_force_delta=malicious_delta,
    eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged)
attack_seconds = time.perf_counter() - _t0
attack_trace = traceability_log[_log_start:]
release_gpu_memory()
print(f"attack run: {{attack_seconds/60:.1f}} min for {{ROUNDS}} rounds")
"""

VERDICT_CELL = """\
# Part A verdict, computed only from the run's own history and opening log.
def _reason_kind(reasons):
    text = " ".join(reasons) if isinstance(reasons, (list, tuple)) else str(reasons)
    kinds = sorted({k for k in ("V1", "V2", "V3", "V4", "V5", "V6") if k + "_" in text or k + " " in text or text.startswith(k)})
    return kinds or ["other: " + text[:60]]

per_round, accepted_attackers, unexplained = [], [], []
reason_counts = {}
for h in attack_history:
    if h.get("aborted"):
        per_round.append({"round": h.get("round"), "aborted": True, "reason": h.get("reason")})
        print(f"round {h.get('round')}: ABORTED -- {h.get('reason')}")
        continue
    rej = h.get("rejected_reasons") or {}
    acc_idx = set(h.get("accepted_client_indices", []))
    row = {"round": h["round"], "aborted": False, "acc": (h.get("eval") or {}).get("acc"),
           "n_accepted": len(acc_idx), "attackers": {}}
    for i in CHEATER_CLIENT_IDX:
        if i in acc_idx:
            accepted_attackers.append((h["round"], i))
            row["attackers"][i] = "ACCEPTED"
        elif i in rej:
            kinds = _reason_kind(rej[i])
            row["attackers"][i] = kinds
            for k in kinds:
                reason_counts[k] = reason_counts.get(k, 0) + 1
            if not ({"V3", "V6"} & set(kinds)):
                unexplained.append((h["round"], i, rej[i]))
        else:
            row["attackers"][i] = "absent"
    honest_rejected = sorted(i for i in rej if i not in CHEATER_CLIENT_IDX)
    row["honest_rejected"] = {i: rej[i] for i in honest_rejected}
    per_round.append(row)
    print(f"round {h['round']}: acc={row['acc']}, accepted={row['n_accepted']}, attackers={row['attackers']}, "
          f"honest rejected={honest_rejected}")

opened = [e for e in attack_trace if e["opened"]]
opened_correct = [e for e in opened if e.get("opened_is_attacker")]
opened_wrong = [e for e in opened if not e.get("opened_is_attacker")]
checks = {
    "no_attacker_update_accepted": not accepted_attackers,
    "every_attacker_rejection_is_V3_or_V6": not unexplained,
    "every_opened_identity_is_an_attacker": not opened_wrong,
    "at_least_one_opening": len(opened) > 0,
    "accuracy_reported_every_completed_round": all(r.get("acc") is not None for r in per_round if not r["aborted"]),
}
print("\\nrejection reasons over all attacker submissions:", reason_counts)
print(f"openings: {len(opened)} ({len(opened_correct)} attackers, {len(opened_wrong)} honest)")
print(f"distinct attackers opened: {sorted({e['opened_client_index'] for e in opened_correct})}")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("\\nPART A:", "PASS" if all(checks.values()) else "FAIL")
PART_A = {"rounds": ROUNDS, "attackers": CHEATER_CLIENT_IDX, "seconds": attack_seconds, "per_round": per_round,
          "rejection_reason_counts": reason_counts, "accepted_attacker_submissions": accepted_attackers,
          "unexplained_rejections": [list(map(str, u)) for u in unexplained],
          "openings": attack_trace, "checks": checks, "pass": all(checks.values())}
"""

CLEAN_CELL = """\
# Optional clean comparison (RUN_CLEAN = True in the Part A cell): same weights,
# same rounds, no attacker. Expect no rejection-driven openings.
PART_A_CLEAN = None
if RUN_CLEAN:
    model.load_state_dict(INIT_STATE)
    CHEATER_CLIENT_IDX = []          # the opening handler now treats every opening as a false accusation
    _log_start = len(traceability_log)
    _t0 = time.perf_counter()
    _, clean_history = run_training_loop(
        model=model, model_dim=dim, client_datasets=case1_data['client_train'],
        ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
        pk_trace=PK_trace, server_root_norms=_root_norms("clean"), CFG=CFG, rounds=ROUNDS,
        anon_transport=True, mix_cell_size=CFG['mixnet']['cell_size_bytes'],
        eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged)
    clean_trace = traceability_log[_log_start:]
    release_gpu_memory()
    clean_rows = [{"round": h["round"], "aborted": h.get("aborted", False),
                   "acc": (h.get("eval") or {}).get("acc"),
                   "n_accepted": len(h.get("accepted_client_indices", [])),
                   "rejected": {str(i): r for i, r in (h.get("rejected_reasons") or {}).items()}}
                  for h in clean_history]
    for r in clean_rows:
        print(r)
    n_false = sum(1 for e in clean_trace if e["opened"])
    print(f"clean run: {n_false} opening(s) (expected 0)")
    PART_A_CLEAN = {"seconds": time.perf_counter() - _t0, "per_round": clean_rows, "openings": clean_trace,
                    "false_openings": n_false}
else:
    print("RUN_CLEAN is False -- skipped")
"""

GI_CELL = """\
# Part B: recognisability of gradient-inversion reconstructions.
import importlib, time, collections
import numpy as np
import torch
import tools.gradient_inversion as gi
importlib.reload(gi)
from fl.data_iid import load_mnist_from_torchvision
(train_images, train_labels), (test_images, test_labels) = load_mnist_from_torchvision(root="/kaggle/working/mnist_data")
gdev = "cuda" if torch.cuda.is_available() else "cpu"
QUICK = False              # True -> about 10 min smoke run
t0 = time.time()

clf, clf_acc = gi.train_recognizer(train_images, train_labels, test_images, test_labels, epochs=3, device=gdev,
                                   seed=CFG['seed'])
noise_rate = gi.noise_recognition_rate(clf, n=2000, seed=CFG['seed'])
print(f"recognizer: clean MNIST test accuracy {clf_acc:.4f}; on pure noise {noise_rate:.3f}; uniform chance 0.100")

realistic_rows, realistic_examples = gi.run_realistic(
    test_images.to(gdev), test_labels.to(gdev), n_targets=(1 if QUICK else 4), k_clients=12, n_local=(20,),
    epochs=CFG['local_training']['local_epochs'], batch_size=CFG['local_training']['batch_size'],
    lr=CFG['local_training']['lr'], iters=(100 if QUICK else 1500), iters_aggregate=(50 if QUICK else 600),
    device=gdev, seed=CFG['seed'], recognizer=clf)

grid_rows = gi.run(test_images.to(gdev), test_labels.to(gdev), models=("tiny_cnn",), batch_sizes=(1, 4),
                   k_clients=12, n_targets=(2 if QUICK else 8), iters=(200 if QUICK else 2000), methods=("ig",),
                   device=gdev, seed=CFG['seed'], recognizer=clf)

def _by_view(rows, key="recognition"):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r.get("batch"), r["view"])].append(r[key])
    return {f"B={b} {v}": {"mean": float(np.mean(x)), "std": float(np.std(x)), "n": len(x)} for (b, v), x in g.items()}

realistic_summary = _by_view(realistic_rows)
realistic_client0 = _by_view([r for r in realistic_rows if r["view"] == "aggregate"], "recognition_client0")
grid_summary = _by_view(grid_rows)
print("\\nrealistic FedAvg update (E=5, B=20, 20 images/client) -- share recognised as the true digit:")
for k, v in realistic_summary.items():
    print(f"  {k:22s} {v['mean']:.3f} +/- {v['std']:.3f}  (n={v['n']})")
for k, v in realistic_client0.items():
    print(f"  {k:22s} client 0's 20 slots only: {v['mean']:.3f} +/- {v['std']:.3f}")
print("single-gradient grid (tiny_cnn, Inverting Gradients):")
for k, v in grid_summary.items():
    print(f"  {k:22s} {v['mean']:.3f} +/- {v['std']:.3f}  (n={v['n']})")
print(f"baselines: uniform chance 0.100, recognizer on noise {noise_rate:.3f}, recognizer on true images {clf_acc:.3f}")
PART_B = {"quick": QUICK, "seconds": time.time() - t0,
          "recognizer": {"arch": "MLP 784-512-256-10", "train": "MNIST train, 3 epochs",
                         "clean_test_acc": clf_acc, "noise_rate": noise_rate, "uniform_chance": 0.1},
          "realistic_rows": realistic_rows, "realistic_summary": realistic_summary,
          "realistic_aggregate_client0": realistic_client0,
          "grid_rows": grid_rows, "grid_summary": grid_summary}
"""

COLLECT_CELL = """\
FINAL_CHECK = {"hardware": HARDWARE, "part_a_attack": PART_A, "part_a_clean": PART_A_CLEAN, "part_b_gi_recognition": PART_B}
print("Part A:", "PASS" if PART_A["pass"] else "FAIL",
      "| Part B realistic:", {k: round(v["mean"], 3) for k, v in PART_B["realistic_summary"].items()})
"""


def build():
    return gen.nb([
        ("md", TITLE),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL + "!pip install -q scikit-image\n"),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("code", gen.dataset_cell(CFG_TINY_MNIST)),
        ("code", gen.RING_CELL),
        ("code", gen.OPENING_HANDLER_CELL),
        ("code", gen.model_cell(CFG_TINY_MNIST)),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell(BRANCH, ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("md", "## Part A -- 7 of 50 attackers on the final protocol"),
        ("code", ATTACK_CELL),
        ("code", VERDICT_CELL),
        ("code", CLEAN_CELL),
        ("md", "## Part B -- gradient inversion: can an independent classifier read the reconstructions?"),
        ("code", GI_CELL),
        ("code", COLLECT_CELL),
        ("code", _results_push_cell("final_protocol_check.json", "FINAL_CHECK")),
    ])


NOTEBOOKS = {"RUN_FINAL_PROTOCOL_CHECK.ipynb": build}

if __name__ == "__main__":
    for name, fn in NOTEBOOKS.items():
        with open(os.path.join(NB_DIR, name), "w") as f:
            json.dump(fn(), f, indent=1)
        print("wrote", name)
