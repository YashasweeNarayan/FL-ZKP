"""Generates the corrected re-runs of the three bound-relative baseline attacks
(FIX.md 2026-12-07, "baseline-attack grid unit mismatch"):

  RUN_NORM_ATTACK_FIXED_SCALE.ipynb    scale to 0.95 x bound, 10 rounds
  RUN_NORM_ATTACK_FIXED_NOISE.ipynb    Gaussian noise of norm 0.5 x bound, 10 rounds
  RUN_NORM_ATTACK_FIXED_LOWSLOW.ipynb  scale to 0.3 x bound, 25 rounds (one full epoch)

Until 2026-12-07 the transforms received B_t in quantized units and scaled
the FLOAT update to it, i.e. 2**16 times past the bound; fl/round_loop.py now
passes bound_in_update_units(B_t). Setting: tiny_cnn + MNIST, 10 of 50
attackers (20 %), final protocol, mixnet off (as in the original grid).

Run with:  python3 notebooks/_build_corrected_norm_attack_notebooks.py
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
from _build_research_fix_notebooks import GPU_CELL, KAGGLE_REPO_DIR, _results_push_cell  # noqa: E402

CFG_TINY_MNIST = {"case_prefix": "case1", "dataset_label": "MNIST", "model": "tiny_cnn", "num_classes": 10,
                  "model_note": "~20.6K params."}
N_CHEATERS = 10

ATTACKS = {
    "SCALE": dict(slug="scale", label="scale to 0.95 x bound", rounds=10, est="~2.5-3 h",
                  expr="lambda d, bt: craft_scale_to_threshold(d, bt, rng=_attack_rng)",
                  question="Does an update just under the bound pass V3, and does norm-only evidence flag it?"),
    "NOISE": dict(slug="noise", label="Gaussian noise of norm 0.5 x bound", rounds=10, est="~2.5-3 h",
                  expr="lambda d, bt: craft_gaussian_noise(d, sigma=0.5 * bt / np.sqrt(d.size), rng=_attack_rng)",
                  question="Does honest update + noise of half the bound pass V3, and is it flagged?"),
    "LOWSLOW": dict(slug="lowslow", label="scale to 0.3 x bound", rounds=25, est="~6-7 h",
                    expr="lambda d, bt: craft_low_and_slow(d, bt, rng=_attack_rng)",
                    question="Over one full epoch (25 rounds), does a small persistent update cross theta?"),
    "CLEAN": dict(slug="clean", label="no attacker (bound check)", rounds=10, est="~2.5-3 h",
                  expr="None", n_cheaters_override=0,
                  question="With the bound bootstrapped from real server-side updates, are honest clients ever rejected?"),
}

TITLE = """\
# Corrected norm-relative attack: {label} ({rounds} rounds)

**v2 (2026-12-08).** The first corrected runs showed two more bugs, now fixed:
the round-0 bound came from synthetic updates (~736 in float-norm units, far
above real updates), and the bound update counted the zero updates of
unsampled clients, so it shrank by 0.7x every round. v2 bootstraps the bound
and theta from real updates trained on the server's root set and updates it
from sampled submissions only. New branch names, so nothing resumes from v1.

**Why this re-run.** The baseline-attack grid (2026-11) passed the round's
bound B_t, which is a norm of the *quantized* update (x 2^16), to attacks that
scale the *float* update. "Scale to threshold", "low and slow" and the noise
attack therefore sent updates about 65,000 times past the bound, and V3's
rejections of them say nothing about attacks near the bound.
`fl/round_loop.py` now passes `bound_in_update_units(B_t)`; this notebook
re-runs the attack with the corrected units.

**Question:** {question}

Setting: tiny_cnn + MNIST, 50 clients, clients 0-9 attacking (20 %), final
protocol, {rounds} rounds, epoch length 25. Reported per round: which
attackers V3 accepted, accuracy, openings and whom they named.

Hardware: Kaggle GPU T4 x2 (one used). Expected time: {est}.
Results: branch `results-fixed-norm-attack-{slug}-v2` (checkpointed every round;
re-run from the top to resume after a disconnect).
"""

RUN_CELL = """\
import time
import numpy as np
import torch
from fl.round_loop import run_training_loop, bootstrap_norms_from_server_root, release_gpu_memory, load_checkpoint
from fl.models import unflatten_to_state_dict
from attacks.baseline_norm_attacks import craft_gaussian_noise, craft_scale_to_threshold, craft_low_and_slow

ROUNDS = {rounds}
CHEATER_CLIENT_IDX = list(range({n_cheaters}))
CKPT_PATH = f"{{CKPT_DIR}}/case1_tiny_cnn_fixed_{slug}_v2_r{{ROUNDS}}.pt"
# v2 (FIX.md 2026-12-08): round-0 bound and theta calibration from REAL updates
# trained on the server's own root set, not from synthetic deltas.
root_norms = bootstrap_norms_from_server_root(model, case1_data['server_root'], CFG, n_samples=10,
                                              subset_size=950, seed=CFG['seed'])
_attack_rng = np.random.default_rng(CFG['seed'] + 4242)
cheater_delta_transform = {expr}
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

resume_from = load_checkpoint(CKPT_PATH) if os.path.exists(CKPT_PATH) else None
if resume_from is not None:
    print("resuming after round", resume_from['round'])
_t0 = time.perf_counter()
_, history = run_training_loop(
    model=model, model_dim=dim, client_datasets=case1_data['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=root_norms, CFG=CFG, rounds=ROUNDS,
    checkpoint_path=CKPT_PATH, resume_from=resume_from, on_checkpoint_saved=push_checkpoint_to_git,
    cheater_client_idx=CHEATER_CLIENT_IDX, cheater_delta_transform=cheater_delta_transform,
    eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged)
seconds = time.perf_counter() - _t0
release_gpu_memory()
"""

SUMMARY_CELL = """\
rows = []
for h in history:
    if h.get("aborted"):
        rows.append({{"round": h.get("round"), "aborted": True, "reason": h.get("reason")}})
        print(f"round {{h.get('round')}}: ABORTED -- {{h.get('reason')}}")
        continue
    rej = h.get("rejected_reasons") or {{}}
    acc_idx = set(h.get("accepted_client_indices", []))
    row = {{"round": h["round"], "aborted": False, "acc": (h.get("eval") or {{}}).get("acc"),
           "attackers_accepted": sorted(i for i in CHEATER_CLIENT_IDX if i in acc_idx),
           "attackers_rejected": {{str(i): rej[i] for i in CHEATER_CLIENT_IDX if i in rej}},
           "honest_rejected": {{str(i): rej[i] for i in rej if i not in CHEATER_CLIENT_IDX}},
           "theta": h.get("evidence_theta"), "newly_flagged": h.get("evidence_newly_flagged")}}
    rows.append(row)
    print(f"round {{row['round']}}: acc={{row['acc']}}, attackers accepted {{len(row['attackers_accepted'])}}/"
          f"{{len(CHEATER_CLIENT_IDX)}}, attackers rejected {{len(row['attackers_rejected'])}}, "
          f"honest rejected {{len(row['honest_rejected'])}}, newly flagged {{len(row['newly_flagged'] or [])}}")
opened = [e for e in traceability_log if e["opened"]]
print(f"\\nopenings: {{len(opened)}}; attackers named: {{sorted(e['opened_client_index'] for e in opened if e.get('opened_is_attacker'))}}; "
      f"honest named: {{sorted(e['opened_client_index'] for e in opened if not e.get('opened_is_attacker'))}}")
print("first opening round:", min((e['round'] for e in opened), default=None))
FIXED = {{"attack": "{label}", "rounds": ROUNDS, "n_attackers": len(CHEATER_CLIENT_IDX), "hardware": HARDWARE,
         "seconds_this_session": seconds, "per_round": rows, "openings": traceability_log}}
"""


def build(key):
    a = ATTACKS[key]
    fmt = dict(a, n_cheaters=a.get("n_cheaters_override", N_CHEATERS))
    branch = f"results-fixed-norm-attack-{a['slug']}-v2"
    return gen.nb([
        ("md", TITLE.format(**fmt)),
        ("code", gen.CLONE_CELL),
        ("code", gen.INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("code", gen.CONFIG_CELL),
        ("code", gen.dataset_cell(CFG_TINY_MNIST)),
        ("code", gen.RING_CELL),
        ("code", gen.OPENING_HANDLER_CELL),
        ("code", gen.model_cell(CFG_TINY_MNIST)),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell(branch, ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("code", RUN_CELL.format(**fmt)),
        ("code", SUMMARY_CELL.format(**fmt)),
        ("code", _results_push_cell(f"fixed_norm_attack_{a['slug']}_v2.json", "FIXED")),
    ])


NOTEBOOKS = {f"RUN_NORM_ATTACK_V2_{k}.ipynb": (lambda k=k: build(k)) for k in ATTACKS}

if __name__ == "__main__":
    for name, fn in NOTEBOOKS.items():
        with open(os.path.join(NB_DIR, name), "w") as f:
            json.dump(fn(), f, indent=1)
        print("wrote", name)
