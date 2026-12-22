"""Builds notebooks/seeded_final/RUN_SEEDED_{CLEAN,ATTACK7}_{CONFIG}_S{1,2,3}.ipynb (omit.md: seeds).

Why: the headline runs (seeds 1-3) seed the data split AND PyTorch (model init,
minibatch shuffling); the final-code runs seeded only the data split (config
seed 0), so Table 4 compared seeded headline runs with one unseeded final-code
run. These notebooks repeat the headline experiment on the final code with the
headline runs' exact seeding cells, so Table 4 can be built entirely from the
final code, seeds 1-3, with and without the seven attackers.

Built from notebooks/RUN_FINAL_CHECK_RECHECK_<CONFIG>.ipynb (same install,
tests, data, model, ring, committee and key-holder-checked opening handler),
pinned to the final code, with:
  - the headline seeding cell (random, numpy, torch, CUDA; CFG['seed'] = SEED)
    right after the config, and the headline re-seed right before the model;
  - 20 rounds, mix cascade off (as the headline runs; it affects transport only);
  - CLEAN: no attackers. ATTACK7: the headline/Part-A model-replacement
    attack (7 attackers, gamma = 100, the same crafted delta every round);
  - a checkpoint pushed every round to the run's own branch (resume after a
    disconnect), the opening log kept with it;
  - the GitHub token read from Kaggle Secrets (GITHUB_TOKEN), never stored.

Usage: python notebooks/_build_seeded_final_runs.py <commit>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "seeded_final")
CONFIGS = {
    "TINY_CNN_MNIST": "tiny_cnn + MNIST", "TINY_CNN_FEMNIST": "tiny_cnn + FEMNIST",
    "SMALL_RESNET_MNIST": "small_resnet + MNIST", "SMALL_RESNET_FEMNIST": "small_resnet + FEMNIST",
}
SEEDS = (1, 2, 3)
KINDS = ("CLEAN", "ATTACK7")


def src(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src(text)}


SEED_CELL = '''
# Seed for this run (identical to the headline runs' seeding cell).
# Controls the data partition (CFG['seed'] -> prepare_case1/prepare_case2),
# the bootstrap-norm rng and the attack's w_target (both read CFG['seed']),
# plus model init and minibatch shuffling (global RNGs). Crypto keys
# (Scalar.random), and therefore VRF sampling, stay random, as in the headline runs.
import random
import numpy as np
import torch
SEED = {seed}
CFG['seed'] = SEED
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
print(f"seed set to {{SEED}}")
'''

RESEED_CELL = '''
# Re-seed torch right before the model is built, so model init does not
# depend on how much RNG the dataset/ring cells above consumed (as the headline runs).
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
'''

CKPT_CELL = '''
# 7.5. Checkpoints and results on this run's own branch (resumes after a disconnect).
import os, subprocess, json
from getpass import getpass

CKPT_REPO_DIR = "/kaggle/working/FL-ZKP-checkpoints"
CKPT_BRANCH = "{branch}"

def _git(args, cwd=CKPT_REPO_DIR, check=True):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", "-c", "credential.helper="] + args, cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {{' '.join(args)}} failed:\\n{{r.stdout}}\\n{{r.stderr}}")
    return r

def _github_token():
    # Kaggle: Add-ons -> Secrets -> GITHUB_TOKEN, switched on FOR THIS NOTEBOOK
    # (a secret is attached per notebook; a new or copied notebook starts without it).
    why = ""
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if tok and tok.strip():
            print("token: from Kaggle Secrets (GITHUB_TOKEN)")
            return tok.strip()
        why = "the secret GITHUB_TOKEN is empty"
    except ImportError:
        why = "not running on Kaggle (no kaggle_secrets module)"
    except Exception as e:
        # The exception text says why (e.g. no secret attached to this notebook); it never contains the token.
        why = f"{{type(e).__name__}}: {{str(e)[:300]}}"
    if os.environ.get("GITHUB_TOKEN", "").strip():
        print("token: from the GITHUB_TOKEN environment variable")
        return os.environ["GITHUB_TOKEN"].strip()
    try:
        return getpass("Paste a GitHub PAT with push access to YashasweeNarayan/FL-ZKP (hidden input, not stored): ").strip()
    except Exception:
        # "Save & Run All" has no keyboard, so a prompt cannot work there.
        raise RuntimeError(
            "No GitHub token. Kaggle Secrets said: " + why + "\n"
            "Fix, in THIS notebook's editor: Add-ons -> Secrets -> make sure a secret labelled exactly "
            "GITHUB_TOKEN exists and its switch is ON for this notebook; Settings -> Internet ON. "
            "Then Save & Run All again. Nothing has run yet, so nothing is lost.") from None

if not os.path.exists(CKPT_REPO_DIR):
    _token = _github_token()
    _git(["clone", "--depth", "1", f"https://{{_token}}@github.com/YashasweeNarayan/FL-ZKP.git", CKPT_REPO_DIR], cwd=None)
    del _token
    _git(["config", "user.email", "yashasweenarayan.yn@gmail.com"])
    _git(["config", "user.name", "Yashaswee Narayan"])
    if _git(["fetch", "origin", f"{{CKPT_BRANCH}}:refs/remotes/origin/{{CKPT_BRANCH}}"], check=False).returncode == 0:
        _git(["checkout", "-B", CKPT_BRANCH, f"origin/{{CKPT_BRANCH}}"])
        print(f"found '{{CKPT_BRANCH}}' on GitHub -- resuming from it")
    else:
        _git(["checkout", "-b", CKPT_BRANCH])
        print(f"new branch '{{CKPT_BRANCH}}'")
CKPT_DIR = f"{{CKPT_REPO_DIR}}/_checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
TRACE_LOG_PATH = f"{{CKPT_DIR}}/opening_log.json"

def push_checkpoint_to_git(path, round_idx):
    # Never raises: a failed push costs a retry next round, not the run.
    try:
        if "traceability_log" in globals():   # only the training runs have an opening log
            with open(TRACE_LOG_PATH, "w") as f:
                json.dump(traceability_log, f, default=str)
        _git(["add", "-A"])
        _git(["commit", "-m", f"checkpoint: round {{round_idx}}"], check=False)
        p = _git(["push", "-u", "origin", CKPT_BRANCH], check=False)
        print(f"  [checkpoint] round {{round_idx}}:", "pushed" if p.returncode == 0 else f"push FAILED ({{p.stderr.strip()[:200]}}), retry next round")
    except Exception as e:
        print(f"  [checkpoint] round {{round_idx}}: {{e!r}} -- local copy is fine, retry next round")
'''

RUN_COMMON = '''
# 8. The run: 20 rounds, a checkpoint pushed after every round.
import time
import numpy as np
import torch
from fl.round_loop import run_training_loop, bootstrap_norms_from_server_root, release_gpu_memory, load_checkpoint
from fl.models import unflatten_to_state_dict

assert CFG["norm_rule"].get("rule") == "median_clip", CFG["norm_rule"]
ROUNDS = 20
CKPT_PATH = f"{{CKPT_DIR}}/{slug}_s{seed}.pt"
_eval_images, _eval_labels = EVAL_IMAGES, EVAL_LABELS

def _eval_fn(round_idx, w_t_now):
    dev = next(model.parameters()).device
    model.load_state_dict(unflatten_to_state_dict(w_t_now.to(dev), model_shapes))
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(_eval_images), 512):
            correct += (model(_eval_images[i:i + 512].to(dev)).argmax(1) == _eval_labels[i:i + 512].to(dev)).sum().item()
    return {{"acc": correct / len(_eval_images)}}

ROOT_NORMS = bootstrap_norms_from_server_root(model, DATA['server_root'], CFG, n_samples=10,
                                              subset_size=950, seed=CFG['seed'])
resume_from = load_checkpoint(CKPT_PATH) if os.path.exists(CKPT_PATH) else None
# A resumed run continues the same weights, B_t and history, but starts a fresh
# evidence epoch and fresh RNG state, so rounds after the resume point are not
# bit-reproducible from the seed. The result file records where that happened.
RESUMED_AFTER = []
if os.path.exists(f"{{CKPT_DIR}}/resumed_after.json"):
    RESUMED_AFTER = json.load(open(f"{{CKPT_DIR}}/resumed_after.json"))
if resume_from is not None:
    print("resuming after round", resume_from["round"])
    RESUMED_AFTER.append(int(resume_from["round"]))
    json.dump(RESUMED_AFTER, open(f"{{CKPT_DIR}}/resumed_after.json", "w"))
    if os.path.exists(TRACE_LOG_PATH):
        traceability_log[:] = json.load(open(TRACE_LOG_PATH))
'''

RUN_CLEAN = '''
CHEATER_CLIENT_IDX = []
_t0 = time.perf_counter()
_, history = run_training_loop(
    model=model, model_dim=dim, client_datasets=DATA['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=ROOT_NORMS, CFG=CFG, rounds=ROUNDS,
    checkpoint_path=CKPT_PATH, resume_from=resume_from, on_checkpoint_saved=push_checkpoint_to_git,
    eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged, evidence_board=EVIDENCE_BOARD)
seconds = time.perf_counter() - _t0
release_gpu_memory()
print(f"{{seconds/3600:.2f}} h this session")
'''

RUN_ATTACK = '''
from attacks.a1_scaling import craft_scaled_update
from fl.attacks.mvp_matrix import CHEATER_INDICES
CHEATER_CLIENT_IDX = list(CHEATER_INDICES)
# Same construction as the headline runs and Part A: one crafted delta
# gamma*(w_target - w_0), from this model's initial weights, sent by all 7
# attackers in every round.
w_target = np.random.default_rng(CFG['seed'] + 99).normal(0, 1.0, size=dim)
malicious_delta = craft_scaled_update(flat_w.cpu().numpy().astype(np.float64), w_target)
print("attackers:", CHEATER_CLIENT_IDX, "| crafted delta norm:", float(np.linalg.norm(malicious_delta)))
_t0 = time.perf_counter()
_, history = run_training_loop(
    model=model, model_dim=dim, client_datasets=DATA['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=ROOT_NORMS, CFG=CFG, rounds=ROUNDS,
    cheater_client_idx=CHEATER_CLIENT_IDX, cheater_force_delta=malicious_delta,
    checkpoint_path=CKPT_PATH, resume_from=resume_from, on_checkpoint_saved=push_checkpoint_to_git,
    eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged, evidence_board=EVIDENCE_BOARD)
seconds = time.perf_counter() - _t0
release_gpu_memory()
print(f"{{seconds/3600:.2f}} h this session")
'''

VERDICT = '''
# Verdict and per-round record, computed only from the run's own history.
rows, accepted_attackers, unexplained = [], [], []
for h in history:
    if h.get("aborted"):
        rows.append({{"round": h.get("round"), "aborted": True, "reason": h.get("reason")}})
        continue
    rej = {{int(i): v for i, v in (h.get("rejected_reasons") or {{}}).items()}}
    acc_idx = set(h.get("accepted_client_indices", []))
    for i in CHEATER_CLIENT_IDX:
        if i in acc_idx:
            accepted_attackers.append((h["round"], i))
        elif i in rej and not any(str(r).startswith(("V3", "V6")) for r in rej[i]):
            unexplained.append((h["round"], i, rej[i]))
    honest_rej = {{i: v for i, v in rej.items() if i not in CHEATER_CLIENT_IDX}}
    clips = h.get("clip_factors") or {{}}
    rows.append({{"round": h["round"], "aborted": False, "acc": (h.get("eval") or {{}}).get("acc"),
                 "accepted": h.get("accepted"), "B_t_used": h.get("B_t_used"), "B_t_next": h.get("B_t"),
                 "honest_rejected": honest_rej, "n_clipped": sum(1 for f in clips.values() if f < 1.0),
                 "newly_flagged": h.get("evidence_newly_flagged"), "theta": h.get("evidence_theta")}})
    print(f"round {{h['round']}}: acc={{rows[-1]['acc']}} accepted {{rows[-1]['accepted']}}/50 | honest rejected {{len(honest_rej)}}")
opened = [e for e in traceability_log if e.get("opened")]
checks = {{
    "all_rounds_completed": len([r for r in rows if not r["aborted"]]) == ROUNDS,
    "no_honest_submission_rejected": not any(r.get("honest_rejected") for r in rows if not r["aborted"]),
    "no_attacker_update_accepted": not accepted_attackers,
    "every_attacker_rejection_is_V3_or_V6": not unexplained,
    "every_opened_identity_is_an_attacker": all(e.get("opened_is_attacker") for e in opened),
}}
if CHEATER_CLIENT_IDX:
    checks["every_attacker_opened"] = len({{e.get("opened_client_index") for e in opened}}) == len(CHEATER_CLIENT_IDX)
else:
    checks["no_opening"] = not opened
for k, v in checks.items():
    print(f"  {{'PASS' if v else 'FAIL'}}  {{k}}")
PASS = all(checks.values())
print("VERDICT:", "PASS" if PASS else "FAIL -- report as found; do not re-run to get a different answer")
RESULT = {{"config": "{label}", "kind": "{kind}", "seed": SEED, "commit": HEAD_COMMIT, "rounds": ROUNDS,
          "bound_rule": CFG["norm_rule"], "root_norms_quantized": [float(x) for x in ROOT_NORMS],
          "hardware": HARDWARE, "seconds_last_session": seconds, "attackers": CHEATER_CLIENT_IDX,
          "per_round": rows, "openings": traceability_log, "checks": checks, "pass": PASS,
          "resumed_after_rounds": RESUMED_AFTER,
          "final_acc": next((r["acc"] for r in reversed(rows) if not r["aborted"]), None)}}
_path = f"{{CKPT_REPO_DIR}}/_results/{fname}"
os.makedirs(os.path.dirname(_path), exist_ok=True)
with open(_path, "w") as f:
    json.dump(RESULT, f, indent=1, default=str)
print("wrote", _path, "| final accuracy", RESULT["final_acc"])
push_checkpoint_to_git(_path, "{fname}")
'''


def build(commit, key, kind, seed):
    label = CONFIGS[key]
    slug = f"{kind.lower()}_{key.lower()}"
    branch = f"results-seeded-{kind.lower()}-{key.lower().replace('_', '-')}-s{seed}"
    fname = f"seeded_{slug}_s{seed}.json"
    base = json.load(open(os.path.join(HERE, f"RUN_FINAL_CHECK_RECHECK_{key}.ipynb")))
    c = base["cells"]
    heads = ["".join(x["source"]).split("\n")[0] for x in c]
    assert heads[7].startswith("# 4. Load config") and heads[8].startswith("# 5. Load") and heads[9].startswith("# 5b.")
    assert heads[10].startswith("# 6. Build the ring") and heads[11].startswith("# 6.5.") and heads[12].startswith("# 7. Build the model")
    who = "no attackers" if kind == "CLEAN" else "7 of 50 clients send model-replacement updates (gamma = 100) in every round"
    cells = [md(f"""
# Seeded final-code run: {label}, {kind.lower()}, seed {seed} (commit {commit})

Table 4 on the final code, seeded exactly like the headline runs (seeds 1-3 seed the
data split and PyTorch). 50 clients, 20 rounds, {who}; mix cascade off, as in the
headline runs. Every opening goes through the key holders' check.

**Before you start:** Add-ons -> Secrets -> `GITHUB_TOKEN` switched on for this notebook.
A checkpoint is pushed to branch `{branch}` every round; if the session stops, run
all cells again and it resumes. Time on a Kaggle T4: about 4 h.
Result: `_results/{fname}` on that branch.
"""),
             code(f"""
# 1. Clone the repo and pin the code to commit {commit} (main).
import os, subprocess
PINNED_COMMIT = "{commit}"
if not os.path.exists('/content/FL-ZKP'):
    !git clone https://github.com/YashasweeNarayan/FL-ZKP.git /content/FL-ZKP
!cd /content/FL-ZKP && git fetch -q origin main && git checkout -q --detach {commit}
%cd /content/FL-ZKP
HEAD_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd="/content/FL-ZKP").stdout.strip()
print("running code at", HEAD_COMMIT)
assert HEAD_COMMIT.startswith(PINNED_COMMIT), f"expected {{PINNED_COMMIT}}, got {{HEAD_COMMIT}}"
""")]
    cells += [c[2], c[3], c[4], c[5], c[6], c[7]]
    cells.append(code(SEED_CELL.format(seed=seed)))
    cells += [c[8], c[9], c[10], c[11]]
    cells.append(code(RESEED_CELL))
    cells.append(c[12])
    cells.append(code(CKPT_CELL.format(branch=branch)))
    run = RUN_COMMON.format(slug=slug, seed=seed) + (RUN_CLEAN if kind == "CLEAN" else RUN_ATTACK).format()
    cells.append(code(run))
    cells.append(code(VERDICT.format(label=label, kind=kind.lower(), fname=fname)))
    base["cells"] = cells
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"RUN_SEEDED_{kind}_{key}_S{seed}.ipynb")
    json.dump(base, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    n = 0
    for key in CONFIGS:
        for kind in KINDS:
            for seed in SEEDS:
                build(sys.argv[1], key, kind, seed); n += 1
    print("wrote", n, "notebooks to", OUTDIR)
