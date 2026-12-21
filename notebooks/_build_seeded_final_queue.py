"""Builds notebooks/seeded_final_parallel/RUN_SEEDED_FINAL_<CONFIG>.ipynb: the 24 seeded
final-code runs as FOUR notebooks (one per configuration, 6 runs each) that run in parallel.

Same experiment as notebooks/seeded_final/ (one notebook per run): 4
configurations x seeds 1-3 x {clean, 7 attackers}, 20 rounds, mix cascade
off, headline seeding (data split + PyTorch, re-seeded before the model),
pinned to main b0c7b51. Here one notebook works through all of them as a
queue, because 24 runs x ~4 h = ~96 GPU-h will not fit one Kaggle session
(12 h limit):

  - every run checkpoints after every round and pushes to ONE branch,
    results-seeded-final (_checkpoints/<run>.pt, _results/seeded_<run>.json);
  - a session skips finished runs, resumes a half-finished one from its last
    round, and stops by itself at a round boundary before the 12-h limit,
    after pushing that round;
  - so the user re-runs the same notebook until the status table says 24/24.

Each run executes the SAME configuration cells as its one-run notebook
(config, data, ring + committee, key-holder-checked opening handler, model,
copied from RUN_FINAL_CHECK_RECHECK_<CONFIG>.ipynb), in the same order with
the same seeding, in a fresh namespace state (the opening handler, evidence
board and model are rebuilt per run).

Usage: python notebooks/_build_seeded_final_queue.py <commit>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _build_seeded_final_runs import code, md  # noqa: E402

CONFIGS = {
    "TINY_CNN_MNIST": "tiny_cnn + MNIST", "TINY_CNN_FEMNIST": "tiny_cnn + FEMNIST",
    "SMALL_RESNET_MNIST": "small_resnet + MNIST", "SMALL_RESNET_FEMNIST": "small_resnet + FEMNIST",
}
BRANCH = "results-seeded-final"
CELL_NAMES = {7: "config", 8: "data", 9: "data5b", 10: "ring", 11: "opening", 12: "model"}


def config_cells():
    out = {}
    for key in CONFIGS:
        nb = json.load(open(os.path.join(HERE, f"RUN_FINAL_CHECK_RECHECK_{key}.ipynb")))
        heads = ["".join(x["source"]).split("\n")[0] for x in nb["cells"]]
        assert heads[7].startswith("# 4. Load config") and heads[8].startswith("# 5. Load") and heads[9].startswith("# 5b.")
        assert heads[10].startswith("# 6. Build the ring") and heads[11].startswith("# 6.5.") and heads[12].startswith("# 7. Build the model")
        out[key] = {name: "".join(nb["cells"][i]["source"]) for i, name in CELL_NAMES.items()}
        for name, s in out[key].items():
            assert not any(l.lstrip().startswith(("!", "%")) for l in s.split("\n")), (key, name)
    return out


SETTINGS_CELL = r'''
# 4. Which runs, and how long this session may take. Normally change nothing.
PART = "all"            # "all", "clean" or "attack7"
SEEDS = [1, 2, 3]
CONFIGS = __CONFIGS__   # this notebook's share; the other three notebooks run the other configurations
SESSION_BUDGET_H = 11.25  # Kaggle stops a session at 12 h; the queue stops itself before that, after pushing a round
ROUNDS = 20

KINDS = {"all": ["clean", "attack7"], "clean": ["clean"], "attack7": ["attack7"]}[PART]
# Order: clean runs first (seeds 1, 2, 3), then the attack runs.
QUEUE = [(kind, key, seed) for kind in KINDS for seed in SEEDS for key in CONFIGS]
SESSION_END = SESSION_START + SESSION_BUDGET_H * 3600
print(f"{len(QUEUE)} runs in the queue; this session stops by {SESSION_BUDGET_H} h")
'''

GIT_CELL = r'''
# 5. One results branch for every run: checkpoints after every round, results at the end.
import os, subprocess, json, time, random
from getpass import getpass

CKPT_REPO_DIR = "/kaggle/working/FL-ZKP-checkpoints"
CKPT_BRANCH = "__BRANCH__"

def _git(args, cwd=CKPT_REPO_DIR, check=True):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", "-c", "credential.helper="] + args, cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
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
        why = f"{type(e).__name__}: {str(e)[:300]}"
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
    _git(["clone", "--depth", "1", f"https://{_token}@github.com/YashasweeNarayan/FL-ZKP.git", CKPT_REPO_DIR], cwd=None)
    del _token
    _git(["config", "user.email", "yashasweenarayan.yn@gmail.com"])
    _git(["config", "user.name", "Yashaswee Narayan"])
    if _git(["fetch", "origin", f"{CKPT_BRANCH}:refs/remotes/origin/{CKPT_BRANCH}"], check=False).returncode == 0:
        _git(["checkout", "-B", CKPT_BRANCH, f"origin/{CKPT_BRANCH}"])
        print(f"found '{CKPT_BRANCH}' on GitHub -- continuing the queue from it")
    else:
        _git(["checkout", "-b", CKPT_BRANCH])
        print(f"new branch '{CKPT_BRANCH}' -- starting the queue")
CKPT_DIR = f"{CKPT_REPO_DIR}/_checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(f"{CKPT_REPO_DIR}/_results", exist_ok=True)

def push_to_git(message, attempts=8):
    """Commit everything and push; if another session pushed meanwhile, rebase
    (each run writes only its own files) and try again. Never raises."""
    try:
        _git(["add", "-A"])
        _git(["commit", "-q", "-m", message], check=False)
        for attempt in range(attempts):
            p = _git(["push", "-q", "-u", "origin", CKPT_BRANCH], check=False)
            if p.returncode == 0:
                print(f"  [git] {message}: pushed")
                return True
            # Another notebook pushed first. Fetch the branch INTO origin/<branch> (this clone
            # only tracks main, so a bare `fetch origin <branch>` would not update it) and
            # replay our commits on top; each notebook writes only its own files.
            _git(["fetch", "-q", "origin", f"+{CKPT_BRANCH}:refs/remotes/origin/{CKPT_BRANCH}"], check=False)
            if _git(["rebase", "-q", f"origin/{CKPT_BRANCH}"], check=False).returncode != 0:
                _git(["rebase", "--abort"], check=False)
            time.sleep(random.uniform(2, 8) * (attempt + 1))
        print(f"  [git] {message}: push FAILED ({p.stderr.strip()[:200]}) -- local copy is fine, retried at the next round")
    except Exception as e:
        print(f"  [git] {message}: {e!r} -- local copy is fine, retried at the next round")
    return False
'''

ENGINE_CELL = r'''
# 6. The queue. Each run executes its configuration's own cells (identical to its
# one-run notebook) in this order: config -> seed -> data -> ring + committee ->
# opening handler -> re-seed -> model -> 20 rounds -> verdict.
import gc, random
import numpy as np
import torch
from fl.round_loop import run_training_loop, bootstrap_norms_from_server_root, release_gpu_memory, load_checkpoint
from fl.models import unflatten_to_state_dict

LABELS = __LABELS__
CONFIG_CELLS = json.loads(__CONFIG_CELLS__)

class SessionTimeUp(Exception):
    pass

def run_paths(kind, key, seed):
    tag = f"{kind}_{key.lower()}_s{seed}"
    return {"tag": tag, "ckpt": f"{CKPT_DIR}/{tag}.pt", "trace": f"{CKPT_DIR}/{tag}_opening_log.json",
            "resumed": f"{CKPT_DIR}/{tag}_resumed_after.json", "result": f"{CKPT_REPO_DIR}/_results/seeded_{tag}.json"}

def run_status(kind, key, seed):
    p = run_paths(kind, key, seed)
    if os.path.exists(p["result"]):
        return "done"
    if os.path.exists(p["ckpt"]):
        return f"partial: {load_checkpoint(p['ckpt'])['round'] + 1}/{ROUNDS} rounds"
    return "not started"

_round_times, _last_round_end = [], [None]

def on_round_saved(path, round_idx):
    """After every round: save this run's opening log, push, and stop the
    session cleanly if the next round might not finish before the limit."""
    now = time.time()
    if _last_round_end[0] is not None:
        _round_times.append(now - _last_round_end[0])
    _last_round_end[0] = now
    with open(RUN["trace"], "w") as f:
        json.dump(traceability_log, f, default=str)
    pushed = push_to_git(f"{RUN['tag']}: round {round_idx} done")
    next_round = 1.5 * max(_round_times[-3:] or [15 * 60]) + 10 * 60
    if round_idx + 1 < ROUNDS and SESSION_END - time.time() < next_round:
        if not pushed:   # last chance this session: keep trying for longer
            pushed = push_to_git(f"{RUN['tag']}: round {round_idx} done", attempts=30)
        raise SessionTimeUp(f"{RUN['tag']}: stopped after round {round_idx} ("
                            + ("saved and pushed" if pushed else "saved here, push FAILED: the next session "
                               "repeats the rounds after the last pushed one")
                            + f"); {(SESSION_END - time.time()) / 60:.0f} min left in this session")

RUN_CODE = """
assert CFG["norm_rule"].get("rule") == "median_clip", CFG["norm_rule"]
_eval_images, _eval_labels = EVAL_IMAGES, EVAL_LABELS

def _eval_fn(round_idx, w_t_now):
    dev = next(model.parameters()).device
    model.load_state_dict(unflatten_to_state_dict(w_t_now.to(dev), model_shapes))
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(_eval_images), 512):
            correct += (model(_eval_images[i:i + 512].to(dev)).argmax(1) == _eval_labels[i:i + 512].to(dev)).sum().item()
    return {"acc": correct / len(_eval_images)}

ROOT_NORMS = bootstrap_norms_from_server_root(model, DATA['server_root'], CFG, n_samples=10,
                                              subset_size=950, seed=CFG['seed'])
resume_from = load_checkpoint(RUN["ckpt"]) if os.path.exists(RUN["ckpt"]) else None
# A resumed run continues the same weights, B_t and history, but starts a fresh
# evidence epoch and fresh RNG state, so rounds after the resume point are not
# bit-reproducible from the seed. The result file records where that happened.
RESUMED_AFTER = json.load(open(RUN["resumed"])) if os.path.exists(RUN["resumed"]) else []
if resume_from is not None:
    print("  resuming after round", resume_from["round"])
    RESUMED_AFTER.append(int(resume_from["round"]))
    json.dump(RESUMED_AFTER, open(RUN["resumed"], "w"))
    if os.path.exists(RUN["trace"]):
        traceability_log[:] = json.load(open(RUN["trace"]))

attack_kwargs = {}
CHEATER_CLIENT_IDX = []
if RUN["kind"] == "attack7":
    from attacks.a1_scaling import craft_scaled_update
    from fl.attacks.mvp_matrix import CHEATER_INDICES
    CHEATER_CLIENT_IDX = list(CHEATER_INDICES)
    # Same construction as the headline runs and Part A: one crafted delta
    # gamma*(w_target - w_0), from this model's initial weights, sent by all 7
    # attackers in every round.
    w_target = np.random.default_rng(CFG['seed'] + 99).normal(0, 1.0, size=dim)
    malicious_delta = craft_scaled_update(flat_w.cpu().numpy().astype(np.float64), w_target)
    attack_kwargs = dict(cheater_client_idx=CHEATER_CLIENT_IDX, cheater_force_delta=malicious_delta)
    print("  attackers:", CHEATER_CLIENT_IDX, "| crafted delta norm:", float(np.linalg.norm(malicious_delta)))

_t0 = time.perf_counter()
_, history = run_training_loop(
    model=model, model_dim=dim, client_datasets=DATA['client_train'],
    ring=ring, client_sks=client_sks, pairwise_secrets=pairwise_secrets,
    pk_trace=PK_trace, server_root_norms=ROOT_NORMS, CFG=CFG, rounds=ROUNDS,
    checkpoint_path=RUN["ckpt"], resume_from=resume_from, on_checkpoint_saved=on_round_saved,
    eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged, evidence_board=EVIDENCE_BOARD,
    **attack_kwargs)
seconds = time.perf_counter() - _t0

# Verdict and per-round record, computed only from the run's own history.
rows, accepted_attackers, unexplained = [], [], []
for h in history:
    if h.get("aborted"):
        rows.append({"round": h.get("round"), "aborted": True, "reason": h.get("reason")})
        continue
    rej = {int(i): v for i, v in (h.get("rejected_reasons") or {}).items()}
    acc_idx = set(h.get("accepted_client_indices", []))
    for i in CHEATER_CLIENT_IDX:
        if i in acc_idx:
            accepted_attackers.append((h["round"], i))
        elif i in rej and not any(str(r).startswith(("V3", "V6")) for r in rej[i]):
            unexplained.append((h["round"], i, rej[i]))
    honest_rej = {i: v for i, v in rej.items() if i not in CHEATER_CLIENT_IDX}
    clips = h.get("clip_factors") or {}
    rows.append({"round": h["round"], "aborted": False, "acc": (h.get("eval") or {}).get("acc"),
                 "accepted": h.get("accepted"), "B_t_used": h.get("B_t_used"), "B_t_next": h.get("B_t"),
                 "honest_rejected": honest_rej, "n_clipped": sum(1 for f in clips.values() if f < 1.0),
                 "newly_flagged": h.get("evidence_newly_flagged"), "theta": h.get("evidence_theta")})
opened = [e for e in traceability_log if e.get("opened")]
checks = {
    "all_rounds_completed": len([r for r in rows if not r["aborted"]]) == ROUNDS,
    "no_honest_submission_rejected": not any(r.get("honest_rejected") for r in rows if not r["aborted"]),
    "no_attacker_update_accepted": not accepted_attackers,
    "every_attacker_rejection_is_V3_or_V6": not unexplained,
    "every_opened_identity_is_an_attacker": all(e.get("opened_is_attacker") for e in opened),
}
if CHEATER_CLIENT_IDX:
    checks["every_attacker_opened"] = len({e.get("opened_client_index") for e in opened}) == len(CHEATER_CLIENT_IDX)
else:
    checks["no_opening"] = not opened
PASS = all(checks.values())
RESULT = {"config": LABELS[RUN["key"]], "kind": RUN["kind"], "seed": SEED, "commit": HEAD_COMMIT, "rounds": ROUNDS,
          "bound_rule": CFG["norm_rule"], "root_norms_quantized": [float(x) for x in ROOT_NORMS],
          "hardware": HARDWARE, "seconds_last_session": seconds, "attackers": CHEATER_CLIENT_IDX,
          "per_round": rows, "openings": traceability_log, "checks": checks, "pass": PASS,
          "resumed_after_rounds": RESUMED_AFTER,
          "final_acc": next((r["acc"] for r in reversed(rows) if not r["aborted"]), None)}
with open(RUN["result"], "w") as f:
    json.dump(RESULT, f, indent=1, default=str)
"""

def run_one(kind, key, seed):
    global RUN
    G = globals()
    RUN = dict(run_paths(kind, key, seed), kind=kind, key=key, seed=seed)
    _last_round_end[0] = time.time()
    print(f"\n=== {RUN['tag']} ({LABELS[key]}, {kind}, seed {seed}) -- {run_status(kind, key, seed)}")
    cells = CONFIG_CELLS[key]
    exec(cells["config"], G)
    # Seed cell, identical to the headline runs'.
    G["SEED"] = seed
    G["CFG"]["seed"] = seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for name in ("data", "data5b", "ring", "opening"):
        exec(cells[name], G)
    # Re-seed right before the model is built (as the headline runs).
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    exec(cells["model"], G)
    exec(RUN_CODE, G)
    r = G["RESULT"]
    print(f"  {RUN['tag']}: final accuracy {r['final_acc']} | {'PASS' if r['pass'] else 'FAIL'} "
          + ", ".join(k for k, v in r["checks"].items() if not v))
    push_to_git(f"{RUN['tag']}: result ({'PASS' if r['pass'] else 'FAIL'})")

def free_run_state():
    for name in ("model", "DATA", "history", "resume_from", "malicious_delta", "EVAL_IMAGES", "EVAL_LABELS",
                 "ring", "client_sks", "pairwise_secrets", "flat_w"):
        globals().pop(name, None)
    gc.collect()
    release_gpu_memory()
'''

QUEUE_CELL = r'''
# 6b. Work through the queue until it is done or this session's time is up.
for kind, key, seed in QUEUE:
    if run_status(kind, key, seed) == "done":
        continue
    if SESSION_END - time.time() < 40 * 60:
        print(f"\nless than 40 min left in this session -- stopping before {kind}_{key.lower()}_s{seed}")
        break
    try:
        run_one(kind, key, seed)
    except SessionTimeUp as e:
        print(f"\n{e}")
        break
    finally:
        free_run_state()
'''

STATUS_CELL = r'''
# 7. Where the queue stands. Re-run this notebook until every line says done.
rows = [(kind, key, seed, run_status(kind, key, seed)) for kind, key, seed in QUEUE]
for kind, key, seed, st in rows:
    extra = ""
    if st == "done":
        r = json.load(open(run_paths(kind, key, seed)["result"]))
        extra = f"  final acc {r['final_acc']:.4f}  {'PASS' if r['pass'] else 'FAIL'}" + \
                (f"  (resumed after rounds {r['resumed_after_rounds']})" if r["resumed_after_rounds"] else "")
    print(f"{kind:8s} {LABELS[key]:22s} seed {seed}: {st}{extra}")
n_done = sum(st == "done" for *_, st in rows)
print(f"\n{n_done}/{len(rows)} runs done.", "All done." if n_done == len(rows) else "Run this notebook again to continue.")
push_to_git(f"session end: {n_done}/{len(rows)} done", attempts=30)
'''


def build(commit, key):
    base = json.load(open(os.path.join(HERE, "RUN_FINAL_CHECK_RECHECK_TINY_CNN_MNIST.ipynb")))
    c = base["cells"]
    heads = ["".join(x["source"]).split("\n")[0] for x in c]
    assert heads[2].startswith("# 2. Install") and heads[4].startswith("# 3. Sanity") and heads[6].startswith("# Hardware")
    cells_json = json.dumps({key: config_cells()[key]})
    engine = (ENGINE_CELL.replace("__LABELS__", repr(CONFIGS))
              .replace("__CONFIG_CELLS__", repr(cells_json)))
    label = CONFIGS[key]
    others = ", ".join(f"`RUN_SEEDED_FINAL_{k}`" for k in CONFIGS if k != key)
    cells = [md(f"""
# Seeded final-code runs: {label} (commit {commit})

One of four notebooks that run in parallel; the others are {others}.
This one: {label}, seeds 1-3, clean and with 7 attackers = 6 runs of 20 rounds,
seeded like the headline runs (data split + PyTorch), mix cascade off. Every
opening goes through the key holders' check.

**How to run:** Add-ons -> Secrets -> `GITHUB_TOKEN` on; GPU on; **Save Version ->
Save & Run All**. When a session ends, run it again (nothing to change) until the
last cell says `6/6 runs done`.

- 6 runs x ~4 h = ~24 GPU-h, so about 3 sessions of ~11 h.
- Each round is checkpointed and pushed to branch `{BRANCH}` (shared with the
  other three notebooks; each writes only its own files). A session skips
  finished runs, resumes a half-finished one, and stops by itself before Kaggle's
  12-h limit, after pushing its last round.
- Clean runs come first, so Table 4's clean column fills in first.
"""),
             code(f"""
# 1. Clone the repo and pin the code to commit {commit} (main).
import os, subprocess, time
SESSION_START = time.time()
PINNED_COMMIT = "{commit}"
if not os.path.exists('/content/FL-ZKP'):
    !git clone https://github.com/YashasweeNarayan/FL-ZKP.git /content/FL-ZKP
!cd /content/FL-ZKP && git fetch -q origin main && git checkout -q --detach {commit}
%cd /content/FL-ZKP
HEAD_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd="/content/FL-ZKP").stdout.strip()
print("running code at", HEAD_COMMIT)
assert HEAD_COMMIT.startswith(PINNED_COMMIT), f"expected {{PINNED_COMMIT}}, got {{HEAD_COMMIT}}"
"""),
             c[2], c[3], c[4], c[5], c[6],
             code(SETTINGS_CELL.replace("__CONFIGS__", repr([key]))), code(GIT_CELL.replace("__BRANCH__", BRANCH)),
             code(engine), code(QUEUE_CELL), code(STATUS_CELL)]
    base["cells"] = cells
    os.makedirs(os.path.join(HERE, "seeded_final_parallel"), exist_ok=True)
    out = os.path.join(HERE, "seeded_final_parallel", f"RUN_SEEDED_FINAL_{key}.ipynb")
    json.dump(base, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    for key in CONFIGS:
        print(build(sys.argv[1], key))
