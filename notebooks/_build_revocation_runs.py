"""Builds notebooks/revocation/RUN_REVOCATION_<CONFIG>.ipynb: end-to-end training
in which attackers are caught, opened, lose their keys and keep trying.

4 notebooks (one per configuration), each seeds 1-3, 20 rounds, 50 clients, seven
attackers, the full protocol on the pinned commit, seeded like the headline runs:

  rounds 0-4   the seven behave honestly
  round 5      they send the headline model-replacement update; V3/V6 reject it,
               the evidence crosses theta, the committee opens them, and the keys
               are posted to the revocation register (fl/revocation.py)
  rounds 6-19  they keep submitting, now a sign flip clipped to an honest size,
               which the norm bound accepts: only the revoked key stops them

A run is never resumed half-way: a new session would generate new keys, i.e. new
identities. So a session starts a run only if it can finish it, and only results
are kept. Everything else (config, data, ring + committee, key-holder-checked
opening, model) is the cells of RUN_FINAL_CHECK_RECHECK_<CONFIG>.ipynb.

Usage: python notebooks/_build_revocation_runs.py <commit>
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _build_seeded_final_queue import CONFIGS, ENGINE_CELL, GIT_CELL, config_cells  # noqa: E402
from _build_seeded_final_runs import code, md  # noqa: E402

BRANCH = "results-revocation"


def swap(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


def cut(s, start, end, new):
    i = s.index(start)
    j = s.index(end, i)
    return s[:i] + new + s[j:]


def cells_for(key):
    c = dict(config_cells()[key])
    c["opening"] = swap(c["opening"], "traceability_log = []\n",
                        "traceability_log = []\n"
                        "# Keys opened by the committee leave the ring from the next round on.\n"
                        "from fl.revocation import RevocationRegister\n"
                        "REVOCATIONS = RevocationRegister(ring, pk_shares, t)\n")
    c["opening"] = swap(c["opening"], "        _n_opened_so_far += 1\n",
                        "        _n_opened_so_far += 1\n        REVOCATIONS.post(request, verdict, t_round)\n")
    return c


SETTINGS_CELL = r'''
# 4. Which runs. Normally change nothing.
SEEDS = [1, 2, 3]
CONFIGS = __CONFIGS__     # this notebook's share; the other three notebooks run the other configurations
ROUNDS = 20
ATTACK_START = 5          # the attackers behave honestly before this round
SESSION_BUDGET_H = 11.5   # Kaggle stops a session at 12 h
RUN_NEEDS_H = 5.0         # a run (~4-4.6 h) starts only if at least this much is left; it is never resumed half-way

QUEUE = [("revoke7", key, seed) for seed in SEEDS for key in CONFIGS]
SESSION_END = SESSION_START + SESSION_BUDGET_H * 3600
print(f"{len(QUEUE)} runs in the queue")
'''

ATTACK_CODE = r'''from attacks.a1_scaling import craft_scaled_update
from attacks.baseline_norm_attacks import craft_sign_flip
from fl.attacks.mvp_matrix import CHEATER_INDICES
CHEATER_CLIENT_IDX = list(CHEATER_INDICES)
# The headline attack: gamma*(w_target - w_0), from this model's initial weights.
w_target = np.random.default_rng(CFG['seed'] + 99).normal(0, 1.0, size=dim)
malicious_delta = craft_scaled_update(flat_w.cpu().numpy().astype(np.float64), w_target)

def _flip_within_bound(delta, B_t_update_units):
    f = craft_sign_flip(delta)
    return f * min(1.0, 0.9 * B_t_update_units / max(float(np.linalg.norm(f)), 1e-12))

def _schedule(t_round, client_idx, revoked):
    if t_round < ATTACK_START:
        return None                          # honest
    return _flip_within_bound if revoked else malicious_delta

attack_kwargs = dict(cheater_client_idx=CHEATER_CLIENT_IDX, attack_schedule=_schedule, revocations=REVOCATIONS)
print("  attackers:", CHEATER_CLIENT_IDX, "from round", ATTACK_START, "| crafted delta norm:",
      float(np.linalg.norm(malicious_delta)))

'''

VERDICT_CODE = r'''# Verdict and per-round record, computed only from the run's own history.
rows = []
for h in history:
    if h.get("aborted"):
        rows.append({"round": h.get("round"), "aborted": True, "reason": h.get("reason")})
        continue
    rej = {int(i): v for i, v in (h.get("rejected_reasons") or {}).items()}
    acc_idx = set(h["accepted_client_indices"])
    clips = h.get("clip_factors") or {}
    rows.append({"round": h["round"], "aborted": False, "acc": (h.get("eval") or {}).get("acc"),
                 "accepted": h["accepted"], "ring_size": h["ring_size"],
                 "revoked_client_indices": h["revoked_client_indices"],
                 "attackers_accepted": sorted(acc_idx & set(CHEATER_CLIENT_IDX)),
                 "attacker_rejections": {i: rej[i] for i in CHEATER_CLIENT_IDX if i in rej},
                 "attacker_norms": {i: h["sampled_norms"].get(i) for i in CHEATER_CLIENT_IDX},
                 "honest_rejected": {i: v for i, v in rej.items() if i not in CHEATER_CLIENT_IDX},
                 "v5_passed": h["v5_passed"], "f7e_passed": h["f7e_passed"], "aggregate_exact": h["aggregate_exact"],
                 "B_t_used": h["B_t_used"], "B_t_next": h["B_t"], "n_clipped": sum(1 for f in clips.values() if f < 1.0),
                 "newly_flagged": h["evidence_newly_flagged"], "theta": h["evidence_theta"]})
ok_rows = [r for r in rows if not r["aborted"]]
before = [r for r in ok_rows if r["round"] < ATTACK_START]
during = [r for r in ok_rows if r["round"] == ATTACK_START]
after = [r for r in ok_rows if r["round"] > ATTACK_START]
opened = [e for e in traceability_log if e.get("opened")]
A = sorted(CHEATER_CLIENT_IDX)
N_ALL = len(ring)
checks = {
    "all_rounds_completed": len(ok_rows) == ROUNDS,
    "no_honest_submission_rejected": not any(r["honest_rejected"] for r in ok_rows),
    "aggregate_and_proof_checks_pass": all(r["v5_passed"] and r["f7e_passed"] is True and r["aggregate_exact"] for r in ok_rows),
    "before_attack_all_accepted_on_full_ring": all(r["attackers_accepted"] == A and r["ring_size"] == N_ALL for r in before),
    "attack_round_no_attacker_accepted": all(r["attackers_accepted"] == [] for r in during),
    "every_attacker_opened_once_in_attack_round": sorted((e["round"], e["opened_client_index"]) for e in opened) == [(ATTACK_START, a) for a in A],
    "opened_keys_leave_the_ring_next_round": all(r["ring_size"] == N_ALL - len(A) and r["revoked_client_indices"] == A for r in after),
    "after_revocation_no_attacker_accepted": all(r["attackers_accepted"] == [] for r in after),
    "after_revocation_only_the_signature_fails": all(r["attacker_rejections"] == {a: ["V1_ring_signature_failed"] for a in A} for r in after),
    "posted_openings_reverify": REVOCATIONS.verify_all(),
}
PASS = all(checks.values())
RESULT = {"config": LABELS[RUN["key"]], "kind": RUN["kind"], "seed": SEED, "commit": HEAD_COMMIT, "rounds": ROUNDS,
          "attack_start": ATTACK_START, "bound_rule": CFG["norm_rule"],
          "root_norms_quantized": [float(x) for x in ROOT_NORMS],
          "hardware": HARDWARE, "seconds": seconds, "attackers": A,
          "per_round": rows, "openings": traceability_log, "checks": checks, "pass": PASS,
          "final_acc": ok_rows[-1]["acc"] if ok_rows else None}
with open(RUN["result"], "w") as f:
    json.dump(RESULT, f, indent=1, default=str)
'''


def engine_cell():
    s = ENGINE_CELL
    s = swap(s, "class SessionTimeUp(Exception):\n    pass\n\n", "")
    s = cut(s, "def run_paths(", "RUN_CODE = ", r'''def run_paths(kind, key, seed):
    tag = f"{kind}_{key.lower()}_s{seed}"
    return {"tag": tag, "ckpt": f"/tmp/{tag}.pt", "progress": f"{CKPT_REPO_DIR}/_progress/{tag}.json",
            "result": f"{CKPT_REPO_DIR}/_results/{tag}.json"}

def run_status(kind, key, seed):
    return "done" if os.path.exists(run_paths(kind, key, seed)["result"]) else "not done"

def on_round_saved(path, round_idx):
    """Push a small progress note every few rounds, so the run can be followed on GitHub."""
    if round_idx % 5 == 0 or round_idx == ATTACK_START + 1:
        os.makedirs(os.path.dirname(RUN["progress"]), exist_ok=True)
        with open(RUN["progress"], "w") as f:
            json.dump({"round": round_idx, "openings": traceability_log}, f, default=str)
        push_to_git(f"{RUN['tag']}: round {round_idx} done")

''')
    s = cut(s, 'resume_from = load_checkpoint(', "attack_kwargs = {}\n", "")
    s = cut(s, "attack_kwargs = {}\n", "_t0 = time.perf_counter()", ATTACK_CODE)
    s = swap(s, "resume_from=resume_from, ", "")
    s = cut(s, "# Verdict and per-round record", '"""\n\ndef run_one', VERDICT_CODE)
    s = swap(s, "    _last_round_end[0] = time.time()\n", "")
    s = swap(s, '"malicious_delta", ', '"malicious_delta", "REVOCATIONS", "EVIDENCE_BOARD", ')
    assert '"""' not in ATTACK_CODE + VERDICT_CODE and "resume" not in s.split("def free_run_state")[0].lower().replace("resume_from", "")
    return s


QUEUE_CELL = r'''
# 6b. Work through the queue; start a run only if this session can finish it.
for kind, key, seed in QUEUE:
    if run_status(kind, key, seed) == "done":
        continue
    left_h = (SESSION_END - time.time()) / 3600
    if left_h < RUN_NEEDS_H:
        print(f"\n{left_h:.1f} h left in this session, a run needs up to {RUN_NEEDS_H} h -- stopping before {kind}_{key.lower()}_s{seed}")
        break
    try:
        run_one(kind, key, seed)
    finally:
        free_run_state()
'''

STATUS_CELL = r'''
# 7. Where the queue stands. Run this notebook again until every line says done.
rows = [(kind, key, seed, run_status(kind, key, seed)) for kind, key, seed in QUEUE]
for kind, key, seed, st in rows:
    extra = ""
    if st == "done":
        r = json.load(open(run_paths(kind, key, seed)["result"]))
        extra = f"  final acc {r['final_acc']:.4f}  {'PASS' if r['pass'] else 'FAIL: ' + ', '.join(k for k, v in r['checks'].items() if not v)}"
    print(f"{LABELS[key]:22s} seed {seed}: {st}{extra}")
n_done = sum(st == "done" for *_, st in rows)
print(f"\n{n_done}/{len(rows)} runs done.", "All done." if n_done == len(rows) else "Run this notebook again to continue.")
push_to_git(f"session end ({CONFIGS[0]}): {n_done}/{len(rows)} done", attempts=30)
'''


def build(commit, key):
    base = json.load(open(os.path.join(HERE, "RUN_FINAL_CHECK_RECHECK_TINY_CNN_MNIST.ipynb")))
    c = base["cells"]
    test_cell = next(x for x in c[3:6] if "Tests for this run" in "".join(x["source"]))
    src = "".join(test_cell["source"])
    src2 = re.sub(r"\*\[(.*?)\]", lambda m: "*[" + m.group(1) + ", 'tests/test_revocation.py', 'tests/test_round_end_to_end.py']", src, count=1)
    assert src2 != src
    test_cell["source"] = src2.splitlines(keepends=True)
    label = CONFIGS[key]
    others = ", ".join(f"`RUN_REVOCATION_{k}`" for k in CONFIGS if k != key)
    engine = (engine_cell().replace("__LABELS__", repr(CONFIGS))
              .replace("__CONFIG_CELLS__", repr(json.dumps({key: cells_for(key)}))))
    base["cells"] = [md(f"""
# Revocation, end to end: {label} (commit {commit})

One of four notebooks that run in parallel; the others are {others}.
This one: {label}, seeds 1-3 = 3 runs of 20 rounds, 50 clients, 7 attackers.

- Rounds 0-4: the attackers behave honestly.
- Round 5: they send model-replacement updates. These are rejected, and the committee opens the attackers.
- Rounds 6-19: their keys are out of the ring. They keep trying with sign-flipped updates of an
  honest size, which the norm check accepts, so only the revoked key stops them.

**How to run:** Add-ons -> Secrets -> `GITHUB_TOKEN` on; GPU on; Internet on; **Save Version ->
Save & Run All**. Then run it once more, with nothing changed, until the last cell says `3/3 runs done`.

- One run takes about 4-4.6 h, so the first session does two runs and the second does the third.
- Results are pushed to branch `{BRANCH}`. Finished runs are skipped. An unfinished run starts
  over, because a new session would give every client a new key.
"""),
                     code(f"""
# 1. Clone the repo and pin the code to commit {commit} (branch revocation).
import os, subprocess, time
SESSION_START = time.time()
PINNED_COMMIT = "{commit}"
if not os.path.exists('/content/FL-ZKP'):
    !git clone https://github.com/YashasweeNarayan/FL-ZKP.git /content/FL-ZKP
!cd /content/FL-ZKP && git fetch -q origin revocation && git checkout -q --detach {commit}
%cd /content/FL-ZKP
HEAD_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd="/content/FL-ZKP").stdout.strip()
print("running code at", HEAD_COMMIT)
assert HEAD_COMMIT.startswith(PINNED_COMMIT), f"expected {{PINNED_COMMIT}}, got {{HEAD_COMMIT}}"
"""),
                     c[2], c[3], c[4], c[5], c[6],
                     code(SETTINGS_CELL.replace("__CONFIGS__", repr([key]))),
                     code(GIT_CELL.replace("__BRANCH__", BRANCH)),
                     code(engine), code(QUEUE_CELL), code(STATUS_CELL)]
    os.makedirs(os.path.join(HERE, "revocation"), exist_ok=True)
    out = os.path.join(HERE, "revocation", f"RUN_REVOCATION_{key}.ipynb")
    json.dump(base, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    for key in CONFIGS:
        print(build(sys.argv[1], key))
