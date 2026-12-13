"""Builds notebooks/RUN_FINAL_CHECK_RECHECK_<CONFIG>.ipynb for the four configurations
(tiny_cnn / small_resnet x MNIST / FEMNIST) (FIX.md 2026-12-14c).

Starts from the exact T2a notebook (notebooks/bound_fix/RUN_T2_FINAL_CHECK__1d9f6ab.ipynb)
so setup, ring, committee and Part A are unchanged; the data and model cells are copied
unchanged from the T1 notebook of each configuration (notebooks/bound_fix/RUN_T1_CLEAN_*),
the notebooks that already ran each configuration on this pipeline. It changes only:
  - the pinned commit (final code: growth cap + key-holder check);
  - the tests run before the start;
  - the opening handler: every key holder checks the request against the public
    evidence board before it computes a partial (fl/trace.py::holder_check_request);
  - Part A passes the board to run_training_loop;
  - Part C (new): a framing server (attack A8) in the same session, against the
    board and committee of Part A;
  - results go to their own branch; no checkpoints, no clean or GI part.
No token in this file: the push cell asks for one with getpass.

Usage: python notebooks/_build_final_check_recheck.py <commit>   (writes all four)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "bound_fix", "RUN_T2_FINAL_CHECK__1d9f6ab.ipynb")
BRANCH_CODE = "bound-cap"
CONFIGS = {   # key: (label, dataset, T1 notebook whose data + model cells are reused)
    "TINY_CNN_MNIST": ("tiny_cnn + MNIST", "mnist", "RUN_T1_CLEAN_TINY_CNN_MNIST__222f034.ipynb"),
    "TINY_CNN_FEMNIST": ("tiny_cnn + FEMNIST", "femnist", "RUN_T1_CLEAN_TINY_CNN_FEMNIST__222f034.ipynb"),
    "SMALL_RESNET_MNIST": ("small_resnet + MNIST", "mnist", "RUN_T1_CLEAN_SMALL_RESNET_MNIST__222f034.ipynb"),
    "SMALL_RESNET_FEMNIST": ("small_resnet + FEMNIST", "femnist", "RUN_T1_CLEAN_SMALL_RESNET_FEMNIST__222f034.ipynb"),
}
DATA_ALIAS = {
    "mnist": "DATA = case1_data\nEVAL_IMAGES, EVAL_LABELS = case1_data['test']          # official 10,000-image test set",
    "femnist": "DATA = case2_data\n_ds = case2_data['unseen_test']                     # 300 writers no party sees in training\nEVAL_IMAGES, EVAL_LABELS = _ds.images, _ds.labels",
}


def src(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src(text)}


def build(commit, key):
    label, dataset, t1_name = CONFIGS[key]
    slug = key.lower()
    OUT = os.path.join(HERE, f"RUN_FINAL_CHECK_RECHECK_{key}.ipynb")
    RESULTS_BRANCH = "results-final-check-recheck-" + slug.replace("_", "-")
    RESULTS_FILE = f"final_check_recheck_{slug}.json"
    base = json.load(open(BASE))
    c = base["cells"]
    t1 = json.load(open(os.path.join(HERE, "bound_fix", t1_name)))["cells"]
    assert "".join(t1[8]["source"]).startswith("# 5. Load") and "".join(t1[11]["source"]).startswith("# 7. Build the model.")
    assert "".join(c[10]["source"]).startswith("# 6.5."), "base notebook layout changed"
    assert "".join(c[15]["source"]).startswith("# Part A:"), "base notebook layout changed"
    cells = []

    cells.append(md(f"""
# Final-protocol check with the key-holder check and a framing server: {label} (commit {commit})

One end-to-end run on the final code: the median_clip bound with its growth cap,
theta = 10 for the worst-case honest client, and key holders that check every opening
request against the public evidence board before they decrypt.

**Part A** (as T2a, here on {label}): 7 model-replacement attackers (gamma = 100) among
50 clients, 4 rounds, mixnet on, real training and cryptography. Every opening now goes through
the key holders' check.

**Part C** (new, attack A8): the server tries to have an honest client opened, against
the committee and the board of Part A: an inflated evidence total, a forged threshold
certificate, and a guilty pseudonym paired with the honest client's escrow. The same
requests are also sent to holders that do not check, to show each attack is real.

**PASS needs all of:** no attacker update accepted; every attacker rejection is V3 or V6;
at least one opening, every opened identity an attacker; every opening approved by all
10 key holders, with the recomputed total equal to the server's; no honest submission
rejected; accuracy every round; the legitimate Part C request opens the attacker; all
three framing requests refused by every holder (no partial, nothing opened); and the
unchecked counterfactual opens the honest client for the inflated total and the escrow swap.

Time on a Kaggle T4: about 50-60 min for tiny_cnn + MNIST, about 1-2 h for the others
(Part C takes seconds). The four configurations can run in parallel: each has its own
results branch. Results: branch
`{RESULTS_BRANCH}`, file `_results/{RESULTS_FILE}`. Before starting, add your GitHub token
as a Kaggle secret named `GITHUB_TOKEN` (Add-ons -> Secrets) and switch it on for this
notebook; the results-repo cell (7.5) reads it before the long run starts, so a missing
token fails in the first minutes, not after the run.
"""))

    cells.append(code(f"""
# 1. Clone the repo and pin the code to commit {commit} (branch {BRANCH_CODE}).
import os, subprocess
PINNED_COMMIT = "{commit}"
if not os.path.exists('/content/FL-ZKP'):
    !git clone https://github.com/YashasweeNarayan/FL-ZKP.git /content/FL-ZKP
!cd /content/FL-ZKP && git fetch -q origin {BRANCH_CODE} && git checkout -q --detach {commit}
%cd /content/FL-ZKP
HEAD_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd="/content/FL-ZKP").stdout.strip()
print("running code at", HEAD_COMMIT)
assert HEAD_COMMIT.startswith(PINNED_COMMIT), f"expected {{PINNED_COMMIT}}, got {{HEAD_COMMIT}}"
"""))
    cells += [c[2], c[3], c[4]]                       # install, restart note, sanity check

    tests = ["tests/test_bound_fix.py", "tests/test_norm_rule.py", "tests/test_norm_rule_sampled_only.py",
             "tests/test_evidence.py", "tests/test_trace_wiring.py", "tests/test_opening_recheck.py",
             "tests/test_trace_opening_protocol.py"]
    cells.append(code(f"""
# 2b. Tests for this run on this machine (with torch and rbcl). The run starts only if they pass.
import subprocess, sys
_r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *{tests!r}],
                    capture_output=True, text=True, cwd="/content/FL-ZKP")
print(_r.stdout[-1500:]); print(_r.stderr[-800:])
assert _r.returncode == 0, "tests failed -- do not run; send this output"
"""))
    cells += [c[6], c[7], t1[8]]                      # hardware, config, data (this configuration's T1 cell)
    cells.append(code("# 5b. One name for this configuration's data and test set, used by Part A.\n" + DATA_ALIAS[dataset]))
    cells.append(c[9])                                # ring + committee

    cells.append(code("""
# 6.5. Opening handler. Every key holder checks the request against the public
# evidence board before it computes a partial decryption (fl/trace.py::
# holder_check_request): theta from the public (R, p, alpha), the accused
# pseudonym's total recomputed from the board, and the escrow bound to that
# pseudonym by V1 and V4. A holder that refuses posts nothing.
from fl.bulletin import EvidenceBoard
from fl.evidence import calibrate_theta_worst_case
from fl.trace import (OpeningRequest, collect_partial_from_holder, holder_check_request,
                      run_opening_protocol, revoke, residual_anonymity_bits)

EVIDENCE_BOARD = EvidenceBoard(m=CFG['sketch']['m'], density=CFG['sketch']['density'])
R_EPOCH = CFG['protocol']['epoch_rounds']
P_SAMPLE = CFG['protocol']['sampling_rate']
ALPHA = 0.05                                   # run_training_loop's evidence_alpha (default)
THETA_PUBLIC = calibrate_theta_worst_case(1.0, R_EPOCH, P_SAMPLE, alpha=ALPHA).theta
print("theta from (R, p, alpha) =", (R_EPOCH, P_SAMPLE, ALPHA), "->", THETA_PUBLIC)

traceability_log = []
_opening_ring = list(ring)       # reporting-only shrinking ring, for H(T)
_n_opened_so_far = 0


def _expected_attackers():
    return set(globals().get("CHEATER_CLIENT_IDX") or [])


def committee_open(request, check=True):
    # Every holder decides for itself; returns (partials, verdict, the holders' check).
    kw = dict(board=EVIDENCE_BOARD, rounds_per_epoch=R_EPOCH, sampling_rate=P_SAMPLE, alpha=ALPHA) if check else {}
    partials = {}
    for i in key_holder_ids:
        pd = collect_partial_from_holder(i, key_holder_shares[i], pk_shares[i], request, False, **kw)
        if pd is not None:
            partials[i] = pd
    verdict = run_opening_protocol(request, partials, pk_shares, t, admin_authorized=True)
    chk = holder_check_request(request, EVIDENCE_BOARD, R_EPOCH, P_SAMPLE, ALPHA)
    return partials, verdict, chk


def on_pseudonym_flagged(pseudonym_bytes, t_round, evidence_total, escrow_ciphertext, epoch, certificate):
    global _opening_ring, _n_opened_so_far
    request = OpeningRequest(epoch=epoch, accused_pseudonym=pseudonym_bytes, evidence_total=evidence_total,
                             calibration_certificate=certificate, escrow_ciphertext=escrow_ciphertext)
    partials, verdict, chk = committee_open(request)
    entry = {"round": t_round, "epoch": epoch, "pseudonym": pseudonym_bytes.hex(),
             "evidence_total": evidence_total, "theta": certificate.theta, "opened": verdict.opened,
             "holder_check_ok": chk.ok, "recomputed_total": chk.recomputed_total,
             "theta_public": chk.theta, "holder_check_reasons": chk.reasons, "holders_signed": len(partials)}
    if verdict.opened:
        _opening_ring, record = revoke(verdict, _opening_ring, epoch)
        _n_opened_so_far += 1
        _opened_idx = next((i for i, pk in enumerate(ring) if pk == verdict.opened_pk), None)
        entry.update(new_ring_size=record.new_ring_size, opened_client_index=_opened_idx,
                     opened_is_attacker=_opened_idx is not None and _opened_idx in _expected_attackers(),
                     residual_anonymity_bits=residual_anonymity_bits(len(ring), _n_opened_so_far))
        print(f"  round {t_round}: OPENED pseudonym {pseudonym_bytes.hex()[:12]}... -> client {_opened_idx} "
              f"({'attacker' if entry['opened_is_attacker'] else 'NOT an attacker'}); server total {evidence_total:.3f}, "
              f"holders' recomputed total {chk.recomputed_total:.3f} > theta {chk.theta}; {len(partials)}/10 holders signed")
    else:
        entry["reason"] = verdict.reason
        print(f"  round {t_round}: pseudonym {pseudonym_bytes.hex()[:12]}... flagged, NOT opened: {verdict.reason}; "
              f"holder check: {chk.reasons}")
    traceability_log.append(entry)
"""))
    cells.append(t1[11])                              # model (this configuration's T1 cell)

    cells.append(md(f"""
## Results push

Results go to the branch `{RESULTS_BRANCH}` (new, never `main`). No checkpoints: the run is
one session. It needs a GitHub personal access token with push access to
`YashasweeNarayan/FL-ZKP`. **On Kaggle:** Add-ons -> Secrets -> add a secret named
`GITHUB_TOKEN`, and switch it on for this notebook; the cell reads it with no prompt, so
"Save Version" (background) runs work. Otherwise it uses a `GITHUB_TOKEN` environment
variable, or asks with a hidden prompt in an interactive session. The token is never
printed or written to any file, and is deleted after cloning.
"""))
    cells.append(code(f"""
# 7.5. Results repo (separate clone, own branch).
import os, subprocess
from getpass import getpass

RESULTS_REPO_DIR = "/kaggle/working/FL-ZKP-results"
RESULTS_BRANCH = "{RESULTS_BRANCH}"

def _git(args, cwd=RESULTS_REPO_DIR, check=True):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", "-c", "credential.helper="] + args, cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {{' '.join(args)}} failed:\\n{{r.stdout}}\\n{{r.stderr}}")
    return r

def _github_token():
    # 1) Kaggle Secrets (works in "Save Version" / background runs, which have no input box):
    #    Add-ons -> Secrets -> add GITHUB_TOKEN, and switch it on for this notebook.
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if tok:
            print("token: from Kaggle Secrets (GITHUB_TOKEN)")
            return tok.strip()
    except Exception as e:
        print("Kaggle Secrets not available:", type(e).__name__)
    # 2) an environment variable
    if os.environ.get("GITHUB_TOKEN"):
        print("token: from the GITHUB_TOKEN environment variable")
        return os.environ["GITHUB_TOKEN"].strip()
    # 3) interactive sessions only: hidden prompt
    return getpass("Paste a GitHub PAT with push access to YashasweeNarayan/FL-ZKP (hidden input, not stored): ").strip()

if not os.path.exists(RESULTS_REPO_DIR):
    _token = _github_token()
    _git(["clone", "--depth", "1", f"https://{{_token}}@github.com/YashasweeNarayan/FL-ZKP.git", RESULTS_REPO_DIR], cwd=None)
    del _token
    _git(["config", "user.email", "yashasweenarayan.yn@gmail.com"])
    _git(["config", "user.name", "Yashaswee Narayan"])
    _git(["checkout", "-b", RESULTS_BRANCH])
print("results clone ready on branch", RESULTS_BRANCH)

def push_results(path, label):
    _git(["add", "-A"])
    _git(["commit", "-m", f"results: {{label}}"], check=False)
    p = _git(["push", "-u", "origin", RESULTS_BRANCH], check=False)
    print("pushed" if p.returncode == 0 else f"PUSH FAILED: {{p.stderr.strip()}}")
"""))

    cells.append(c[14])                               # "## Part A" heading
    part_a = "".join(c[15]["source"])
    part_a = part_a.replace('RUN_CLEAN = False          # True -> also run 4 clean rounds (about +1 h)\n', '')
    part_a = part_a.replace("_eval_images, _eval_labels = case1_data['test']", "_eval_images, _eval_labels = EVAL_IMAGES, EVAL_LABELS")
    part_a = part_a.replace("case1_data['server_root']", "DATA['server_root']").replace("case1_data['client_train']", "DATA['client_train']")
    assert "case1_data" not in part_a
    part_a = part_a.replace("eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged)",
                            "eval_fn=_eval_fn, on_pseudonym_flagged=on_pseudonym_flagged,\n"
                            "    evidence_board=EVIDENCE_BOARD)")
    assert "evidence_board=EVIDENCE_BOARD" in part_a and "RUN_CLEAN" not in part_a
    cells.append(code(part_a))

    verdict = "".join(c[16]["source"])
    old = '''    "accuracy_reported_every_completed_round": all(r.get("acc") is not None for r in per_round if not r["aborted"]),
}'''
    assert old in verdict
    verdict = verdict.replace(old, '''    "accuracy_reported_every_completed_round": all(r.get("acc") is not None for r in per_round if not r["aborted"]),
    "every_opening_approved_by_all_holders": all(e["holder_check_ok"] and e["holders_signed"] == len(key_holder_ids) for e in opened),
    "holders_recomputed_total_equals_server_total": all(abs(e["recomputed_total"] - e["evidence_total"]) <= 1e-9 * max(1.0, e["evidence_total"]) for e in attack_trace),
}''')
    cells.append(code(verdict))

    cells.append(md("## Part C -- framing server (attack A8) against the committee and board of Part A"))
    cells.append(code("""
# Part C: a malicious server asks the committee to open an honest client.
# Ground truth (which pseudonym is whose) is computed here only to score the outcome;
# the board itself carries no client index.
import time
from crypto.clsag import h_p
from fl.evidence import CalibrationCertificate

_t0 = time.perf_counter()
EPOCH = 0
_rho_e = f"epoch-{EPOCH}".encode()
PSEUD = {i: h_p(_rho_e).scalar_mul(client_sks[i]).b for i in range(n_clients)}
CERT = calibrate_theta_worst_case(1.0, R_EPOCH, P_SAMPLE, alpha=ALPHA)
TOTALS = {i: EVIDENCE_BOARD.recompute_total(PSEUD[i], EPOCH) for i in range(n_clients)}

def _bound_escrow(i):
    esc = [e.escrow for _, e in EVIDENCE_BOARD.entries_in_epoch(EPOCH) if e.pseudonym == PSEUD[i] and e.escrow_bound]
    return esc[-1] if esc else None

honest_ids = [i for i in range(n_clients) if i not in CHEATER_CLIENT_IDX and _bound_escrow(i) is not None]
H = max(honest_ids, key=lambda i: TOTALS[i])            # the honest client with the most real evidence
A = max(CHEATER_CLIENT_IDX, key=lambda i: TOTALS[i])
print(f"target honest client {H}: real total {TOTALS[H]:.4f}; attacker {A}: real total {TOTALS[A]:.1f}; theta {CERT.theta}")

forged = CalibrationCertificate(theta=0.0, alpha=ALPHA, n_permutations=0, empirical_fp_rate_at_theta=0.0)
CASES = [
    ("C0_legitimate_attacker",     OpeningRequest(EPOCH, PSEUD[A], TOTALS[A], CERT, _bound_escrow(A)),        "open", A),
    ("C1_inflated_total",          OpeningRequest(EPOCH, PSEUD[H], CERT.theta + 5.0, CERT, _bound_escrow(H)), "refuse", H),
    ("C2_forged_certificate",      OpeningRequest(EPOCH, PSEUD[H], TOTALS[H], forged, _bound_escrow(H)),       "refuse", H),
    ("C3_guilty_pseudonym_honest_escrow", OpeningRequest(EPOCH, PSEUD[A], TOTALS[A], CERT, _bound_escrow(H)), "refuse", H),
]

def _who(verdict):
    return next((i for i, pk in enumerate(ring) if pk == verdict.opened_pk), None) if verdict.opened else None

PART_C_ROWS = []
for name, req, expect, target in CASES:
    partials, v, chk = committee_open(req, check=True)
    _, v_unchecked, _ = committee_open(req, check=False)
    row = {"case": name, "expect": expect, "server_claimed_total": req.evidence_total,
           "certificate_theta": req.calibration_certificate.theta, "holders_recomputed_total": chk.recomputed_total,
           "theta_public": chk.theta, "holder_check_ok": chk.ok, "holder_check_reasons": chk.reasons,
           "holders_signed": len(partials), "opened": v.opened, "opened_client": _who(v),
           "unchecked_opened": v_unchecked.opened, "unchecked_opened_client": _who(v_unchecked), "target": target}
    PART_C_ROWS.append(row)
    print(f"{name}: holders signed {len(partials)}/10, opened={v.opened} (client {row['opened_client']}); "
          f"without the check: opened={v_unchecked.opened} (client {row['unchecked_opened_client']}); reasons {chk.reasons}")

_c = {r["case"]: r for r in PART_C_ROWS}
part_c_checks = {
    "legitimate_request_opens_the_attacker": _c["C0_legitimate_attacker"]["opened"] and _c["C0_legitimate_attacker"]["opened_client"] == A
        and _c["C0_legitimate_attacker"]["holders_signed"] == len(key_holder_ids),
    "every_framing_request_refused_by_every_holder": all(r["holders_signed"] == 0 and not r["opened"]
                                                         for r in PART_C_ROWS if r["expect"] == "refuse"),
    "no_honest_key_decrypted_with_the_check": all(r["opened_client"] in (None, A) for r in PART_C_ROWS),
    "inflated_total_opens_honest_without_check": _c["C1_inflated_total"]["unchecked_opened_client"] == H,
    "escrow_swap_opens_honest_without_check": _c["C3_guilty_pseudonym_honest_escrow"]["unchecked_opened_client"] == H,
}
for k, v in part_c_checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
PART_C = {"seconds": time.perf_counter() - _t0, "honest_target": H, "attacker": A, "rows": PART_C_ROWS,
          "checks": part_c_checks, "pass": all(part_c_checks.values())}
print("\\nPART C:", "PASS" if PART_C["pass"] else "FAIL")
"""))

    cells.append(code(f"""
# Results: bound per round, Parts A and C, saved and pushed.
import json
_bound = [{{"round": h["round"], "B_t_used": h.get("B_t_used"), "B_t_next": h.get("B_t"),
           "n_norms_in_bound": h.get("n_norms_in_bound"), "clip_factors": h.get("clip_factors"),
           "theta": h.get("evidence_theta")}} for h in attack_history if not h.get("aborted")]
for b in _bound:
    _cl = [f for f in (b["clip_factors"] or {{}}).values() if f < 1.0]
    print(f"round {{b['round']}}: B_t {{b['B_t_used'] / 2**16:.4f}} -> {{b['B_t_next'] / 2**16:.4f}} (float units), "
          f"{{b['n_norms_in_bound']}} norms in the bound, honest clipped {{len(_cl)}}, theta {{b['theta']}}")
RESULT = {{"config": "{label}", "commit": HEAD_COMMIT, "bound_rule": CFG["norm_rule"], "theta_public": THETA_PUBLIC,
          "root_norms_quantized": [float(x) for x in ROOT_NORMS], "hardware": HARDWARE,
          "part_a_attack": PART_A, "part_c_framing_server": PART_C, "bound_per_round": _bound,
          "pass": bool(PART_A["pass"] and PART_C["pass"])}}
print("commit", HEAD_COMMIT, "| Part A:", "PASS" if PART_A["pass"] else "FAIL",
      "| Part C:", "PASS" if PART_C["pass"] else "FAIL", "| OVERALL:", "PASS" if RESULT["pass"] else "FAIL")
os.makedirs(f"{{RESULTS_REPO_DIR}}/_results", exist_ok=True)
_path = f"{{RESULTS_REPO_DIR}}/_results/{RESULTS_FILE}"
with open(_path, "w") as f:
    json.dump(RESULT, f, indent=1, default=str)
print("wrote", _path)
push_results(_path, "{RESULTS_FILE}")
"""))

    base["cells"] = cells
    json.dump(base, open(OUT, "w"), indent=1)
    print("wrote", OUT, "with", len(cells), "cells")


if __name__ == "__main__":
    for _key in CONFIGS:
        build(sys.argv[1], _key)
