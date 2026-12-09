"""Generates RUN_PROOF_FIXES_DEMO.ipynb (2026-12-10, branch proof-fixes).

Checks the two changes Lemma 2 and Lemma 4 need, on real libsodium
(rbcl), BEFORE they are merged into main:
  1. tests: tests/test_proof_fixes.py plus every norm-proof, ring-signature,
     R_cons and strong-Fiat-Shamir test, with PASS/FAIL per file;
  2. a naive cross-epoch linking attempt on 50 clients' epoch tags
     (should match at chance, 1/50);
  3. the primitive microbenchmark (tools/proof_microbench.py) re-run on the
     new code, since {0,1} weights change the norm-proof timings.
Results: branch `results-proof-fixes-demo`, file proof_fixes_demo.json.

Run with:  python3 notebooks/_build_proof_fixes_demo_notebook.py
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
from _build_research_fix_notebooks import GPU_CELL, KAGGLE_REPO_DIR, _results_push_cell  # noqa: E402

BRANCH = "results-proof-fixes-demo"

TITLE = """\
# Proof-fixes demo -- run on the `proof-fixes` branch before merging into main

Two code changes, needed for the full proofs of Lemma 2 and Lemma 4:

1. **Wraparound weights in {0,1}, drawn bit by bit from SHAKE-256** (were
   +1/-1 from a 64-bit LCG). With +-1 weights a sketch coordinate equal to
   (L+1)/2 ("half-integral residue") passed every test, and four of them read
   as squared norm 1. With {0,1} weights it is caught with probability 1/2
   per test.
2. **The ring-signature hash now includes both scopes** (round and epoch)
   and the bases derived from them, as strong Fiat-Shamir requires.

This notebook prints PASS/FAIL for:
- **A.** the test files for these changes, on real libsodium;
- **B.** a naive attempt to link 50 clients' epoch tags across two epochs
  (should succeed at chance, 1/50 = 2 %);
- **C.** the primitive microbenchmark on the new code (norm-proof timings
  change with {0,1} weights).

`main` is untouched until these pass.

**Hardware:** Kaggle GPU T4 x2 (CPU only is fine). **Expected time:** about
20-30 min. Results: branch `results-proof-fixes-demo`.
"""

CHECKOUT_CELL = """\
# 1b. Switch to the proof-fixes branch (the clone cell above resets to main).
!cd /content/FL-ZKP && git fetch -q origin proof-fixes && git checkout -q -B proof-fixes origin/proof-fixes
!cd /content/FL-ZKP && git log -1 --oneline
"""

TESTS_CELL = """\
# A. Tests on real libsodium (rbcl), one pytest run per file.
import subprocess, sys, time, os
os.chdir('/content/FL-ZKP')
TEST_FILES = ["tests/test_proof_fixes.py", "tests/test_f7_norm_proof.py", "tests/test_f7e_aggregate.py",
              "tests/test_norm_proof_bisection.py", "tests/test_r_cons_consistency.py",
              "tests/test_strong_fiat_shamir.py", "tests/test_trace_wiring.py"]
env = {k: v for k, v in os.environ.items() if k != "JANUS_ALLOW_PURE_PYTHON_GROUP"}   # real rbcl only
from crypto.ristretto import backend_name
print("group backend:", backend_name())
test_results = {}
for f in TEST_FILES:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", f, "-p", "no:cacheprovider"],
                       capture_output=True, text=True, env=env)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    test_results[f] = {"returncode": r.returncode, "summary": last, "seconds": round(time.time() - t0, 1)}
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {f}: {last}")
    if r.returncode != 0:
        print(r.stdout[-3000:])
PART_A_PASS = all(v["returncode"] == 0 for v in test_results.values())
print("\\nPART A:", "PASS" if PART_A_PASS else "FAIL")
"""

LINK_CELL = """\
# B. Naive cross-epoch linking. 50 clients sign in epoch 0 and in epoch 1; the
# "attacker" sees both lists of epoch tags (shuffled) and the ring, and tries
# to match each epoch-1 tag to its epoch-0 tag by byte similarity. This can
# only show that SIMPLE linking fails -- the proof covers every attacker.
import numpy as np
from crypto import clsag
from crypto.ristretto import Scalar, scalar_mul_base
rng = np.random.default_rng(0)
N = 50
sks = [Scalar.random() for _ in range(N)]
ring = [scalar_mul_base(s) for s in sks]
tags0 = [clsag.sign(sks[i], i, ring, b"m", b"round-24", b"epoch-0").key_image_epoch.b for i in range(N)]
tags1 = [clsag.sign(sks[i], i, ring, b"m", b"round-25", b"epoch-1").key_image_epoch.b for i in range(N)]
perm = rng.permutation(N)                       # hidden: epoch-1 position j belongs to client perm[j]
tags1_shuffled = [tags1[k] for k in perm]
def hamming(a, b): return sum(bin(x ^ y).count("1") for x, y in zip(a, b))
def numeric(a, b): return abs(int.from_bytes(a, "little") - int.from_bytes(b, "little"))
link_results = {}
for name, dist in (("hamming", hamming), ("numeric", numeric)):
    correct = sum(1 for j in range(N) if int(np.argmin([dist(tags1_shuffled[j], t0) for t0 in tags0])) == perm[j])
    link_results[name] = correct / N
    print(f"{name:8s} matching: {correct}/{N} = {correct / N:.2f} (chance {1 / N:.2f})")
same_epoch_linkable = all(clsag.sign(sks[i], i, ring, b"x", b"round-3", b"epoch-0").key_image_epoch.b == tags0[i]
                          for i in range(5))
tag_is_not_pk = all(t not in {pk.b for pk in ring} for t in tags0 + tags1)
print("same-epoch tags link (by design):", same_epoch_linkable, "| tag never equals a public key:", tag_is_not_pk)
# PASS: matching no better than a generous chance margin (binomial, p = 1/50, n = 50: P(X >= 5) < 0.02)
PART_B_PASS = all(v * N < 5 for v in link_results.values()) and same_epoch_linkable and tag_is_not_pk
print("\\nPART B:", "PASS" if PART_B_PASS else "FAIL")
"""

BENCH_CELL = """\
# C. Primitive microbenchmark on the new code (same script and settings as the
# earlier run, results/fixes/fix_proof_microbench.json, for comparison).
import json, subprocess, sys, time
t0 = time.time()
r = subprocess.run([sys.executable, "tools/proof_microbench.py", "--out", "/kaggle/working/microbench_proof_fixes.json"],
                   capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-2000:])
bench = json.load(open("/kaggle/working/microbench_proof_fixes.json")) if r.returncode == 0 else None
PART_C_PASS = bench is not None
print(f"\\nPART C: {'PASS' if PART_C_PASS else 'FAIL'} ({(time.time() - t0) / 60:.1f} min)")
"""

COLLECT_CELL = """\
import subprocess
commit = subprocess.run(["git", "-C", "/content/FL-ZKP", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
DEMO = {"branch": "proof-fixes", "commit": commit, "hardware": HARDWARE,
        "part_a_tests": test_results, "part_a_pass": PART_A_PASS,
        "part_b_linking": link_results, "part_b_pass": PART_B_PASS,
        "part_c_microbench": bench, "part_c_pass": PART_C_PASS}
print("A tests:", "PASS" if PART_A_PASS else "FAIL", "| B linking:", "PASS" if PART_B_PASS else "FAIL",
      "| C microbench:", "PASS" if PART_C_PASS else "FAIL")
"""


def build():
    return gen.nb([
        ("md", TITLE),
        ("code", gen.CLONE_CELL),
        ("code", CHECKOUT_CELL),
        ("code", gen.INSTALL_CELL),
        ("md", gen.RESTART_MD),
        ("code", gen.SANITY_CELL),
        ("code", GPU_CELL),
        ("md", gen.CHECKPOINT_MD),
        ("code", gen.git_checkpoint_cell(BRANCH, ckpt_repo_dir=KAGGLE_REPO_DIR)),
        ("md", "## A -- tests on real libsodium"),
        ("code", TESTS_CELL),
        ("md", "## B -- naive cross-epoch linking"),
        ("code", LINK_CELL),
        ("md", "## C -- microbenchmark on the new code"),
        ("code", BENCH_CELL),
        ("code", COLLECT_CELL),
        ("code", _results_push_cell("proof_fixes_demo.json", "DEMO")),
    ])


if __name__ == "__main__":
    with open(os.path.join(NB_DIR, "RUN_PROOF_FIXES_DEMO.ipynb"), "w") as f:
        json.dump(build(), f, indent=1)
    print("wrote RUN_PROOF_FIXES_DEMO.ipynb")
