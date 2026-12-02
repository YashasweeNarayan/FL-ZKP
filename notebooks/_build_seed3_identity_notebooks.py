"""Generates 8 single-run notebooks, RUN_MVP_SEED3_<KIND>_<MODEL>_<DATASET>.ipynb
(2026-12-02): the paper's 8 headline runs (4 clean + 4 attack7, 50 clients,
20 rounds, sec.6.2 traceability wired in) under SEED 3, one run per notebook,
with the live identity check (2026-12-01) switched on.

Purpose:
  * a third seed under the fully-seeded protocol (seeds 1-3 all seed torch;
    seed 0 did not), so the headline table is mean +/- std over seeds 1-3
    with seed 0 in the appendix;
  * live end-to-end identity evidence on all four combos: each attack7 run
    must de-anonymize exactly its 7 real attackers and nobody else; each
    clean run must open nobody.

One run per notebook so each fits one Kaggle session (~4.5-5.2 h measured)
and never needs a resume. A resume regenerates client keys and re-opens
attackers already opened (FIX.md 2026-12-01 resume note), so the
verification cell refuses to report a clean PASS for a resumed run.

Two additions beyond the seed-benchmark cells:
  * a results JSON (`_results/seed3_<slug>.json`: per-round accuracy, V3,
    every opening with the de-anonymized client index and whether it is a
    real attacker) committed and pushed to the run's own checkpoint branch,
    so the claim is checkable from the repository alone;
  * a final PASS/FAIL verification cell with explicit criteria.

All training/crypto/run cells are reused verbatim from
_build_mvp_run_notebooks.py via _build_seed_benchmark_split_notebooks.py --
no new training or crypto code. Branches: `<clean branch>-clean-seed3`,
`<attack7 branch>-seed3`.
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
import _build_seed_benchmark_split_notebooks as sb  # noqa: E402
from _build_final_grid_notebook import CLEAN_CASES, ATTACK7_CASES, _capture_eval_cell  # noqa: E402

SEED = 3
N_ATTACKERS = 7

# Re-point the seed-benchmark helpers at the seed-3 run list (they read sb.RUNS).
sb.RUNS = [(SEED, "clean", i, c) for i, c in enumerate(CLEAN_CASES)] + \
          [(SEED, "attack7", i, c) for i, c in enumerate(ATTACK7_CASES)]
assert len(sb.RUNS) == 8


def _filename(idx):
    seed, kind, cfg, d, label, branch, slug, repo_dir = sb._run_meta(idx)
    return f"RUN_MVP_SEED3_{kind.upper()}_{d['model'].upper()}_{d['dataset_label'].upper()}.ipynb"


def _title_md(idx):
    seed, kind, cfg, d, label, branch, slug, repo_dir = sb._run_meta(idx)
    expect = (f"V3 rejects all {N_ATTACKERS} attackers; the committee de-anonymizes **exactly the "
              f"{N_ATTACKERS} real attackers** (every IDENTITY CHECK line says CORRECT) and nobody else."
              if kind == "attack7" else
              "nobody is flagged and **nobody is de-anonymized** (no IDENTITY CHECK lines at all) -- "
              "the false-accusation check.")
    others = "\n".join(f"- `{_filename(i)}`" for i in range(8) if i != idx)
    return f"""\
# Seed 3 headline run: {label}

One of 8 single-run notebooks (4 clean + 4 attack7, 50 clients, 20 rounds,
§6.2 traceability wired in) under **seed 3**. Together with seeds 1-2
(`RUN_MVP_SEED_BENCHMARK_PART*`) every headline cell gets 3 seeds under one
fully-seeded protocol (mean +/- std); seed 0 goes in the appendix.

Checkpoint branch: `{branch}`

**Expected**: {expect}

**Run all cells top to bottom in ONE session** (~4.5-5.2 h; one Kaggle
session is 12 h). If the session dies, re-running resumes from the last
checkpoint, but the final cell will then mark the identity result
RESUMED -- not a clean pass -- because a resume regenerates keys and
re-opens clients opened before. A resumed run is still valid for accuracy
and V3.

The last two cells push a results JSON to the checkpoint branch
(`_results/seed3_{slug}.json`) and print a PASS/FAIL verdict.

All 8 notebooks are independent and can run in parallel:
{others}
"""


def _session_marker_cell():
    return """\
# Record whether this session resumed an earlier checkpoint (read by the
# verification cell): a resume regenerates keys and re-opens earlier openings.
_resumed_from_round = resume_from['round'] if resume_from is not None else None
print("fresh run (no resume)" if _resumed_from_round is None
      else f"RESUMED from checkpoint round {_resumed_from_round} -- identity result will be marked RESUMED")
"""


def _results_push_cell(idx):
    seed, kind, cfg, d, label, branch, slug, repo_dir = sb._run_meta(idx)
    return f"""\
# Write this run's results to the checkpoint branch, so the identity claim
# can be checked from the repository alone (not just this notebook's log).
import json
_attackers = sorted(CHEATER_CLIENT_IDX)
_opened = [
    {{"round": r, "opened_client_index": i, "is_real_attacker": ok}}
    for (r, i, ok) in id_checks_{slug}
]
_record = {{
    "seed": {seed},
    "kind": "{kind}",
    "model": "{d['model']}",
    "dataset": "{d['dataset_label']}",
    "branch": CKPT_BRANCH,
    "n_clients": n_clients,
    "rounds_in_history": n_rounds_{slug},
    "accepted_rounds": n_accepted_{slug},
    "resumed_from_round": _resumed_from_round,
    "attacker_client_indices": _attackers,
    "v3": v3_{slug},
    "acc_curve": acc_curve_{slug},
    "headline_acc": headline_acc_{slug},
    "global_val_acc": val_acc_{slug},
    "n_flagged_this_session": len(traceability_log_{slug}),
    "openings": _opened,
    "distinct_opened_clients": sorted({{o["opened_client_index"] for o in _opened if o["opened_client_index"] is not None}}),
}}
_res_dir = os.path.join(CKPT_REPO_DIR, "_results")
os.makedirs(_res_dir, exist_ok=True)
_res_path = os.path.join(_res_dir, "seed3_{slug}.json")
with open(_res_path, "w") as f:
    json.dump(_record, f, indent=1)
_git(["add", "-A"])
_c = _git(["commit", "-m", "results: seed3 {slug}"], check=False)
_p = _git(["push", "-u", "origin", CKPT_BRANCH], check=False)
print("results file:", _res_path)
print("pushed to", CKPT_BRANCH, "OK" if _p.returncode == 0 else f"FAILED -- {{_p.stderr.strip()}}")
"""


def _verify_cell(idx):
    seed, kind, cfg, d, label, branch, slug, repo_dir = sb._run_meta(idx)
    if kind == "attack7":
        checks = f"""\
_attackers = set(CHEATER_CLIENT_IDX)
_opened_idx = [o["opened_client_index"] for o in _record["openings"]]
_checks = {{
    "all 20 rounds in history": _record["rounds_in_history"] == 20,
    "no aborted rounds": _record["accepted_rounds"] == _record["rounds_in_history"],
    "V3 PASS (no attacker ever accepted)": _record["v3"] == "PASS",
    "exactly {N_ATTACKERS} attackers configured": len(_attackers) == {N_ATTACKERS},
    "every opening names a real attacker": all(o["is_real_attacker"] for o in _record["openings"]),
    "every attacker was opened": set(_record["distinct_opened_clients"]) == _attackers,
    "no client opened twice": len(_opened_idx) == len(set(_opened_idx)),
}}
"""
    else:
        checks = """\
_checks = {
    "all 20 rounds in history": _record["rounds_in_history"] == 20,
    "no aborted rounds": _record["accepted_rounds"] == _record["rounds_in_history"],
    "no attackers configured": len(CHEATER_CLIENT_IDX) == 0,
    "nobody flagged": _record["n_flagged_this_session"] == 0,
    "nobody de-anonymized": len(_record["openings"]) == 0,
}
"""
    return f"""\
# Final verdict for: {label}
{checks}
print("=" * 78)
print("SEED 3 VERIFICATION -- {label}")
print("=" * 78)
for _name, _ok in _checks.items():
    print(f"  [{{'PASS' if _ok else 'FAIL'}}] {{_name}}")
print(f"  headline accuracy: {{_record['headline_acc']:.4f}}  (global_val {{_record['global_val_acc']:.4f}})")
if _record["resumed_from_round"] is not None:
    print(f"\\nRESUMED from round {{_record['resumed_from_round']}}: identity checks above cover only this session "
          "and may include re-openings of clients opened before the resume. Accuracy and V3 are still valid; "
          "for a clean identity claim, re-run this notebook from a fresh branch.")
    _verdict = "RESUMED"
else:
    _verdict = "PASS" if all(_checks.values()) else "FAIL"
print(f"\\nVERDICT: {{_verdict}}")
if _verdict == "FAIL":
    raise AssertionError(f"seed-3 verification failed for {label}: "
                         + ", ".join(n for n, ok in _checks.items() if not ok))
"""


def build_single(idx):
    seed, kind, cfg, d, label, branch, slug, repo_dir = sb._run_meta(idx)
    cells = [("md", _title_md(idx)), ("code", gen.CLONE_CELL), ("code", gen.INSTALL_CELL),
             ("md", gen.RESTART_MD), ("code", gen.SANITY_CELL), ("code", gen.CONFIG_CELL),
             ("code", sb._seed_cell(seed, label)),
             ("code", gen.dataset_cell(d)),
             ("code", gen.RING_CELL),
             ("code", gen.OPENING_HANDLER_CELL),
             ("code", sb._reseed_before_model_cell()),
             ("code", gen.model_cell(d)),
             ("md", gen.CHECKPOINT_MD),
             ("code", gen.git_checkpoint_cell(branch, ckpt_repo_dir=repo_dir)),
             ("code", gen.run_cell(cfg) if kind == "clean" else gen.attack_run_cell(cfg)),
             ("code", _session_marker_cell()),
             ("code", sb._preserve_cell(label, slug, kind)),
             ("md", gen.EVAL_MD),
             ("code", gen.eval_cell(d)),
             ("code", _capture_eval_cell(d, slug)),
             ("code", _results_push_cell(idx)),
             ("code", _verify_cell(idx))]
    return gen.nb(cells)


if __name__ == "__main__":
    for i in range(8):
        out = os.path.join(NB_DIR, _filename(i))
        with open(out, "w") as f:
            json.dump(build_single(i), f, indent=1)
        print("wrote", out, "->", sb._run_meta(i)[5])
