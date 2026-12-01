"""Generates RUN_MVP_SEED_BENCHMARK_PART{1..5}.ipynb -- brutal-review gap #2
(seed variance), 2026-11-29.

What it runs: the paper's headline matrix -- all 4 CLEAN combos and all 4
ATTACK7 (7-of-50 malicious) combos, 20 rounds each, sec.6.2 traceability
wired in -- re-run under two NEW seeds (1 and 2). Together with the
already-completed seed-0 runs (the `-clean-traceability` and
`-attack7-traceability` checkpoint branches, all 8 confirmed complete on
2026-11-28, STATUS.md FIFTY-FIRST item) that gives 3 seeds per cell, so
every headline accuracy can be reported as mean +/- std over 3 runs.

Why 3 seeds: the common minimum in the Byzantine-robust FL literature
(e.g. seeds {1,2,3} reporting min/max/mean); 5-10 is stronger but
doubles-to-triples the ~80 GPU-hours this already costs. See chat
2026-11-28 for the citations and cost estimate.

What a seed controls here (stated honestly, also in the notebook title):
  * CFG['seed'] -> data partition (prepare_case1 / prepare_case2: client
    shards, server_root, global_val, FEMNIST writer assignment incl. the
    unseen_test writers), bootstrap-norm rng, attack7's w_target;
  * python `random`, NumPy global, torch CPU+CUDA RNGs -> model init and
    minibatch shuffling (fl/client.py::local_train_delta falls back to
    the global torch RNG when no per-call seed is passed).
  NOT controlled: client/committee key generation (`Scalar.random()`,
  crypto-grade randomness by design), so VRF self-sampling also differs
  between runs. A seed is therefore "one independent draw of everything
  seedable", not a bit-exact replay.
  Seed-0 caveat: the existing seed-0 runs used CFG['seed']=0 for the
  partition but never seeded torch, so they are an independent draw
  under a slightly looser protocol, not bit-identical to what seed=0
  would give here. Reported as such.

Layout: 16 runs (2 seeds x 8 combos) split 4/3/3/3/3 into 5 standalone
notebooks, each run on its own brand-new checkpoint branch + clone dir:
  clean : <clean ckpt_branch>-clean-seed<S>   e.g. colab-checkpoints-case1-tiny_cnn-clean-seed1
  attack: <attack7 ckpt_branch>-seed<S>       e.g. colab-checkpoints-case1-tiny_cnn-attack7-seed1
None of these existed on the remote when this was written (checked via
git ls-remote). Run cells are reused verbatim from
_build_mvp_run_notebooks.py (run_cell / attack_run_cell), exactly like
_build_final_grid_notebook.py -- no new training/crypto code.
"""
import json
import os
import sys

NB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NB_DIR)
sys.path.insert(0, os.path.dirname(NB_DIR))

import _build_mvp_run_notebooks as gen  # noqa: E402
from _build_final_grid_notebook import CLEAN_CASES, ATTACK7_CASES, _attack_cfg_dict, _capture_eval_cell  # noqa: E402

nb = gen.nb

SEEDS = [1, 2]

# (seed, kind, case_index, cfg) in run order
RUNS = []
for _s in SEEDS:
    for _i, _c in enumerate(CLEAN_CASES):
        RUNS.append((_s, "clean", _i, _c))
    for _i, _c in enumerate(ATTACK7_CASES):
        RUNS.append((_s, "attack7", _i, _c))
assert len(RUNS) == 16

PART_SPLIT = [
    [0, 1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12],
    [13, 14, 15],
]
assert sorted(i for p in PART_SPLIT for i in p) == list(range(len(RUNS)))

PART_FILENAMES = [f"RUN_MVP_SEED_BENCHMARK_PART{p}.ipynb" for p in range(1, 6)]


def _run_meta(idx):
    seed, kind, ci, cfg = RUNS[idx]
    if kind == "clean":
        d = cfg
        label = f"SEED {seed} CLEAN {d['model']}+{d['dataset_label']}"
        branch = f"{d['ckpt_branch']}-clean-seed{seed}"
    else:
        d = _attack_cfg_dict(cfg)
        label = f"SEED {seed} ATTACK7 {d['model']}+{d['dataset_label']}"
        branch = f"{d['ckpt_branch']}-seed{seed}"
    slug = f"s{seed}_{kind}_{d['case_prefix']}_{d['model']}"
    repo_dir = f"/content/FL-ZKP-checkpoints-seed{seed}-{kind}-{ci}"
    return seed, kind, cfg, d, label, branch, slug, repo_dir


def _seed_cell(seed, label):
    return f"""\
# Seed for this run: {label}.
# Controls the data partition (CFG['seed'] -> prepare_case1/prepare_case2),
# bootstrap-norm rng and attack7's w_target (both read CFG['seed'] inside
# the run cell), plus model init and minibatch shuffling (global RNGs).
# Does NOT control crypto key generation (Scalar.random) or therefore VRF
# sampling -- see this notebook's title markdown.
import random
import numpy as np
import torch
SEED = {seed}
CFG['seed'] = SEED
CHEATER_CLIENT_IDX = []  # reset; an attack run cell sets the real list. Read by the opening handler's identity check.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
print(f"seed set to {{SEED}} for: {label}")
"""


def _reseed_before_model_cell():
    return """\
# Re-seed torch right before the model is built, so model init does not
# depend on how much RNG the dataset/ring cells above happened to consume.
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
"""


def _preserve_cell(label, slug, kind):
    attack_part = ""
    if kind == "attack7":
        attack_part = f"""\
v3_{slug} = ("FAIL" if attacker_ever_accepted else ("PASS" if attacker_ever_rejected else "INCONCLUSIVE"))
"""
    else:
        attack_part = f"""\
v3_{slug} = "n/a (no attackers)"
"""
    return f"""\
# Preserve this run's results before the next run resets shared state.
traceability_log_{slug} = list(traceability_log)
n_opened_{slug} = _n_opened_so_far
id_checks_{slug} = list(_opened_identity_checks)  # (round, opened client index, is a real attacker)
n_id_correct_{slug} = sum(1 for _r, _i, _ok in id_checks_{slug} if _ok)
n_rounds_{slug} = len(real_history)
n_accepted_{slug} = sum(1 for h in real_history if not h['aborted'])
acc_curve_{slug} = [h['eval']['acc'] for h in real_history if (not h.get('aborted')) and 'eval' in h]
{attack_part}print(f"run preserved: {label} -- {{n_accepted_{slug}}}/{{n_rounds_{slug}}} rounds accepted, "
      f"{{len(traceability_log_{slug})}} flagged, {{n_opened_{slug}}} opened "
      f"({{n_id_correct_{slug}}}/{{len(id_checks_{slug})}} opened identities are real attackers), V3={{v3_{slug}}}")
"""


def _title_md(part_num, indices):
    runs = "\n".join(f"{k + 1}. {_run_meta(i)[4]} -> branch `{_run_meta(i)[5]}`" for k, i in enumerate(indices))
    others = ", ".join(
        f"Part {p + 1} (runs {PART_SPLIT[p][0] + 1}-{PART_SPLIT[p][-1] + 1})" for p in range(5) if p + 1 != part_num
    )
    return f"""\
# Seed benchmark (gap #2), Part {part_num} of 5 -- {len(indices)} runs

Re-runs the paper's headline matrix (4 clean + 4 attack7 combos, 20 rounds,
\u00a76.2 traceability wired in) under **seeds 1 and 2**. With the existing,
already-complete seed-0 runs (`-clean-traceability` / `-attack7-traceability`
branches) this gives **3 seeds per cell -> mean +/- std** for every headline
accuracy. 16 runs total, split over 5 standalone notebooks; this part runs:

{runs}

Other parts: {others}. All 5 parts are independent and can run in parallel.

**What a seed controls**: data partition (incl. FEMNIST writer assignment and
the unseen-writer test set), bootstrap norms, attack7's target, model init,
minibatch order. **Not** controlled: crypto key generation, hence VRF
sampling -- each seed is an independent draw of everything seedable, not a
bit-exact replay. The seed-0 runs seeded only the partition (torch was
unseeded) -- an independent draw under a slightly looser protocol.

**Runtime**: ~4.5-5.2 h per run (measured from real commit timestamps of the
seed-0 runs), so this part is ~{len(indices) * 4.5:.0f}-{len(indices) * 5.2:.0f} h -- longer than one Kaggle GPU
session. **When the session ends, just run all cells again from the top**:
each run resumes from its last pushed checkpoint; finished runs resume at
round 19 and exit in seconds. Accuracy and V3 numbers survive a resume
(the round history is stored in the checkpoint); the in-notebook
traceability counts only cover rounds run in the current session -- the
full flagging record is recovered afterwards from the checkpoint's
`evidence_newly_flagged` history.

**Expected**: clean runs flag nobody; attack7 runs reject all 7 attackers
(V3 PASS) and flag them early; accuracies close to the seed-0 numbers.
"""


def _summary_cell(part_num, indices):
    lines = [
        "import json",
        "print(\"\\n\" + \"=\"*78)",
        f"print(\"SEED BENCHMARK PART {part_num} SUMMARY\")",
        "print(\"=\"*78)",
        "_seed_results = []",
    ]
    for i in indices:
        seed, kind, cfg, d, label, branch, slug, _ = _run_meta(i)
        lines.append(
            f"print(f'{label}: headline={{headline_acc_{slug}:.4f}}, global_val={{val_acc_{slug}:.4f}}, "
            f"rounds accepted={{n_accepted_{slug}}}/{{n_rounds_{slug}}}, V3={{v3_{slug}}}, "
            f"flagged={{len(traceability_log_{slug})}}, opened={{n_opened_{slug}}}, "
            f"identity correct={{n_id_correct_{slug}}}/{{len(id_checks_{slug})}}')"
        )
        lines.append(
            f"_seed_results.append({{'seed': {seed}, 'kind': '{kind}', 'model': '{d['model']}', "
            f"'dataset': '{d['dataset_label']}', 'branch': '{branch}', "
            f"'headline_acc': headline_acc_{slug}, 'global_val_acc': val_acc_{slug}, "
            f"'acc_curve': acc_curve_{slug}, 'rounds': n_rounds_{slug}, 'accepted_rounds': n_accepted_{slug}, "
            f"'v3': v3_{slug}, 'n_flagged': len(traceability_log_{slug}), 'n_opened': n_opened_{slug}, "
            f"'identity_checks': id_checks_{slug}}})"
        )
    lines += [
        "_out_dir = '/kaggle/working' if os.path.isdir('/kaggle/working') else '/content'",
        f"_out = os.path.join(_out_dir, 'seed_benchmark_part{part_num}.json')",
        "with open(_out, 'w') as f:",
        "    json.dump(_seed_results, f, indent=1)",
        "print('\\nsaved', _out)",
    ]
    return "\n".join(lines) + "\n"


def build_part(part_num, indices):
    cells = [("md", _title_md(part_num, indices)), ("code", gen.CLONE_CELL), ("code", gen.INSTALL_CELL),
             ("md", gen.RESTART_MD), ("code", gen.SANITY_CELL), ("code", gen.CONFIG_CELL)]
    for k, i in enumerate(indices):
        seed, kind, cfg, d, label, branch, slug, repo_dir = _run_meta(i)
        cells.append(("md", f"## Run {k + 1} of {len(indices)}: {label}"))
        cells.append(("code", _seed_cell(seed, label)))
        cells.append(("code", gen.dataset_cell(d)))
        cells.append(("code", gen.RING_CELL))
        cells.append(("code", gen.OPENING_HANDLER_CELL))
        cells.append(("code", _reseed_before_model_cell()))
        cells.append(("code", gen.model_cell(d)))
        cells.append(("md", gen.CHECKPOINT_MD))
        cells.append(("code", gen.git_checkpoint_cell(branch, ckpt_repo_dir=repo_dir)))
        cells.append(("code", gen.run_cell(cfg) if kind == "clean" else gen.attack_run_cell(cfg)))
        cells.append(("code", _preserve_cell(label, slug, kind)))
        cells.append(("md", gen.EVAL_MD))
        cells.append(("code", gen.eval_cell(d)))
        cells.append(("code", _capture_eval_cell(d, slug)))
    cells.append(("code", _summary_cell(part_num, indices)))
    return nb(cells)


if __name__ == "__main__":
    for p, (indices, fn) in enumerate(zip(PART_SPLIT, PART_FILENAMES), start=1):
        out_path = os.path.join(NB_DIR, fn)
        with open(out_path, "w") as f:
            json.dump(build_part(p, indices), f, indent=1)
        print(f"wrote {out_path} ({len(indices)} runs)")
