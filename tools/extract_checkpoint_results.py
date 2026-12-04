"""Extract per-run results from committed checkpoint files without torch.

Usage: python3 -I tools/extract_checkpoint_results.py <dir of <branch>.pt files> <out.json>

Each checkpoint (fl/round_loop.py::save_checkpoint) is a torch zip archive whose
data.pkl holds {"round", "w_t", "threshold", "history", "suspect_tracker"}.
Tensors are stubbed out; `history` (plain Python) is read intact. Added
2026-12-04 to consolidate every paper result from the GitHub checkpoint
branches into one file (method first used 2026-11-28, FIX.md).
"""
import io
import json
import os
import pickle
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _Stub:
    def __init__(self, *a, **k):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("torch"):
            return _Stub
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return None


def load(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return _Unpickler(io.BytesIO(z.read(name))).load()


def n_attackers(branch):
    if "attack7" in branch:
        return 7
    m = re.search(r"-(\d+)pct", branch)
    return {"10": 5, "20": 10, "30": 15}[m.group(1)] if m else 0


def summarize(branch, ckpt):
    h = ckpt["history"]
    n = n_attackers(branch)
    att = set(range(n))
    accepted = any(att & set(x.get("accepted_client_indices") or []) for x in h)
    rejected = any(att & set((x.get("rejected_reasons") or {}).keys()) for x in h)
    flag_rounds = [x["round"] for x in h if x.get("evidence_newly_flagged")]
    evals = [x for x in h if "eval" in x]
    rounds = [x["round"] for x in h]
    return {
        "branch": branch,
        "checkpoint_round": ckpt["round"],
        "rounds_in_history": len(h),
        "history_consistent": rounds == list(range(ckpt["round"] + 1)),
        "aborted_rounds": sum(1 for x in h if x.get("aborted")),
        "n_attackers": n,
        "v3": ("FAIL" if accepted else "PASS" if rejected else "INCONCLUSIVE") if n else None,
        "first_flag_round": flag_rounds[0] if flag_rounds else None,
        "flag_events": sum(len(x.get("evidence_newly_flagged") or []) for x in h),
        "final_acc": evals[-1]["eval"]["acc"] if evals else None,
        "acc_curve": [x["eval"]["acc"] for x in evals],
    }


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    rows = []
    for f in sorted(os.listdir(src)):
        if f.startswith("colab-checkpoints-") and f.endswith(".pt"):
            rows.append(summarize(f[:-3], load(os.path.join(src, f))))
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"{len(rows)} runs -> {out}")
