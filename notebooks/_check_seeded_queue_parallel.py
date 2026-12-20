"""Run: python notebooks/_check_seeded_queue_parallel.py  (needs torch; uses /tmp/qtest).
Simulates the whole 24-run campaign of RUN_SEEDED_FINAL_ALL.ipynb with the
training loop stubbed (12 simulated minutes per round) and a local bare git
repo standing in for GitHub. Each "session" is a fresh namespace and a fresh
clone, as a new Kaggle session would be. Session 3 is killed hard mid-round
(no push), as a crashed Kaggle session would be."""
import json, os, shutil, subprocess, sys
import torch

REPO = "/home/claude/fl-zkp"
sys.path.insert(0, REPO)
os.environ["JANUS_ALLOW_PURE_PYTHON_GROUP"] = "1"
KEYS = ["TINY_CNN_MNIST", "TINY_CNN_FEMNIST", "SMALL_RESNET_MNIST", "SMALL_RESNET_FEMNIST"]
def cells_of(key):
    nb = json.load(open(f"{REPO}/notebooks/seeded_final_parallel/RUN_SEEDED_FINAL_{key}.ipynb"))
    c = ["".join(x["source"]) for x in nb["cells"]]
    return c[7], c[8], c[9], c[10], c[11]
ROOT = "/tmp/qtest/run"
REMOTE = f"{ROOT}/remote.git"
def make_remote():
    shutil.rmtree(ROOT, ignore_errors=True); os.makedirs(ROOT)
    subprocess.run(["git", "init", "-q", "--bare", REMOTE], check=True)
    seed_clone = f"{ROOT}/seed"
    subprocess.run(["git", "clone", "-q", REMOTE, seed_clone], check=True)
    open(f"{seed_clone}/README", "w").write("x")
    subprocess.run("git add -A && git -c user.email=a@b -c user.name=t commit -qm init && git push -q origin HEAD:main",
                   shell=True, cwd=seed_clone, check=True)

class FakeTime:
    def __init__(self): self.now = 1_000_000.0
    def time(self): return self.now
    def perf_counter(self): return self.now
    def sleep(self, s):
        self.now += s
        import time as _t, random as _r; _t.sleep(_r.uniform(0.02, 0.15))

STUB = {
    "config": "CFG = {'norm_rule': {'rule': 'median_clip'}, 'seed': 0}",
    "data": "DATA = {'server_root': None, 'client_train': None}",
    "data5b": "EVAL_IMAGES = torch.zeros(4, 1); EVAL_LABELS = torch.zeros(4, dtype=torch.long)",
    "ring": "ring = client_sks = pairwise_secrets = PK_trace = None",
    "opening": "traceability_log = []\nEVIDENCE_BOARD = None\ndef on_pseudonym_flagged(*a): pass",
    "model": "model = torch.nn.Linear(1, 1); model_shapes = None; dim = 4; flat_w = torch.zeros(4)\n"
             "SEEN_INIT.append((RUN['tag'], float(torch.rand(1))))",
}
SEEN_INIT = []        # torch RNG right after the model cell: must be identical for the same seed every time
KILL = {"session": None, "round": None}

def make_fake_loop(G, ft, session):
    def fake_loop(*, rounds, checkpoint_path, resume_from, on_checkpoint_saved, cheater_client_idx=None, **kw):
        start = resume_from["round"] + 1 if resume_from else 0
        history = list(resume_from["history"]) if resume_from else []
        cheat = cheater_client_idx or []
        for t in range(start, rounds):
            ft.now += 12 * 60
            import time as _t; _t.sleep(0.05)
            if KILL["session"] == session and t == KILL["round"]:
                raise KeyboardInterrupt("simulated Kaggle crash, mid-round, nothing saved")
            if cheat and t == 0:
                for i in cheat:
                    G["traceability_log"].append({"opened": True, "opened_client_index": i, "opened_is_attacker": True})
            history.append({"round": t, "eval": {"acc": 0.5 + t / 100}, "accepted": 50 - len(cheat),
                            "rejected_reasons": {i: ["V3_norm"] for i in cheat},
                            "accepted_client_indices": [i for i in range(50) if i not in cheat],
                            "clip_factors": {}, "B_t_used": 1.0, "B_t": 1.0})
            torch.save({"round": t, "history": history}, checkpoint_path)
            on_checkpoint_saved(checkpoint_path, t)
        return None, history
    return fake_loop

def session(n, key, part="all"):
    SETTINGS, GITC, ENGINE, QUEUEC, STATUS = cells_of(key)
    ft = FakeTime()
    G = {"__name__": "__nb__"}
    G.update(SESSION_START=ft.now, HEAD_COMMIT="b0c7b51", HARDWARE={"sim": True})
    exec(SETTINGS.replace('PART = "all"', f'PART = "{part}"'), G)
    ck = "/kaggle/working/FL-ZKP-checkpoints"
    clone = f"{ROOT}/clone_{key}_{n}"
    # what cell 5's first-time branch does, against the local remote
    subprocess.run(["git", "clone", "-q", "--depth", "1", "file://" + REMOTE, clone], check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=clone); subprocess.run(["git", "config", "user.name", "t"], cwd=clone)
    if subprocess.run(["git", "fetch", "-q", "origin", "results-seeded-final:refs/remotes/origin/results-seeded-final"], cwd=clone).returncode == 0:
        subprocess.run(["git", "checkout", "-q", "-B", "results-seeded-final", "origin/results-seeded-final"], cwd=clone, check=True)
    else:
        subprocess.run(["git", "checkout", "-q", "-b", "results-seeded-final"], cwd=clone, check=True)
    exec(GITC.replace(f'"{ck}"', repr(clone)), G)
    G["time"] = ft
    exec(ENGINE, G)
    G["time"] = ft
    G["CONFIG_CELLS"] = {k: STUB for k in G["CONFIG_CELLS"]}
    G["run_training_loop"] = make_fake_loop(G, ft, (key, n))
    G["bootstrap_norms_from_server_root"] = lambda *a, **k: [1.0]
    G["load_checkpoint"] = lambda p: torch.load(p, weights_only=False)
    G["SEEN_INIT"] = SEEN_INIT
    try:
        exec(QUEUEC, G)
    except KeyboardInterrupt as e:
        print(f"[session {n}] {e}")
        return G, ft, True
    exec(STATUS, G)
    return G, ft, False

def remote_results():
    out = subprocess.run(["git", "--git-dir", REMOTE, "ls-tree", "-r", "--name-only", "results-seeded-final"],
                         capture_output=True, text=True).stdout.split()
    return sorted(f for f in out if f.startswith("_results/"))

def worker(key):
    import io, contextlib
    if key == "TINY_CNN_FEMNIST":
        KILL.update(session=(key, 2), round=7)
    log = io.StringIO(); n = 0
    with contextlib.redirect_stdout(log):
        while n < 10:
            mine = [f for f in remote_results() if key.lower() in f]
            if len(mine) == 6:
                break
            n += 1
            G, ft, crashed = session(n, key)
            used = (ft.now - G["SESSION_START"]) / 3600
            print(f"[{key} session {n}] {'CRASHED' if crashed else 'ended'} after {used:.2f} simulated h")
            assert used <= 12.0, "a session ran past Kaggle's 12-h limit"
    return key, n, SEEN_INIT, [l for l in log.getvalue().splitlines() if "session" in l or "stopped" in l or "resuming" in l or "FAILED" in l or "=== attack7_tiny_cnn_femnist_s1" in l]

if __name__ == "__main__":
    import multiprocessing as mp
    make_remote()
    with mp.get_context("fork").Pool(4) as pool:
        out = pool.map(worker, KEYS)
    seen = []
    for key, n, s_init, lines in out:
        print(f"--- {key}: {n} sessions"); print("\n".join("   " + l for l in lines))
        seen += s_init
    files = remote_results()
    assert len(files) == 24, files
    bad = []
    for f in files:
        r = json.loads(subprocess.run(["git", "--git-dir", REMOTE, "show", f"results-seeded-final:{f}"],
                                      capture_output=True, text=True).stdout)
        rounds = [x["round"] for x in r["per_round"]]
        if rounds != list(range(20)) or not r["pass"]:
            bad.append((f, rounds, r["checks"]))
        if r["resumed_after_rounds"]:
            print("resumed:", f.split("/")[-1], r["resumed_after_rounds"])
    assert not bad, bad
    by = {}
    for tag, v in seen:
        by.setdefault(tag, set()).add(v)
    assert all(len(v) == 1 for v in by.values()), by
    per_seed = {}
    for tag, v in by.items():
        per_seed.setdefault(tag[-2:], set()).update(v)
    print("model-init RNG draw per seed (one value each = same seeding in every notebook and session):",
          {k: sorted(round(x, 6) for x in v) for k, v in per_seed.items()})
    print("ALL 24 RUNS COMPLETE from 4 parallel notebooks: rounds 0-19 exactly once each, every verdict PASS, "
          "no session over 12 h, crash recovered")
