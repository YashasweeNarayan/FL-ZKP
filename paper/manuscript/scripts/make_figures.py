"""Builds the manuscript's data figures from the repository's result files.

Every number drawn comes from:
  results/checkpoint_results.json         accuracy curves (seeds 1-3)
  results/PAPER_RESULTS.md, section 5      baseline-attack grid (incl. log-only cells)
  results/followup/ladder_*.json           cost ladder
  results/followup/sketch_distortion_and_scale.json
  results/fixed_attacks_v2/*.json            corrected-bound runs

Run from anywhere:  python3 paper/manuscript/scripts/make_figures.py
Writes PDF figures to paper/manuscript/figures/.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = REPO / "results"
OUT = HERE.parent / "figures"

FULL_W = 5.15      # sn-jnl single-column text width, 31 pc
COMBOS = [("case1", "tiny_cnn", "tiny_cnn + MNIST"), ("case2", "tiny_cnn", "tiny_cnn + FEMNIST"),
          ("case1", "small_resnet", "small_resnet + MNIST"), ("case2", "small_resnet", "small_resnet + FEMNIST")]
C_CLEAN, C_ATTACK = "#3b6ea8", "#d9822b"
ATTACK_COLORS = {"signflip": "#c0392b", "noise": "#7f8c8d", "scale_to_threshold": "#2c7fb8",
                 "low_and_slow": "#41ab5d"}
ATTACK_NAMES = {"signflip": "sign flip", "noise": "Gaussian noise", "scale_to_threshold": "scale to bound",
                "low_and_slow": "low and slow"}

STYLE = {  # plain-matplotlib equivalent of the house style used for the paper
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
}


def _curves():
    data = json.loads((RES / "checkpoint_results.json").read_text())
    by_branch = {e["branch"]: e for e in data}
    out = {}
    for case, model, _ in COMBOS:
        for kind in ("clean", "attack7"):
            out[(case, model, kind)] = np.array(
                [by_branch[f"colab-checkpoints-{case}-{model}-{kind}-seed{s}"]["acc_curve"] for s in (1, 2, 3)])
    return out


def fig_accuracy():
    curves = _curves()
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.7), sharex=True)
    for ax, (case, model, title) in zip(axes.ravel(), COMBOS):
        for kind, color, name in (("clean", C_CLEAN, "no attacker"), ("attack7", C_ATTACK, "7 of 50 attackers")):
            arr = curves[(case, model, kind)]
            r = np.arange(1, arr.shape[1] + 1)
            for run in arr:
                ax.plot(r, run, color=color, lw=0.5, alpha=0.35)
            ax.plot(r, arr.mean(0), color=color, lw=1.4, marker="o", ms=2.2, label=name)
        ax.set_title(title)
        ax.margins(x=0.03, y=0.06)
    for ax in axes[1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy")
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    return fig


def _grid_from_paper_results():
    text = (RES / "PAPER_RESULTS.md").read_text()
    sec = text.split("## 5.")[1].split("## 6.")[0]
    grid = {}
    for line in sec.splitlines():
        m = re.match(r"\| (\S+\+\S+) \| (\w+) \| (.+) \|$", line.strip())
        if not m:
            continue
        combo, attack, cells = m.group(1), m.group(2), m.group(3).split(" | ")
        for frac, cell in zip((10, 20, 30), cells):
            v3, flag, acc = [c.strip() for c in cell.split(" / ")]
            log_only = "log only" in acc
            grid[(combo, attack, frac)] = (v3 == "PASS", float(acc.split()[0]), log_only)
    return grid


def fig_signflip():
    """Sign flip is the only bound-independent attack of the baseline grid. The noise,
    scale-to-threshold and low-and-slow cells used the bound in the wrong units
    (FIX.md 2026-12-07) and are not drawn."""
    grid = _grid_from_paper_results()
    curves = _curves()
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 2.2))
    keys = {"case1": "MNIST", "case2": "FEMNIST"}
    for ax, (case, model, title) in zip(axes, COMBOS):
        combo = f"{model}+{keys[case]}"
        clean_final = curves[(case, model, "clean")][:, -1]
        mu, sd = clean_final.mean(), clean_final.std(ddof=1)
        ax.axhspan(mu - sd, mu + sd, color="0.85", lw=0)
        ax.axhline(mu, color="0.45", lw=0.8)
        ys = [grid[(combo, "signflip", f)][1] for f in (10, 20, 30)]
        ax.plot([10, 20, 30], ys, color=ATTACK_COLORS["signflip"], lw=1.0, marker="o", ms=3.6)
        ax.set_title(title.replace(" + ", "\n"), fontsize=8)
        ax.set_xticks([10, 20, 30])
        ax.margins(x=0.15, y=0.12)
    axes[0].set_ylabel("Final test accuracy")
    handles = [plt.Line2D([], [], color=ATTACK_COLORS["signflip"], marker="o", ms=3.6, lw=1.0,
                          label="sign-flip attackers (accepted by V3)"),
               plt.Rectangle((0, 0), 1, 1, color="0.85", label="no attacker, mean ± s.d. (seeds 1-3)")]
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.6)
    fig.text(0.5, 0.16, "Malicious clients (%)", ha="center", va="top", fontsize=9)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.6, columnspacing=1.2)
    return fig


def fig_cost_ladder():
    files = [("tiny_cnn_mnist", "tiny_cnn + MNIST"), ("tiny_cnn_femnist", "tiny_cnn + FEMNIST"),
             ("small_resnet_mnist", "small_resnet + MNIST"), ("small_resnet_femnist", "small_resnet + FEMNIST")]
    rungs = ["fedavg_same_cohort", "+masking", "+ring_sig_escrow", "+norm_proof", "full_system_measured"]
    rung_names = ["FedAvg, same cohort", "+ masking", "+ ring signature, escrow, R_cons",
                  "+ norm proof (V3)", "full system (measured)"]
    colors = ["#3b6ea8", "#d9822b", "#41ab5d", "#8e44ad"]
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.3))
    y = np.arange(len(rungs))[::-1]
    for j, ((f, name), c, mk) in enumerate(zip(files, colors, markers)):
        d = json.loads((RES / "followup" / f"ladder_{f}.json").read_text())
        cum = {r["rung"]: r["cumulative_s"] for r in d["ladder_s_per_round"]}
        ax.plot([cum[r] for r in rungs], y + (j - 1.5) * 0.13, ls="none", marker=mk, ms=3.8, color=c, label=name)
        ax.plot(d["fedavg_full_participation_s_per_round"], -0.95 + (j - 1.5) * 0.13, ls="none", marker=mk,
                ms=3.8, color=c, mfc="white")
    ax.set_xscale("log")
    ax.set_yticks(list(y) + [-0.95])
    ax.set_yticklabels(rung_names + ["FedAvg, all 50 clients"])
    ax.set_xlabel("Seconds per round (50 clients, simulated on one machine)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(3, 2000)
    ax.set_ylim(-1.5, len(rungs) - 0.5)
    ax.legend(loc="upper right", fontsize=7, handletextpad=0.3)
    fig.tight_layout()
    return fig


def fig_sketch_and_scale():
    d = json.loads((RES / "followup" / "sketch_distortion_and_scale.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ms = d["m_list"]
    names = {"tiny_cnn+MNIST": ("#3b6ea8", "o"), "tiny_cnn+FEMNIST": ("#d9822b", "s"),
             "small_resnet+MNIST": ("#41ab5d", "^"), "small_resnet+FEMNIST": ("#8e44ad", "D")}
    for j, (combo, (c, mk)) in enumerate(names.items()):
        dev = [max(d["per_combo"][combo][f"m{m}_after{a_}"]["max_abs_dev"] for a_ in (0, 2)) for m in ms]
        a.plot(np.array(ms) * (1 + (j - 1.5) * 0.04), dev, color=c, marker=mk, ms=3.4, lw=0.9,
               label=combo.replace("+", " + "))
    a.set_xscale("log", base=2)
    a.set_xticks(ms)
    a.set_xticklabels(["1k", "2k", "4k", "8k", "16k"])
    a.set_xlabel("Sketch dimension m")
    a.set_ylabel(r"Largest $|r-1|$")
    a.axvline(8192, color="0.6", lw=0.7, ls="--")
    a.legend(fontsize=7, loc="upper right", handletextpad=0.3)
    a.set_ylim(0, 0.25)
    proj = d["scale"]["projection"]
    np_ = d["scale"]["norm_proof_m8192"]
    ds = [p["d"] for p in proj]
    b.plot(ds, [p["median_s"] for p in proj], color="#3b6ea8", marker="o", ms=3.6, lw=0.9,
           label="sketch projection")
    b.axhline(np_["prove_s"], color="#d9822b", lw=0.9, label="norm proof, prove")
    b.axhline(np_["verify_s"], color="#d9822b", lw=0.9, ls="--", label="norm proof, verify")
    b.legend(loc="upper left", fontsize=7, handlelength=1.8, handletextpad=0.4)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks(ds)
    b.set_xticklabels(["20.6k", "263k", "23.5M"])
    b.set_xlabel("Model parameters d")
    b.set_ylabel("Seconds per client")
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlim(1.2e4, 5e7)
    b.set_ylim(0.02, 1000)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=1.6)
    return fig


def fig_bounded():
    """Corrected-bound runs (results/fixed_attacks_v2/): clean, noise of norm 0.5 B_t,
    low-and-slow at 0.3 B_t; tiny_cnn + MNIST, 10 of 50 attackers, one run each."""
    runs = [("clean", "no attacker", C_CLEAN, "o"), ("noise", "noise, norm 0.5 B_t (10 attackers)", "#7f8c8d", "s"),
            ("lowslow", "scaled to 0.3 B_t (10 attackers)", "#41ab5d", "^")]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.3))
    for key, label, color, mk in runs:
        d = json.loads((RES / "fixed_attacks_v2" / f"{key}.json").read_text())
        rows = [r for r in d["per_round"] if not r.get("aborted")]
        ax.plot([r["round"] + 1 for r in rows], [r["acc"] for r in rows], color=color, marker=mk, ms=3.0, lw=1.0,
                label=label.replace("B_t", "$B_t$"))
    ax.set_xlabel("Round")
    ax.set_ylabel("Test accuracy")
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.margins(x=0.02, y=0.08)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    return fig


def crop_gi_figure():
    """Copies the Kaggle reconstruction figure (results/followup/fig_gi_realistic.png,
    drawn by RUN_GI_REALISTIC; its reconstructions are not stored as data) without its
    title and row labels; the manuscript sets the row labels in LaTeX at text size."""
    from PIL import Image
    im = Image.open(RES / "followup" / "fig_gi_realistic.png")
    im.crop((60, 95, im.width, im.height)).save(OUT / "fig_gi_realistic_crop.png", dpi=(400, 400))


FIGURES = {"fig_accuracy.pdf": fig_accuracy, "fig_signflip.pdf": fig_signflip,
           "fig_cost_ladder.pdf": fig_cost_ladder, "fig_sketch_scale.pdf": fig_sketch_and_scale, "fig_bounded.pdf": fig_bounded}

if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        f = fn()
        f.savefig(OUT / name)
        plt.close(f)
        print("wrote", OUT / name)
    crop_gi_figure()
    print("wrote", OUT / "fig_gi_realistic_crop.png")
