# Figures, tables and algorithms (2026-12-07)

Data figures are drawn by `scripts/make_figures.py` from the repository's result files
(`python3 paper/manuscript/scripts/make_figures.py`), PDF vector, 5.15 in wide (sn-jnl text
width 31 pc), smallest text 7 pt. Each was checked for overlaps, clipped text and labels on
data after saving, and inspected in the compiled PDF.

## Figures
| Fig. | File | Type | Source |
|---|---|---|---|
| 1 | `figures/fig_architecture.tex` | TikZ | system model (Section 3.2) |
| 2 | `figures/fig_workflow.tex` | TikZ | `fl/round_loop.py` stage order |
| 3 | `figures/fig_laundering.tex` | TikZ | attack A5, `attacks/a5_splice.py` |
| 4 | `figures/fig_trace.tex` | TikZ | `fl/evidence.py`, `fl/trace.py` |
| 5 | `figures/fig_accuracy.pdf` | matplotlib | `results/checkpoint_results.json`, seeds 1–3 |
| 6 | `figures/fig_bounded.pdf` | matplotlib | `results/fixed_attacks_v2/{clean,noise,lowslow}.json` |
| 7 | `figures/fig_signflip.pdf` | matplotlib | `results/PAPER_RESULTS.md` §5 (sign flip only) + clean seeds 1–3 |
| 8 | `figures/fig_sketch_scale.pdf` | matplotlib | `results/followup/sketch_distortion_and_scale.json` |
| 9 | `figures/fig_gi_realistic_crop.png` | raster from Kaggle run | `results/followup/fig_gi_realistic.png`, cropped; row labels in LaTeX |
| 10 | `figures/fig_cost_ladder.pdf` | matplotlib | `results/followup/ladder_*.json` |

Dropped: the four-attack baseline grid figure (three of its attacks are invalid);
H(T) curve (one formula, given in the text).

## Tables
| Tab. | File | Source |
|---|---|---|
| 1 | `tables/tab_positioning.tex` | `paper/related_work.md` §2.2 |
| 2 | `tables/tab_notation.tex` | construction, config |
| 3 | `tables/tab_attacks.tex` | attack suite, test files |
| 4 | `tables/tab_accuracy.tex` | PAPER_RESULTS §1 |
| 5 | `tables/tab_finalcheck.tex` | `results/final_check/final_protocol_check.json` |
| 6 | `tables/tab_bounded.tex` | `results/fixed_attacks_v2/*.json` |
| 7 | `tables/tab_gi.tex` | final_protocol_check.json (recognition), PAPER_RESULTS §8 (SSIM) |
| 8 | `tables/tab_robust.tex` | FIX.md gap #1, `results/kaggle_logs/gap1_baseline_defenses.txt` |
| 9 | `tables/tab_ladder.tex` | PAPER_RESULTS §8, ladder JSONs |
| 10 | `tables/tab_micro.tex` | `results/proof_fixes/proof_fixes_demo.json` (part C, commit f71566e) |

## Algorithms
| Alg. | File | Code |
|---|---|---|
| 1 Setup | `algorithms/alg_setup.tex` | `crypto/dkg.py`, ring cell |
| 2 Client round | `algorithms/alg_client.tex` | `fl/client.py` |
| 3 Server round | `algorithms/alg_server.tex` | `fl/server.py`, `fl/round_loop.py` |
| 4 Calibration and opening | `algorithms/alg_open.tex` | `fl/evidence.py`, `fl/trace.py` |
