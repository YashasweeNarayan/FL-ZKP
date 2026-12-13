# Missing information — JANUS-FL manuscript (updated 2026-12-10)

Every item below appears in the PDF as a red bracketed placeholder, or is a decision the
authors must make before submission. Nothing in the manuscript was invented to fill these.

## Author and journal details [AUTHOR CONFIRMATION REQUIRED]
| Item | Where | Note |
|---|---|---|
| Target journal | not in the PDF | Springer Nature journal not chosen; its Instructions for Authors may change the reference style (now `sn-mathphys-num`), abstract length and Declarations. |
| Pranjal's surname, e-mail | title block | Given name only was provided. |
| A. K. Mohapatra's e-mail | title block | |
| Department, institution, city, country | affiliation | One shared affiliation assumed; split if the authors differ. |
| Is Md. Muawiyah Khalid an author, and in which position? | `main.tex` comment | Not shown in the PDF until confirmed. |
| Corresponding author | title block | Pranjal marked with `\author*` as a default only. |
| Acknowledgements, Funding, Competing interests, Author contribution | Declarations | |
| Repository URL, licence, archive DOI | Data / Code availability | The GitHub repo is currently `YashasweeNarayan/FL-ZKP`; decide whether it becomes public and under which name. |
| GPU model/platform of the headline runs | Section 6 | Logs of the seed 0–3 runs record CUDA but not the GPU model. |

## Experimental data [MISSING EXPERIMENTAL DATA]
| Item | Where | How to get it |
|---|---|---|
| Scale to 0.95 B_t with the corrected bound | Section 7.2, Table 6 | Run `RUN_NORM_ATTACK_V2_SCALE` (~2.5–3 h); its branch `results-fixed-norm-attack-scale-v2` is not on GitHub. Noise, low-and-slow and clean v2 runs are in. |
| Clean run with the corrected bound on FEMNIST (recommended) | Section 9 | New notebook needed (~2.5–3 h): checks that the tighter bound rejects no honest client on non-IID data. |
| Re-run of the final-protocol check on the final code (commit f71566e or later) | Section 6, Protocol version | Run `RUN_FINAL_PROTOCOL_CHECK` again (~2 h); replaces the placeholder and confirms the verdict-equivalence argument in practice. |
| Clean comparison on the final protocol (optional) | Section 7.2 | `RUN_FINAL_PROTOCOL_CHECK` with `RUN_CLEAN = True` (+1 h). |
| Per-image identification test for gradient inversion (optional) | Section 7.5 | Is each reconstruction closer to its own image than to other images of the same digit? Not built. |

## Citations [CITATION VERIFICATION REQUIRED]
| Item | Where |
|---|---|
| WhiteCloak's reported model sizes (code comments say 19K and 273K parameters) | Section 6, Models. The manuscript avoids stating the numbers until they are checked against the paper. |
| ACORN: does it report FL training or only aggregation benchmarks? | Table 1, footnote a |

## Security analysis — DONE 2026-12-10
Both [ADDITIONAL SECURITY ANALYSIS REQUIRED] items are closed: Lemmas 2 and 4 are proved in
full in Appendix A, after two code fixes (wraparound weights in {0,1} from SHAKE-256; both
scopes and bases in the ring-signature hash), merged at commit f71566e after the Kaggle demo
`RUN_PROOF_FIXES_DEMO` passed (81 protocol tests on real rbcl, cross-epoch linking at chance,
microbenchmarks; `results/proof_fixes/proof_fixes_demo.json`). The proofs are hand-written,
not machine-checked; a read by A. K. Mohapatra or a cryptographer before submission is still
advisable, but it is no longer a placeholder in the PDF.
