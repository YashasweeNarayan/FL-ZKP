# Missing information — JANUS-FL manuscript (2026-12-07)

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
| Attacks near the bound: noise (norm 0.5 B), scale to 0.95 B, low-and-slow 0.3 B | Section 7.2 | Run `RUN_NORM_ATTACK_FIXED_SCALE` (~2.5–3 h), `_NOISE` (~2.5–3 h), `_LOWSLOW` (25 rounds, ~6–7 h). The earlier grid cells for these three attacks are invalid (bound in the wrong units, FIX.md 2026-12-07). |
| Clean comparison on the final protocol (optional) | Section 7.2 | `RUN_FINAL_PROTOCOL_CHECK` with `RUN_CLEAN = True` (+1 h). |
| Per-image identification test for gradient inversion (optional) | Section 7.5 | Is each reconstruction closer to its own image than to other images of the same digit? Not built. |

## Citations [CITATION VERIFICATION REQUIRED]
| Item | Where |
|---|---|
| WhiteCloak's reported model sizes (code comments say 19K and 273K parameters) | Section 6, Models. The manuscript avoids stating the numbers until they are checked against the paper. |
| ACORN: does it report FL training or only aggregation benchmarks? | Table 1, footnote a |

## Security analysis [ADDITIONAL SECURITY ANALYSIS REQUIRED]
| Item | Where |
|---|---|
| Expert review of the two-scope ring signature (Lemma 2), incl. non-slanderability in the CLSAG model | Section 5 |
| Formal treatment of half-integral residues in the wraparound argument (Lemma 4 edge case) | Appendix A |
