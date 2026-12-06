# Technical review — as a reviewer would read it (2026-12-07)

Severity: HIGH = could lead to rejection as it stands; MED = a reviewer will ask; LOW = polish.

## HIGH
1. **No attack near the bound has been evaluated yet.** The only attacks in real training are
   model replacement (rejected by V3, far above the bound) and sign flip (accepted, never
   flagged). The three attacks meant to probe the bound were run with the bound in the wrong
   units and are withdrawn (FIX.md 2026-12-07). Without the corrected runs, the evidence
   trigger (contribution 2) has no result in which it detects something V3 did not already
   reject. *Action:* run the three `RUN_NORM_ATTACK_FIXED_*` notebooks; report whatever they
   show, including "scale-to-bound passes V3 and is never flagged" if that is the outcome.
2. **Calibration uses synthetic norms.** θ and the round-0 bound come from ten synthetic
   updates, not from server-held data, so Theorem 8's assumption (EXCH) is not met by
   construction. The paper says so (Sections 5, 6, 9). A reviewer may still ask for
   calibration on the 5,000-image server set, which exists in the data split. *Action
   (optional):* compute calibration norms from real server-set updates.
3. **Proofs are sketches; two items need an expert.** Lemma 2 (two-scope LSAG) and the Lemma 4
   edge case. Stated in Section 5; a security venue will want full proofs in a supplement.

## MED
4. **Headline runs predate four crypto changes.** Mitigated by the four-round final-protocol
   run (Table 5: all checks pass). Rerunning all 32 headline runs on the final protocol would
   cost ~5 h per 20-round run at the measured 890 s/round; not proposed.
5. **Cost.** 14.9–40.2× full-participation FedAvg on one machine; the norm proof is ~90%.
   Reviewers will compare with RoFL/ACORN; we give no head-to-head numbers (different
   statements, different settings). Per-client latency (9–10 s) and server time (291–333 s)
   are the deployment-relevant numbers and are reported.
6. **Aggregate leakage.** The recognition metric shows the 12-client aggregate yields class
   shapes (63% recognised). Correctly framed as outside the threat model with DP off, but a
   reviewer may ask for a DP run.
7. **Single runs.** Fraction grid, sign-flip grid, robust-aggregator table and final-protocol
   check have n = 1 per cell. Stated in Section 9.
8. **Identity-check sessions.** For seed 3, one session per attack run recorded the openings
   and the other recorded none. The reason (which session crossed θ after a resume) is not
   explained in the logs; the appendix reports it as observed.
9. **Revocation does not reconfigure the signing ring** in the runs; stated in Section 9.

## LOW
10. Two torch-less tests in `tests/test_cheater_delta_transform.py` fail when torch is
    installed (they expect a "torch not installed" error); harmless, but worth fixing.
11. Config says `n_permutations: 3000` but the round loop uses its default 2000; the paper
    reports 2000 (what ran). Align the config.
12. PAPER_RESULTS §8 quotes m = 16384 max|r−1| as 0.019–0.037 (per checkpoint); the paper
    uses 0.026–0.037 (larger of the two checkpoints per configuration, as in Figure 7).
13. The GI reconstruction figure is the Kaggle raster (reconstructions not stored as data);
    only its title and row labels were replaced. Store reconstructions in a future run so the
    figure can be redrawn.

## Numbers check
A script extracted every decimal number in the manuscript (190) and looked each up in
`results/PAPER_RESULTS.md`, `FIX.md`, `paper/security_analysis.md` and every results JSON.
All were found except ten, each accounted for: 0.0065 = 0.9842 − 0.9777 (derived);
0.365/0.613/0.857 are figure-label positions; 11.95, 63.0, 73.8 and 97.66 are percentages of
JSON values; 2.00 GHz and Python 3.13 come from the hardware strings.
