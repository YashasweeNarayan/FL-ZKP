# Technical review — as a reviewer would read it (updated 2026-12-10)

Severity: HIGH = could lead to rejection as it stands; MED = a reviewer will ask; LOW = polish.

## HIGH
1. **RESOLVED except one run — attacks within the bound.** With the corrected bound
   (real root-set bootstrap, sampled-only update, sketch slack; FIX.md 2026-12-08), 10 of 50
   attackers adding noise of norm 0.5 B_t (10 rounds) or scaling to 0.3 B_t (25 rounds) were
   accepted when sampled (29 and 68 submissions) and left accuracy unchanged (0.9802 and 0.9834
   vs 0.9792 clean); V6 rejected every unsampled attacker; no honest client was rejected in 45
   rounds. Still missing: scale to 0.95 B_t with the corrected bound (`RUN_NORM_ATTACK_V2_SCALE`,
   branch `results-fixed-norm-attack-scale-v2` not on GitHub). **Consequence for the claims:**
   no attacker that passed V3 was ever flagged; the evidence trigger only ever fired on
   submissions V3 had rejected. The paper now says this plainly (Sections 7.3, 8, 9).
2. **RESOLVED — calibration norms.** B_0 and theta now come from ten updates the server trains
   on 950-image draws of its own 5,001 images. (EXCH) is plausible for IID MNIST but not
   established, and was not tested on FEMNIST. The headline runs, the final-protocol check, the
   mixnet and ladder runs used the earlier bound (synthetic B_0 ~ 736 float-norm units, shrinking
   0.7x per round); Section 6 says which runs used which, and argues that a tighter bound only
   rejects more.
3. **RESOLVED — Lemmas 2 and 4.** Full proofs in Appendix A (2026-12-10). Writing them exposed
   two gaps, both fixed in code: +-1 wraparound weights admitted half-integral coordinates
   (four coordinates (L+1)/2 pass every test with v = 1), and LCG weights broke the uniformity
   the counting argument needs; the ring-signature hash omitted the scopes. Lemma 2 is now the
   AOS construction over a three-base Chaum-Pedersen relation with knowledge, unforgeability,
   non-slanderability, linkability and an epoch-linkable anonymity game (BKM style, bound
   2 n q_Hp Adv_DDH, by random self-reduction). Earlier runs used the old code; Section 6 gives
   the verdict-equivalence argument (Cauchy-Schwarz: any sketch with v <= v_max passes every
   test under either weights, largest logged bound ~1,870 float units vs limit ~5,940), and the
   final-protocol check is to be re-run. Still hand proofs, not machine-checked.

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

## Corrected bound not yet run on FEMNIST or small_resnet (MED)
Only tiny_cnn + MNIST was run with the corrected bound. On non-IID FEMNIST the server's
writers differ from the clients', so honest norms may spread more than the root-set norms;
a clean FEMNIST run with the corrected bound would show whether honest clients are rejected.

## Numbers check
A script extracted every decimal number in the manuscript (190) and looked each up in
`results/PAPER_RESULTS.md`, `FIX.md`, `paper/security_analysis.md` and every results JSON.
All were found except ten, each accounted for: 0.0065 = 0.9842 − 0.9777 (derived);
0.365/0.613/0.857 are figure-label positions; 11.95, 63.0, 73.8 and 97.66 are percentages of
JSON values; 2.00 GHz and Python 3.13 come from the hardware strings. B_t ~1.55 / 0.62 / 0.44 (float-norm units) is derived from the `v` of V6-rejected unsampled attackers in the v2 runs: sqrt(v/(m delta))/2^16 divided by 0.5 (noise) or 0.3 (low-and-slow); both runs give the same values.
