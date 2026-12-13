# Revision summary (journal-adapt, Phase 2) — 2026-12-07

The manuscript was written from the repository's sources under the confirmed writing skill
(`paper/style/dynamic_writing_skill.md`, Springer version). This file records where the
rules shaped the text, the conflicts resolved, and the rule candidates found.

## What changed against the plan (`manuscript_architecture.md`)
| Plan | Manuscript | Reason |
|---|---|---|
| F7 baseline-attack heatmap, F8 sign-flip figure | one sign-flip figure (Fig. 6) | three of four grid attacks withdrawn (unit bug, FIX.md 2026-12-07) |
| F9 overhead from gap-3 log (33.3×) | cost ladder (Fig. 9, Table 8) | 33.3× superseded by the final-protocol ladders |
| F10 robust aggregators as figure | Table 7 | 15 numbers read better as a table |
| F11 H(T) curve | one sentence | single formula |
| Theorems 6 and 7 separate | merged as Theorem 6 (soundness + non-frameability) | shared proof |
| Algorithms 4 (B_t) and 7 (reconfiguration) | prose in Sections 4.7 and 4.9 | short procedures |
| GI "aggregate at or below chance" | "aggregate leaks class shape" | recognition metric from the final-protocol check |

## Conflicts resolved
| Conflict | Winner | Note |
|---|---|---|
| IEEE corpus patterns vs Springer template | Springer template (P2b) | front matter, Declarations, theorem styles |
| Corpus papers claim priority | no priority claims (P4) | contribution wording from related_work.md §2.3 |
| Corpus papers omit limitations / notation | user requirements (P4) | Sections 9, Table 2 |
| Notation `t` for round and threshold | round `t`, threshold `t_c` | clash in security_analysis.md resolved in the paper |
| Adversary classes A1–A5 vs attack IDs A1–A7 | attacks keep A-IDs; adversaries described by role | avoids two meanings of "A1" |

## Rule candidates
| Section | Paragraph | Rule candidate | Target | Evidence |
|---|---|---|---|---|
| results | 7.2 grid | Before reporting an attack that is defined relative to a bound, check the units of the bound against the units the attack manipulates. | general | single (found a real bug) |
| results | 7.5 | Report a recognisability metric next to best-match SSIM for reconstruction attacks; SSIM against a chance baseline can miss class-level leakage. | general | single |
| security | all | Label every security statement with its evidence level (proof, sketch, test, run). | journal + general | pattern |
| setup | protocol version | When results come from different protocol versions, state which result used which, and give a consistency run. | general | single |
| figures | all | Draw figures at the template's exact text width and check the smallest text at that width. | general | pattern |

## Revision 2 (2026-12-10): corrected norm bound
| Change | Where |
|---|---|
| Bound bootstrapped from real server-side updates, updated from sampled submissions only, widened by sketch slack | Section 4.7, Algorithms 1 and 3 |
| Which runs used which bound; monotonicity argument | Section 6, Protocol version |
| Results for attackers within the bound (noise, low-and-slow) and a clean run | Section 7.2, Table 6, Fig. 6 |
| Bounded attackers never flagged: evidence trigger only fired on V3-rejected submissions | Sections 7.3, 8, 9, abstract, conclusion |
| Theorem 8 evidence note: calibration on real norms | Section 5 |

Rule candidate: before trusting a defence's result, check the defence's own parameter (here the bound) against the honest data it is meant to fit. Evidence: single (found two bugs).


## 2026-12-10 — proofs of Lemmas 2 and 4
- Section 5: Lemma 2 restated as (i) knowledge, (ii) unforgeability and non-slanderability,
  (iii) linkability, (iv) Anon-EL anonymity; Lemma 4 restated for {0,1} weights with the exact
  conditions 2^b < L/4, m 2^(2b) < L/2. "Expert check" labels and both
  [ADDITIONAL SECURITY ANALYSIS REQUIRED] placeholders removed. Theorem 2 (anonymity) now covers
  every round of a challenge epoch, bound 2 n q_Hp Adv_DDH.
- Appendix A: full proofs; why {0,1} and not +-1 (half-integral attack), why the scopes are hashed.
- Section 3: the ring signature is described as AOS over three-base Chaum-Pedersen, not as CLSAG.
- Section 4: weights in {0,1}^m from SHAKE-256; batch-verification sentence uses final-code numbers.
- Section 6: protocol-version paragraph extended with the two last changes and the
  verdict-equivalence argument; one new placeholder (re-run of the final-protocol check).
- Table 10 and Section 7.7: all microbenchmarks from the demo run on commit f71566e.
  Unchanged primitives came out 8-21% slower than in the earlier session (host variance,
  stated in the caption); the 28.9 s unbatched wraparound figure was dropped because it
  predates a separate speed-up of +-1 point additions.
- References added (verified): Abe-Ohkubo-Suzuki 2002, Bellare-Neven 2006, Bender-Katz-Morselli 2009.
