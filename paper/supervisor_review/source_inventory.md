# Phase 1 — Research Material Inventory (JANUS-FL)

Prepared 2026-12-05 from the `fl-zkp` repository (commit after `c02245b`),
the committed results under `results/`, and the raw Kaggle logs. Every row
below was checked against the file named in it, not inferred from file
names. This inventory decides WHAT the manuscript may say.

Legend for the manuscript-use column:
- **A** = fully supported by evidence in the repo; usable as a claim.
- **B** = present in the repo but needs author/supervisor confirmation before it becomes a claim.
- **D** = missing; needs new work or author input.
- **E** = scientific concern needing a supervisor decision.

---

## 1. Source materials found

| Source | What it actually contains | Use |
|---|---|---|
| `ARCHITECTURE.md` (591 lines, rev. 3) | Full design specification: entities, threat model A1–A5, round protocol V1–V5, relations R_auth/R_norm/R_share/R_cons/R_vrf, traceability §6.1–6.5, novelty map N1–N11, gap table, theorem list T1–T12, attack suite A1–A7. **It is a specification, not a description of the shipped code** — see §2. | B |
| `STATUS.md` (315 lines) | Per-module test ledger + 59 dated items recording what was built, run, and fixed. | A (for "what was run") |
| `FIX.md` (≈4,400 lines) | Every bug found and fixed (F1–F20+, numbered items), including design changes (e.g. F7 hidden-sketch norm proof, F19 DP disabled, F20 aggregation denominator). Source for an honest "implementation lessons" paragraph. | A |
| `REVIEW.md`, `LEFT.md`, `ROADMAP.md` | Adversarial design review (D1–D3, R1–R14), residual limitations, original schedule. | B |
| `crypto/` (13 modules) | Ristretto255 group, Pedersen, Σ-protocol toolkit (`schnorr_nizk`), bit-decomposition range proof, hidden-sketch norm proof (`norm_proof`), CLSAG-style dual-tag ring signature, threshold ElGamal, Pedersen DKG, committee consent rule, proactive resharing, ECVRF, double-masking secure aggregation, onion mixnet, JL sketch, randomized-linear vector digest, DP (disabled). | A (as implemented) |
| `fl/` | Client steps 0–10, server V1–V5 + k_min + F7e aggregate-sketch check, round loop, norm rule (median + 3·1.4826·MAD, EMA 0.3), evidence accumulator + conformal calibration, traceability wiring, opening protocol, residual-anonymity H(T), GroupNorm models. | A |
| `attacks/`, `fl/attacks/`, `baselines/` | A1 scaling, A3 Sybil, A4 replay/free-ride, A5 splice, A7 collusion; baseline norm attacks (sign-flip, Gaussian noise, scale-to-threshold, low-and-slow); robust aggregators (mean, coordinate median, trimmed mean, Krum, Multi-Krum). | A |
| `tests/` (39 files) | 194 pass on default backend; 86 heavy crypto tests pass on the test-only pure-Python group backend; + identity-check and checkpoint-integrity tests. | A |
| `circuits/*.circom` | PLONK circuits for R_cons / R_share. **Explicitly STUB / specification only; never compiled or run** (STATUS.md). | E — must not be described as implemented |
| `results/checkpoint_results.json` | 87 runs extracted from GitHub checkpoint branches (per-round history, V3, flags, accuracy curves). | A |
| `results/PAPER_RESULTS.md` | Consolidated tables: headline accuracy (seeds 1–3, seed 0), attack7 security, clean false positives, live identity checks, 48-cell baseline-attack grid, A1 fraction grid, log-only results. | A |
| `results/identity/*.json` | Live opening records: 28 openings across 4 combos, 28/28 real attackers. | A |
| `results/kaggle_logs/` | Raw logs: 4 grid cells whose checkpoints were never pushed, gap #1 baseline-defenses comparison, gap #3 overhead comparison. | A |
| `configs/mvp_3day.yaml` | Parameters. **Note:** says `rounds_per_run: 45`, `n_seeds: 1`; the reported runs actually used **20 rounds** and **seeds 0–3**. The manuscript must report what was run, not the config defaults. | A (with correction) |
| Existing manuscript / bibliography | **None in the repo.** No `.tex`, `.bib`, or draft text. Literature appears only as names inside ARCHITECTURE.md / docstrings (RoFL, Bonawitz SecAgg, CLSAG, Bulletproofs, PLONK, Herzberg PSS, Pedersen DKG, ECVRF, WhiteCloak, PQS-BFL, Veri-CS-FL, ZKP-FedEval, CryptoFair-FL, a ZK-FL survey, FedAvg, Krum, trimmed mean). | D — every citation needs verification |
| ICIST 2026 conference paper (accepted, Springer LNNS) | Prior related work by the author: "A Traceable and Anonymously Authenticated Framework for Byzantine-Robust Federated Learning". **Not in the repo.** | E — overlap/extension disclosure decision |

---

## 2. Specification vs. implementation (the most important table)

The manuscript must describe the system that was built and measured.
Where the code differs from ARCHITECTURE.md, the code wins and the
difference is stated.

| Component | ARCHITECTURE.md says | Implemented and measured | Manuscript treatment |
|---|---|---|---|
| Range / norm proof (V3) | Bulletproofs, O(log n) | Σ-protocol bit-decomposition range proofs (O(n)) + per-coordinate Pedersen commitments to the m=8192 JL sketch with square proofs; reveals one public scalar v = ⟨y,y⟩ (the sketch's squared norm) plus wraparound bindings (FIX F7). | Describe as implemented. State that Bulletproofs/IPA is a drop-in efficiency upgrade, not used. State that the sketch's squared norm is public. |
| V3 bound tightness | `‖q‖ ≤ B_t` | n_bits sizing makes the enforced cap ≈ 4·B_t (STATUS server row). | **E** — state the actual cap or fix before submission. |
| Cross-component consistency R_cons (V4) | PLONK circuit binding sk across tag, pseudonym, escrow, commitment, ring membership, VRF, sampling disjunction | Σ-protocol AND-proof that one sk underlies pk, round tag, epoch pseudonym and VRF point; escrow bound at trace time; **sampling disjunction (b=0 ⇒ q=ν) not enforced** (r_cons.py docstring). PLONK circuits are stubs. | Describe as implemented; the disjunction gap is a stated limitation. |
| Update commitment | Pedersen vector commitment | Single Pedersen commitment to a randomized linear digest of the masked vector (Schwartz–Zippel), plus F7e aggregate-sketch check. | Describe as implemented, with the soundness argument as informal. |
| Anonymous channel | 3-hop onion cascade in the round | `crypto/mixnet.py` implemented and unit-tested (3-hop round trip). **Not confirmed to run inside the training round loop** (no call in `fl/round_loop.py`). | **B/E** — present as a tested component, not as part of the measured pipeline, unless the author confirms otherwise. |
| Fixed windows, padding, dummy traffic | Constructed | Dummy submissions (q=0) for unsampled clients are in the loop; timing windows are a simulation hook only. | State what runs. |
| VRF self-sampling | p = 0.25, k_min = 8 | Implemented in client; k_min gate in server. | A |
| Distributed DP | (ε, δ) reported | **Disabled** (σ = 0, FIX F19): no σ gave both usable accuracy and a meaningful ε. | Aggregate-leakage is out of scope; say so plainly. |
| Evidence score | w1·cos + w2·‖q‖/B_t + w3·loss | **Norm-only** in the live pipeline (`norm_only_evidence`; cos and loss terms need cleartext updates). | Describe norm-only; explains sign-flip blindness. |
| Committee rotation (PSS) | Per-epoch resharing | Implemented and unit-tested (PK_trace invariant, consent rule); not exercised in training runs (runs are < 1 epoch). | Tested component, not a measured runtime feature. |
| Backbones | ResNet-50 / EfficientNet-B0 / MobileNetV2 | **tiny_cnn** (20,586 params MNIST; 102,174 FEMNIST) and **small_resnet** (263,290 MNIST; 269,166 FEMNIST), GroupNorm, from scratch. | Report the real models. N7's claim must be dropped. |
| Rounds / seeds | 120–150 rounds | 20 rounds; seeds 0–3 (headline mean ± std over seeds 1–3). | A |
| Security theorems T1–T12 | "to prove" | **No proofs exist in the repo.** | **D** — see §5. |

---

## 3. Experimental results available (all traceable)

| Result | Evidence | Status |
|---|---|---|
| Headline accuracy, 4 combos × clean/attack7, mean ± std over seeds 1–3 (+ seed 0) | `results/PAPER_RESULTS.md` §1; 24 seed branches | A |
| Attack7 (7/50 malicious): V3 PASS + flagged round 0, all 16 runs | §2 | A |
| Clean runs: 0/16 with any flagged client | §3 | A |
| Live identity check: 28/28 openings name a real attacker, all 4 combos | §4, `results/identity/` | A (caveat: from resumed sessions, see §6) |
| Baseline-attack grid, 48 cells (sign-flip / noise / scale-to-threshold / low-and-slow × 10/20/30% × 4 combos) | §5 (44 checkpoints + 4 log-only) | A |
| A1 scaling fraction grid (tiny_cnn+MNIST, 5 rounds) | §6 | A |
| Isolated attack gates A1/A3/A4/A5/A7: 8/8 caught; A3, A4-replay also in a real round | STATUS.md (Gate, items 16, 37) | A |
| Baseline robust aggregation comparison (mean, coord-median, trimmed mean, Krum, Multi-Krum × none/sign-flip/Gaussian, 15 rounds) | FIX.md + `kaggle_logs/gap1_baseline_defenses.txt` | A |
| Overhead vs. plain FedAvg: 33.3× time (824.24 s vs 24.77 s/round), 23.9× communication (3,937,714 vs 164,849 B) | `kaggle_logs/gap3_overhead_comparison.txt` | A (tiny_cnn+MNIST only, 3 rounds) |
| Sketch GPU timing: 31.49 s at d = 23.5M (T4) | STATUS.md TODO #3 | A (micro-benchmark) |
| Per-round accuracy curves (convergence) | `checkpoint_results.json` `acc_curve` | A |
| Per-phase timing (phase 1 / phase 2 / verify) | overhead log | A (one config) |
| Residual anonymity H(T) after openings | logs (e.g. 5.615 bits after first opening) | A |

---

## 4. Missing evidence (D)

1. **Formal security analysis.** No proofs for T1–T12. Without them the paper can only give informal arguments. → `[ADDITIONAL SECURITY ANALYSIS REQUIRED]`
2. **Verified bibliography.** No `.bib` exists; every reference must be located and checked. → `[CITATION VERIFICATION REQUIRED]`
3. **Hardware description.** Logs show CUDA available on Kaggle but not the GPU model; CPU/RAM unknown. → `[AUTHOR CONFIRMATION REQUIRED]`
4. **Overhead on small_resnet / FEMNIST.** Measured only for tiny_cnn+MNIST.
5. **Proof sizes / per-primitive microbenchmarks** (ring sign/verify, range proof, R_cons, opening) — not tabulated as a dedicated benchmark. Some may be derivable from logs; otherwise `[MISSING EXPERIMENTAL DATA]`.
6. **Comparison against other privacy-preserving / accountable FL systems** on the same metrics — not run; the related-work comparison must be qualitative.
7. **Label-flipping (A2) and gradient-inversion (A6)** — deferred in the config; not run.
8. **Anonymity–accountability frontier (epoch-length sweep, F7 figure)** — not run.
9. **Sketch dimension ablation (m)** — not run.
10. Author names, affiliations, funding, data/code availability statements.

---

## 5. Supervisor decisions needed (E)

1. **Target journal.** Not selected. The two references are IEEE TDSC and IEEE TIFS; the IEEE two-column template (`IEEEtran.cls`) is **not installed** in this environment and cannot be downloaded (no network). Draft would be prepared in a two-column `article` layout that mirrors IEEEtran and can be moved into the official template later.
2. **Relation to the ICIST 2026 paper.** Must the journal version declare it as an extension, and what is new relative to it? Earlier instruction: conference work must not be presented as novelty of this paper.
3. **Sign-flip limitation.** Kept as a stated limitation (decision 2026-12-02); the paper's traceability claim must be scoped to norm-violating behaviour.
4. **Novelty claims.** ARCHITECTURE.md's N1–N11 include claims that no longer match the implementation (N4 Bulletproofs, N7 large backbones, N9 constructed channel in the measured pipeline, DP). Each "first" claim must be re-scoped and literature-checked.
5. **The ≈4·B_t V3 cap** — report as is, or fix and re-measure.
6. **Mixnet in the evaluation** — confirm whether to present it as an evaluated component.
7. **Formal proofs** — who writes them, and which theorems the paper will claim.

---

## 6. Known caveats that must appear in the paper

- Identity checks come from sessions that resumed from a checkpoint; resuming regenerates client keys, so attackers are re-flagged and re-opened. Correctness of each opening is unaffected; "exclusion persists for the rest of the run" holds only within a session.
- Seed 0 seeded only the data split; seeds 1–3 seed data split, model init and batch order. Headline = seeds 1–3.
- small_resnet+FEMNIST has large run-to-run variance (clean: 0.5577 seed 0 vs 0.6540–0.6918 seeds 1–3).
- Sign-flip evades V3 and traceability at every fraction; harm ≤ 0.6 pp on MNIST, up to ~5 pp on tiny_cnn+FEMNIST.
- Four tiny_cnn+FEMNIST grid cells exist only as logs (checkpoint push failed).
- Kaggle sessions interrupted mid-round caused a checkpoint bug (fixed 2026-12-04; 3 runs repaired and re-completed).
