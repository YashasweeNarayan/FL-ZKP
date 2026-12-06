# Phase 3 — Manuscript Architecture and Artifact Inventory

Working title: **JANUS-FL: Anonymously Authenticated, Verifiably Bounded and Accountably Traceable Federated Learning** [AUTHOR CONFIRMATION REQUIRED]

> **2026-12-06:** destination changed to a Springer Nature journal (template `paper/sn-template/`, `sn-jnl.cls`, `sn-mathphys-num` reference style); the specific journal is [AUTHOR CONFIRMATION REQUIRED]. Section plan unchanged; back matter follows the template's Declarations list. Results for F9/T-overhead now come from the cost ladders (PAPER_RESULTS §8), not the gap-3 log.

Status keys: **A** evidence in repo · **B** drafted from repo, needs confirmation · **C** proposed new artifact built from existing data · **D** missing.

## Section plan

| § | Section | Content source | Status |
|---|---|---|---|
| — | Abstract, keywords | whole paper | A |
| 1 | Introduction (motivation, properties, challenges, contributions, roadmap) | ARCHITECTURE §1, §5.4, §6.1; inventory §2 | A/B |
| 2 | Related Work (secure aggregation; Byzantine-robust aggregation; ZK/verifiable input validation; anonymous & accountable authentication; traceability in FL) + comparison table | `paper/related_work.md` (draft text, table, contribution wording); citations in `paper/references.bib`, verified | **B** — drafted 2026-12-06, author review |
| 3 | Preliminaries, System Model, Problem Formulation (notation, primitives, entities, threat model A1–A5, definitions, design objectives) | ARCHITECTURE §2–3, crypto/ docstrings | A/B |
| 4 | JANUS-FL design (overview; dual-tag ring authentication; VRF sampling + dummies; masked commitment + digest; hidden-sketch norm proof V3; consistency proof V4 with the splice attack; verifiable aggregation V5/F7e; norm rule B_t; evidence accumulation + calibration; threshold opening + revocation + H(T); committee consent + resharing; complexity) | crypto/, fl/, FIX F7/F7e/F20 | A/B |
| 5 | Security analysis (correctness; confidentiality; anonymity; scoped linkability; input validity; non-frameability; verifiable opening; aggregation correctness; bounded false accusation; reconfiguration safety) — each labelled proof / informal / empirical | ARCHITECTURE §8 (statements only) | **D** for proofs; informal arguments B |
| 6 | Experimental setup | configs, logs, splits | A (hardware D) |
| 7 | Results (fidelity; input validation; traceability; robustness vs. robust aggregators; overhead) | results/ | A |
| 8 | Discussion | results + inventory §6 | A/B |
| 9 | Limitations and threats to validity | inventory §2, §6 | A |
| 10 | Conclusion | — | A |
| — | Declarations (funding, COI, contributions, data/code availability, ethics) | — | D (author input) |

## Figures

| # | Figure | Type | Source data | Status |
|---|---|---|---|---|
| F1 | System architecture: entities, trust boundaries, secret separation (server holds masked sums, committee holds identity shares) | TikZ vector | ARCHITECTURE §1.1, §2.1 | C |
| F2 | Per-round workflow, numbered stages (sample → train → mask/commit → sign/escrow → prove → verify V1–V5 → aggregate → evidence → opening) | TikZ flowchart | fl/round_loop.py order | C |
| F3 | Protocol sequence diagram (client, server, bulletin board, committee) | TikZ | ARCHITECTURE §4.1 adjusted to implementation | C |
| F4 | Splice / identity-laundering attack without V4 vs. with V4 | TikZ | ARCHITECTURE §5.4, A5 gate result | C |
| F5 | Traceability pipeline: evidence → θ → 7-of-10 partials → opening → revocation | TikZ | §6.1–6.2, trace.py | C |
| F6 | Accuracy vs. round, clean vs. attack7, 4 combos, mean ± std band over seeds 1–3 | matplotlib | checkpoint_results.json acc_curve | C |
| F7 | Baseline-attack grid heatmap (V3 verdict + first-flag round), 4 attacks × 3 fractions × 4 combos | matplotlib | PAPER_RESULTS §5 | C |
| F8 | Final accuracy under sign-flip vs. fraction, with clean reference | matplotlib | PAPER_RESULTS §5, §1 | C |
| F9 | Overhead: per-phase time breakdown (train/crypto, sketch+range proof, verify) and size comparison | matplotlib | gap3 log | C |
| F10 | Robust aggregators vs. attacks (final accuracy) | matplotlib | gap1 log | C |
| F11 | Residual anonymity H(T) vs. openings | matplotlib | H(T) formula + logged values | C |

## Tables

| # | Table | Source | Status |
|---|---|---|---|
| T1 | Notation | §3–4 | C |
| T2 | Functionality comparison with prior systems | verified literature | **D** (citations) |
| T3 | Primitives and instantiations (as implemented) | crypto/ | A |
| T4 | Threat model: adversary classes, capabilities, collusion bounds, mechanism | ARCHITECTURE §2.2, §10 | A |
| T5 | Datasets and splits | configs, splits.py | A |
| T6 | Models (layers, normalization, parameter counts) | models.py, logs | A |
| T7 | Hyperparameters and protocol parameters | config + run notebooks | A |
| T8 | Headline accuracy, mean ± std over seeds 1–3 (+ seed 0) | PAPER_RESULTS §1 | A |
| T9 | Attack7 security results across seeds | §2 | A |
| T10 | Live identity checks | §4 | A |
| T11 | Baseline-attack grid (full 48 cells) | §5 | A |
| T12 | A1 fraction grid | §6 | A |
| T13 | Isolated attack gates A1/A3/A4/A5/A7 | STATUS | A |
| T14 | Robust-aggregator comparison | gap1 log | A |
| T15 | Overhead vs. plain FedAvg | gap3 log | A |
| T16 | Analytical complexity per client / server / committee | construction | C (analytical, labelled) |
| T17 | Specification vs. implementation (supplementary) | inventory §2 | A |

## Algorithms (LaTeX `algorithm` + `algpseudocode`)

| # | Algorithm | Source |
|---|---|---|
| Alg. 1 | Setup: DKG, ring publication, parameters | crypto/dkg.py, notebooks ring cell |
| Alg. 2 | Client round (phase 1 and phase 2) | fl/client.py |
| Alg. 3 | Server verification and aggregation (V1–V5, k_min, F7e) | fl/server.py |
| Alg. 4 | Norm-threshold update B_t | fl/norm_rule.py |
| Alg. 5 | Evidence accumulation and calibration | fl/trace_wiring.py, fl/evidence.py |
| Alg. 6 | Threshold opening and revocation | fl/trace.py |
| Alg. 7 | Committee reconfiguration (consent + resharing) | crypto/committee.py, reshare.py |

## Build plan once the gate is passed

1. Verify and assemble `references.bib` (web search for each entry; DOI checked).
2. Write sections 3 → 4 → 6 → 7 (evidence-heavy first), then 5, 8, 9, 2, 1, abstract, 10.
3. Generate F6–F11 from `results/` with `scripts/generate_graphs.py`; draw F1–F5 in TikZ.
4. Compile with `latexmk`; render pages to images and inspect every figure and table.
5. Write the supervisor review report.
