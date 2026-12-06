# Dynamic Writing Skill: JANUS-FL manuscript — Springer Nature journal article (sn-jnl template, December 2024 package)
Generated: 2026-12-05 · Revised: 2026-12-06 (destination changed from IEEE Transactions to Springer Nature by the author; results and positioning updated)
Primary corpus papers analyzed: 1 (tdsc_001, IEEE TDSC 2025)
Secondary corpus papers analyzed: 1 (tifs_001, IEEE TIFS 2020)
User/lab exemplars analyzed: 0
Static base skill: custom — the user's master command (PART 3 accuracy rules, PART 8 math rules, PART 10 writing quality, PART 11 supervisor mode). No bundled `base_rules/` file was supplied with the skill.

## PRIORITY RULES (Non-Negotiable)

### Priority 1 — HARD PRESERVE
Never modify:
- All \cite{} commands and citation keys
- All LaTeX math environments
- All variable names and mathematical notation
- All numerical results and quantitative claims (every number must trace to `results/PAPER_RESULTS.md`, `results/checkpoint_results.json`, `results/identity/`, or `results/kaggle_logs/`)
- All footnote content
- All figure/table references (\ref{}, \label{})
- All model names, dataset names, proper nouns (JANUS-FL, tiny_cnn, small_resnet, MNIST, FEMNIST, CLSAG, ristretto255, …)
- Added for this manuscript: the system as implemented (`source_inventory.md` §2) overrides ARCHITECTURE.md wherever they differ.

### Priority 2 — TARGET JOURNAL PATTERNS (from tdsc_001)
1. Abstract: one paragraph, ≈180–220 words, present tense: paradigm → risk → required properties → "we present JANUS-FL" + one-line identity → main mechanisms → evaluation sentence.
2. Introduction sequence: paradigm (1 para) → threat and the named properties, each defined in 1–2 sentences → prior work grouped by mechanism, each group ending with its limitation → explicit gap sentence → solution overview with a pointer to an overview figure → named technical challenges as a short list, each answered in one paragraph with a section pointer → contributions → roadmap.
3. Contributions: titled subsection, 3–4 bullets, each = what was designed + what it achieves.
4. Roadmap: titled subsection, section-by-section.
5. Problem formulation: numbered Definitions for each required property; threat model = adversary goal → bulleted capabilities → named attacks as run-in headings; design objectives as named bullets that are reused verbatim as evaluation subsection headings.
6. Method: overview subsection with a numbered-stage workflow figure and a main-procedure algorithm; one subsection per challenge, opening with the observation that motivates the mechanism.
7. Implementation: framework as a tuple of named algorithms; one pseudocode block per algorithm with Input/Output headers and numbered lines.
8. Evaluation: settings subsection with run-in headings (datasets and models, FL settings, protocol parameters, metrics); then one subsection per objective; IID and non-IID treated in parallel; attacks in threat-model order; any new metric introduced as a formal Definition.
9. Interpretation sits next to each result (result → reason → implication).

### Priority 2b — SPRINGER NATURE TEMPLATE (official package, overrides P2 on format)
Source: `sn-article.tex` / `sn-jnl.cls` in the author-supplied package. The specific target journal is not yet chosen [AUTHOR CONFIRMATION REQUIRED]; its Instructions for Authors will override these defaults.
1. Class: `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}` — Math and Physical Sciences numbered reference style (bibliography style `sn-mathphys-num.bst`, shipped in the package). Switch to the style the chosen journal names.
2. Front matter: `\title[short]{...}`; authors with `\fnm{}` / `\sur{}` / `\email{}`, corresponding author with `\author*`; affiliations with `\affil` + `\orgdiv` / `\orgname` / `\orgaddress`; author names and affiliations stay placeholders [AUTHOR CONFIRMATION REQUIRED].
3. Abstract: unstructured, one paragraph, no citations, no equations, no subheadings; the template's guide is about 200 words — aim for 200, never above 250.
4. `\keywords{}`: 4–6 terms.
5. Sections: numbered `\section`; theorem-like environments through the template's `\theoremstyle{thmstyleone/two/three}` (Theorem, Lemma, Definition, Remark); proofs with `\begin{proof}`.
6. Algorithms: `algorithm` + `algpseudocode` (already loaded by the template).
7. Figures: separate files (PDF for vector art, PNG ≥ 300 dpi for raster), `\includegraphics`, caption below; tables with `booktabs`, caption above.
8. Back matter: `\backmatter`, then `\bmhead{Acknowledgements}`, then `\section*{Declarations}` with every heading the template lists — Funding; Competing interests; Ethics approval and consent to participate; Consent for publication; Data availability; Materials availability; Code availability; Author contribution — writing "Not applicable" where a heading does not apply; appendices in `\begin{appendices}`.
9. Supplementary information may hold long proofs and extra tables; the main text keeps theorem statements and proof sketches.

### Priority 3 — SECONDARY CORPUS FOLLOW (from tifs_001)
1. System architecture: entities as bulleted role definitions next to an architecture figure.
2. Threat model states trust per entity, allowed collusions, and what the adversary may forge.
3. Preliminaries: one subsection per primitive actually used — informal definition, interface functions (name, inputs, outputs), properties as a numbered list.
4. Before the full protocol, motivate ingredients incrementally (simpler construction → its failure → the fix). Use this for R_cons (splice attack → binding).
5. Protocol as numbered rounds/phases in a full-width figure or algorithm, per entity.
6. Security analysis ordered: correctness → properties by collusion level; each item labelled with its evidence level.
7. Cost evaluation: client then server; computation then communication; verification share vs. total.
8. Functionality comparison table (checkmarks) against named systems — only with verified citations.

### Priority 4 — STATIC BASE (user's master command)
1. Never fabricate results, citations, DOIs, proofs, guarantees, complexity results, or statistics; missing items get a labelled placeholder: [MISSING EXPERIMENTAL DATA], [AUTHOR CONFIRMATION REQUIRED], [CITATION VERIFICATION REQUIRED], [ADDITIONAL SECURITY ANALYSIS REQUIRED], [FIGURE DATA REQUIRED].
2. Distinguish formal proofs, informal arguments and experimental observations everywhere a security property is stated.
3. Define every symbol at first use; number important equations; keep notation consistent with the notation table.
4. No unsupported "first" or novelty claims; positioning statements must be literature-checked.
5. Separate Discussion, and Limitations and Threats to Validity sections.
6. Report mean ± std over seeds 1–3 for headline accuracy.
7. Do not cite FedTracker or VerifyNet merely because they were style references.

### Priority 5 — ALWAYS REMOVE
Remove regardless of other rules:
- "This paper explores..." / "In this study, we aim to..."
- "It is worth noting that..." / "It should be noted that..."
- "Furthermore," / "Moreover," / "Additionally," used as empty transitions
- "contributes to the growing literature on..."
- "Future research should explore..."
- "Taken together, these findings suggest..."
- "Our results highlight the importance of..."

## SECTION-SPECIFIC GUIDANCE

### Abstract
Present tense, one paragraph, about 200 words (Springer guide; hard cap 250). Name the four properties (anonymous authentication, update confidentiality, verifiable input validation, accountable traceability) and the single malicious server. Allow at most two headline quantities, both traceable to `results/PAPER_RESULTS.md` (e.g. accuracy within seed variance of plain FedAvg; correct identification of every injected attacker with no clean-run openings).
Do not: claim "first"; mention DP as active; quote the superseded 33.3x overhead; state security as proven without the qualifier that the theorems are proof sketches reducing to standard assumptions.

### Introduction
Sequence per P2.2. The two named challenges for this paper: (i) anonymity and accountability pull in opposite directions (identity hidden at submission, recoverable for misbehaviour without letting anyone open at will); (ii) checking an update's validity without seeing it, at model scale.
Contributions: use `paper/related_work.md` §2.3 wording (no "first").
Do not: list results; restate ARCHITECTURE.md's novelty map; claim properties that are not implemented (DP, Bulletproofs, PLONK). The mixnet IS in the round loop (anon_transport) and measured — describe it as a simulated cascade without network timing.

### Related Work (Section 2)
Thematic, run-in category headings: secure aggregation; Byzantine-robust aggregation; verifiable / ZK input validation in FL; anonymous and accountable authentication (ring/group signatures, accountable ring signatures, threshold opening); traceability in FL. Each category ends with what it does not provide. Close with a checkmark table only from verified sources.
Use `paper/related_work.md` §2.1 as the draft and §2.2 as the table; cite VeilFL only as concurrent work (one short paragraph, no experimental comparison); state the two trade-offs against it (epoch linking of honest submissions; rejected-author disclosure under pairwise masks) in the closing paragraph with their reasons, as drafted there. Contribution wording comes from §2.3.
Do not: cite unverified entries; manufacture gaps. Do not: compare experimentally against VeilFL; describe WhiteCloak or VeilFL as weaker than they are.

### Preliminaries / System Model / Problem Formulation (Section 3)
Notation table first. Primitives actually used: ristretto255 group, Pedersen commitments, Σ-protocols (AND/OR, Fiat–Shamir), linkable ring signature with dual-scope tags, threshold ElGamal with Chaum–Pedersen partials, Pedersen DKG / Feldman VSS, proactive resharing, ECVRF, double-masked secure aggregation, sparse JL sketch. Entities: clients, server, key-holder committee, admin, bulletin board (mix nodes only if presented as a tested component). Threat model A1–A5 with explicit collusion bounds. Definitions for each property. Design objectives as named bullets.

### Methods / Framework (Section 4)
Overview + stage figure + main algorithm; then: anonymous authentication with dual-scope tags; anonymous transport (3-hop cascade); VRF self-sampling, dummies and the V6 sampling check; masked commitment and digest; hidden-sketch norm proof (V3) — per-coordinate commitments, square proofs, 40 wraparound tests with weights derived after commitment, batch verification; cross-component consistency R_cons (V4: two-witness linear proof over the submission's key images, escrow and VRF tag) with the identity-laundering attack as motivation; verifiable aggregation (V5, F7e); evidence accumulation (norm-only) and calibrated threshold; threshold opening and revocation; committee consent and resharing. Describe the protocol as implemented after the 2026-12-05/06 fixes (FIX.md). Complexity in O-notation only where derivable from the construction; label it as analytical.

### Security Analysis (Section 5)
Source: `paper/security_analysis.md` (model, assumptions, Lemmas 1–4, Theorems 1–11, explicit leakage). For each property: assumption → adversary → statement → proof sketch → evidence level. Mark the two [expert check] items as such. Long proofs go to the appendix/supplement. Theorem 9 (bounded false accusation) is statistical and assumption-dependent — say so in its statement.

### Experimental Setup (Section 6)
Run-in headings: environment (Kaggle, NVIDIA Tesla T4; CPU and library versions from the notebooks' hardware cells), datasets and splits (MNIST stratified IID 50 clients; FEMNIST writer-disjoint with 300 unseen test writers), models (parameter counts from logs), FL settings (n=50, p=0.25, k_min=8, 20 rounds, E=5, B=20, lr=0.01), protocol parameters (n_c=10, t=7, m=8192, 16-bit quantization, norm rule k=3, α=0.05), attacks, baselines, metrics, seeds.

### Results (Section 7)
Subsections mirror the design objectives: fidelity (accuracy vs. clean, mean ± std over seeds 1–3); input validation (V3 under attack7, A1 fraction grid, baseline-attack grid, sketch distortion on real updates); traceability (flag round, identity correctness, false positives); anonymous transport (paired equivalence, cost); confidentiality (gradient inversion: masked view, plaintext and aggregate with chance baselines AND the reconstruction figure); robustness comparison with robust aggregators; overhead (cost ladder, per-client latency, server time, communication, per-primitive microbenchmarks, proof-size comparison with Bulletproofs/PLONK/Groth16 labelled as analytical, cost vs model size). Numbers only from `results/PAPER_RESULTS.md` §1–§8 and `results/fixes/`, `results/followup/`.

### Discussion (Section 8)
Why sign-flip passes (norm invariance) and why robust aggregators complement the design; why accuracy is unaffected; non-IID variance; what the overhead is dominated by.
Do not: extend claims beyond the measured configurations.

### Limitations and Threats to Validity (Section 9)
DP disabled; norm-only evidence; sign-flip passes the norm check; no proof of training (V6 enforces the sampling bit, not training effort); excluded-submission identities revealed by unmasking; epoch linking of honest submissions (trade-off, with reason); unmasking verifiability beyond the sketch check; network timing not modelled; peer-scale models (WhiteCloak's two configurations) and 20 rounds; headline attack runs predate the 2026-12-05/06 cryptographic fixes (training path unchanged; final protocol exercised by mixnet and ladder runs); proof sketches awaiting expert check; resume re-keying.

### Conclusion (Section 10)
One to two paragraphs: problem, design, measured findings, main limitation, one concrete next step.
Do not: introduce new results; use "Future research should explore".

## CAUTIONS AND CONFLICTS
- The corpus has only two papers, both IEEE; their rhetorical patterns are kept, but every FORMAT rule now comes from the Springer Nature template (P2b over P2, logged). Re-check once the specific Springer journal is chosen.
- Both references make priority claims; this manuscript will not, unless the supervisor confirms with a literature check (P4 over P2, logged).
- Both references omit Limitations, notation tables and seed statistics; the user's requirements add them (P4 over P2, logged).
- Abstract numbers: corpus uses none; user wants findings reported. Resolution: at most two traceable headline numbers.

## LANGUAGE REGISTER
- Voice: active "we" for design decisions; passive for experimental procedure.
- Sentence length: short-to-medium, direct; one idea per sentence in method descriptions.
- Hedging: none on measured numbers; explicit scope on every security statement without a proof ("under assumption X", "argued informally", "observed in all N runs").
- Transitions: section/figure/equation references and run-in headings instead of connective adverbs.
- Mathematical prose: introduce the object in words, give the equation, define each new symbol immediately after; number every equation referenced later.
