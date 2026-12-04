## Paper Style Card: tifs_001

Rule applied during extraction: only structure and rhetorical patterns are
described. No content, wording, equations, results or findings of the
paper are quoted, paraphrased or reproduced.

METADATA
- Paper ID: tifs_001
- Authors: Xu, G.; Li, H.; Liu, S.; Yang, K.; Lin, X.
- Year: 2020 (IEEE Transactions on Information Forensics and Security, vol. 15)
- Corpus role: secondary_field_optional (style reference for system/threat model, preliminaries, protocol, security analysis, performance)
- Conversion status: converted_checked (PDF text layer, 16 pages; figure pages inspected as images)
- Method type: mixed (cryptographic protocol + security analysis + performance evaluation)

A. ABSTRACT STYLE
- Opening move: paradigm and its appeal in one sentence, then the residual threat.
- Structure: paradigm → threat → two numbered problems → state of the art insufficient → "we propose X" → protocol ingredients → security claim → extra property → evaluation sentence.
- Tense pattern: present.
- Contribution placement: mid-abstract; no numbers.
- Length: ≈210 words, single paragraph.
- Register: technical, cryptographic.

B. INTRODUCTION ARCHITECTURE
- Hook type: application ubiquity, then privacy risk with an example domain.
- Opening move: broad applications paragraph, then data sensitivity and the paradigm as the response, then attacks that still apply.
- Literature positioning: integrated (one paragraph naming three prior systems and what each provides) plus a standalone Related Work section near the end.
- Gap statement: explicit; reinforced by explaining why the missing property also endangers the covered one.
- Contribution placement: late paragraph; preceded by a one-paragraph approach overview.
- Contribution format: three bullets, each = technique + property gained.
- Roadmap: explicit, section-by-section, in one paragraph.
- Intro length: ≈6 paragraphs + bullet list.

C. CONTRIBUTION EXPRESSION
- Voice: "we exploit / we propose / we give".
- Claim strength: strong, including a priority claim and a security claim.
- Number of contributions: 3.

D. LITERATURE REVIEW
- Structure: standalone Related Work section placed after evaluation, before the conclusion.
- Organization: by theme (two subsections).
- Critical engagement: compare-contrast; each prior approach gets its mechanism and its limitation.

E. METHOD / MODEL
- Problem Statement section first: background on the paradigm with a training-style comparison figure, the learning update written as equations, then System Architecture (entities as bulleted role definitions with an architecture figure), then Threat Model and Design Goal in one subsection (named security model, trust assumption per entity, collusion allowances, what the adversary may forge).
- Preliminaries section: one subsection per primitive, each = informal definition + algorithm interface (named functions with inputs/outputs) + properties as a numbered list.
- Technical Intuition section: builds the protocol incrementally — a naive version, its three drawbacks, then the improved version — before the full specification.
- Proposed Scheme section: protocol as numbered rounds in a full-width figure (per-round actions for each entity), followed by correctness equations for the verification step.
- Notation density: heavy; set notation for participants surviving each round.
- Exposition style: incremental construction, then theorem–proof.
- Assumption justification: explicit and named (hardness assumptions).

F. RESULTS (Performance Evaluation)
- Order: experimental platform (devices, server spec, OS, primitive instantiations and key sizes) → functionality comparison table against prior schemes (checkmark matrix) → accuracy → verification correctness → dropout behaviour → client cost (computation, then communication) → server cost (computation, then communication) → comparison with existing approaches (encryption phase, verification phase).
- Primary vehicle: line plots with sub-figures (a)/(b) sweeping one variable while fixing the other; per-round overhead tables.
- Every cost plot is split into the verification share vs. the total.
- Narrative style: result → mechanism-level reason → practical implication.
- Robustness signaling: main text.

G. DISCUSSION
- Function: none standalone; conclusion is one short paragraph with a single future-work sentence.
- Scope of claims: stays close to protocol and measurements.
- Limitation acknowledgment: minimal ("other security indicators are beyond the scope").

H. LANGUAGE STYLE
- Voice: active "we" for design, passive for evaluation.
- Sentence length: varied, some long.
- Hedging level: low.
- Transition style: explicit connectives and numbered steps.
- Mathematical density: heavy in preliminaries, scheme and proofs.

I. WHAT THIS PAPER DOES NOT DO
- No notation table.
- No standalone Discussion or Limitations section.
- No ablation study.
- No error bars or multi-seed statistics.
- No complexity table in O-notation (costs are measured, then tabulated per round).

J. DISTINCTIVE PATTERNS
- Security analysis is ordered: correctness of verification first, then confidentiality as two theorems (user-only collusion, then server-plus-users collusion), the second proved by a numbered hybrid argument.
- "Technical Intuition" section motivates each protocol ingredient by the failure of a simpler one.
- Threat model states explicitly which collusions are allowed and which forgeries are excluded.
- Functionality comparison table with checkmarks against named prior systems in the evaluation section.
