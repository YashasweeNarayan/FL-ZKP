## Paper Style Card: tdsc_001

Rule applied during extraction: only structure and rhetorical patterns are
described. No content, wording, equations, results or findings of the
paper are quoted, paraphrased or reproduced.

METADATA
- Paper ID: tdsc_001
- Authors: Shao, S.; Yang, W.; Gu, H.; Qin, Z.; Fan, L.; Yang, Q.; Ren, K.
- Year: 2025 (IEEE Transactions on Dependable and Secure Computing, vol. 22, no. 1)
- Corpus role: primary_target_journal (style reference; no target journal selected)
- Conversion status: converted_checked (PDF text layer, 18 pages; figure pages inspected as images)
- Method type: mixed (algorithmic framework + empirical evaluation)

A. ABSTRACT STYLE
- Opening move: one sentence defining the general paradigm, then one sentence on the specific risk it creates.
- Structure: paradigm → risk → requirement → "we present X" with a one-line identity → two-level design summary → two technical ingredients → one-sentence evaluation claim.
- Tense pattern: present throughout, including the evaluation sentence.
- Contribution placement: system name and its distinguishing scope in sentence 5; no numeric results in the abstract.
- Length: ≈180 words, single paragraph.
- Register: technical, accessible to a general security reader.

B. INTRODUCTION ARCHITECTURE
- Hook type: application ubiquity of the paradigm, then a concrete misuse scenario.
- Opening move: paragraph 1 establishes the paradigm and its adoption with a run of application citations; paragraph 2 names the threat and splits the protection goal into two named requirements, each defined in one or two sentences.
- Literature positioning: integrated into the introduction (two paragraphs grouping prior techniques by mechanism type, each ending with its limitation), plus a standalone background section later.
- Gap statement: explicit sentence that existing work covers only one of the two requirements.
- Solution preview: one paragraph with a pointer to an overview figure.
- Challenges: a bulleted list of two named technical challenges, followed by one paragraph per challenge explaining the solution idea, each with a forward reference to the section that details it.
- Contribution placement: late (after challenges), as a titled subsection.
- Contribution format: bulleted list of three items; each bullet = what was designed + what it achieves.
- Roadmap: explicit, section-by-section, as its own titled subsection.
- Intro length: ≈8 paragraphs + 2 lists.

C. CONTRIBUTION EXPRESSION
- Voice: "we propose / we design".
- Claim strength: strong assertions, including a priority claim; evaluation summarized qualitatively inside the first bullet.
- Number of contributions: 3.

D. LITERATURE REVIEW
- Structure: standalone "Background" section placed before the problem formulation, not at the end.
- Organization: by theme, using run-in bold category headings (category name followed by its citations, then mechanism, then strength/limitation).
- Critical engagement: compare-contrast; every category paragraph closes with what it cannot do for this paper's goal.

E. METHOD / MODEL
- Entry point: a separate "Problem Formulation" section with numbered formal Definitions (requirement as a function with case output), then threat model, then defender assumptions/objectives as bulleted named properties.
- Threat model style: adversary's goal paragraph → bulleted capabilities → named attack techniques as run-in italic headings, one short paragraph each.
- Method section: overview subsection with a workflow figure (numbered stages, circled numerals matching the caption) and a main-procedure algorithm; stage list as bullets; then one subsection per challenge using an "Observations and Insight" → mechanism pattern; numbered equations for every optimization problem and metric; new metric introduced as a formal Definition.
- Separate "Implementation" section: the framework is defined as a tuple of named algorithms, and each algorithm gets its own subsection with pseudocode (Input/Output header, numbered lines, inline comments).
- Notation density: moderate; symbols defined at first use, no notation table.
- Exposition style: walkthrough with definitions; no theorem–proof.
- Assumption justification: explicit, one sentence per design choice with a cited reason.

F. RESULTS
- Primary vehicle: mixed — tables for accuracy-type metrics, box/line plots for score distributions and attack sweeps.
- Organization: settings subsection (datasets and models / FL settings / mechanism parameters / metrics, each a run-in heading), then one subsection per objective defined earlier (effectiveness, fidelity, robustness), then a second data regime (non-IID) repeating the same objectives, then a focused comparison subsection for the novel metric.
- A new evaluation metric is introduced as a formal Definition with an equation.
- Robustness evaluated against each attack named in the threat model, in the same order, each as a run-in heading; success/failure criteria defined formally before the sweep.
- Narrative style: result → short interpretation → explanation of the exception cases.
- Robustness signaling: main text.

G. DISCUSSION
- Function: no standalone discussion section; interpretation is embedded in results paragraphs.
- Scope of claims: stays close to experiments.
- Limitation acknowledgment: minimal; exceptions explained inline.

H. LANGUAGE STYLE
- Voice: active ("we") dominant, passive for experimental procedure.
- Sentence length: short-to-medium, direct.
- Hedging level: low.
- Transition style: structural headers and run-in headings; explicit forward/back references to sections, figures, equations.
- Mathematical density: moderate.

I. WHAT THIS PAPER DOES NOT DO
- No notation table.
- No formal security proofs or theorem statements.
- No standalone Discussion or Limitations section.
- No complexity analysis table.
- No numeric results in the abstract.

J. DISTINCTIVE PATTERNS
- Requirements are first named in the introduction, formalized as Definitions in the problem formulation, turned into named objectives, and then reused verbatim as evaluation subsection headings — a closed loop from motivation to evaluation.
- Each design challenge introduced in the introduction maps one-to-one to a method subsection.
- The framework is presented twice: conceptually (method section) and as a tuple of algorithms with pseudocode (implementation section).
- An overview figure early in the introduction illustrates the threat and the solution side by side.
