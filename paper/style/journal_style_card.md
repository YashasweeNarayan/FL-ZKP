## Style Profile: Provisional SCIE technical security article (IEEE Transactions style)
Generated from 2 papers: tdsc_001 (primary), tifs_001 (secondary).
No target journal selected; profile is provisional. Two papers is a thin
corpus — patterns below are "observed in the references", not journal norms.

### Editorial Identity
- Research question type: designing a protection mechanism for federated learning that delivers named security properties, then demonstrating them experimentally.
- Methods valued: a concrete system with named algorithms or protocol rounds; formal problem definitions; explicit threat model; empirical evaluation organized by the stated properties; cost measurements.
- Implied reader: academic specialist in security/ML security.

### Introduction Conventions
| Observed pattern | Corpus role | Papers |
|---|---|---|
| Open with paradigm adoption, move to a concrete threat in ≤ 2 paragraphs | primary + secondary | tdsc_001, tifs_001 |
| Name the required properties explicitly and define each in 1–2 sentences | primary | tdsc_001 |
| Prior work grouped by mechanism inside the intro, each group closed by its limitation | primary + secondary | tdsc_001, tifs_001 |
| Explicit gap sentence ("existing work covers A but not B") | primary + secondary | both |
| Named technical challenges as a short list, each answered by a solution paragraph with a section pointer | primary | tdsc_001 |
| Contributions as 3 bullets, technique + property | primary + secondary | both |
| Explicit section roadmap | primary + secondary | both |
| Early overview figure of threat + solution | primary | tdsc_001 |

Observed intro structure (most common): paradigm → threat → required properties → prior work by mechanism with limitations → gap → solution overview (+figure) → challenges → contributions → roadmap.
What intros here do NOT do: give numeric results; include a standalone literature survey; hedge the gap; describe implementation details.

### Contribution Expression
| Observed pattern | Corpus role | Papers |
|---|---|---|
| "We propose/design" + mechanism + property achieved | both | both |
| A priority ("first") claim | both | both |
| Evaluation summarized qualitatively in one bullet | both | both |
Preferred format: 3–4 bullets.

### Literature Review
| Observed pattern | Corpus role | Papers |
|---|---|---|
| Standalone background before the problem formulation, run-in category headings | primary | tdsc_001 |
| Standalone related work after evaluation, 2 thematic subsections | secondary | tifs_001 |
| Each category: mechanism → strength → what it cannot do here | both | both |
| Checkmark functionality comparison table against named systems | secondary | tifs_001 |

### Method / Model Norms
| Observed pattern | Corpus role | Papers |
|---|---|---|
| Problem formulation section with numbered Definitions | primary | tdsc_001 |
| System architecture: entities as bulleted role definitions + architecture figure | secondary | tifs_001 |
| Threat model: adversary goal → capabilities (bullets) → allowed collusions → named attacks (run-in headings) | both | both |
| Design goals / objectives as named bullet properties reused later as evaluation headings | primary | tdsc_001 |
| Preliminaries: one subsection per primitive, interface functions + properties list | secondary | tifs_001 |
| Incremental "technical intuition" before full protocol | secondary | tifs_001 |
| Overview subsection + numbered-stage workflow figure + main algorithm | primary | tdsc_001 |
| Framework as a tuple of named algorithms; one pseudocode block per algorithm | primary | tdsc_001 |
| Protocol as numbered rounds in a full-width figure | secondary | tifs_001 |

### Results and Discussion Norms
| Observed pattern | Corpus role | Papers |
|---|---|---|
| Settings subsection with run-in headings: datasets/models, FL settings, mechanism parameters, metrics | primary | tdsc_001 |
| Evaluation subsections mirror the stated objectives | primary | tdsc_001 |
| Attacks evaluated in the order the threat model lists them, success criteria defined formally first | primary | tdsc_001 |
| IID and non-IID as separate subsections repeating the same objectives | primary | tdsc_001 |
| Security analysis section: correctness first, then theorems by collusion level, hybrid-argument proofs | secondary | tifs_001 |
| Cost: client then server, computation then communication; verification share vs. total | secondary | tifs_001 |
| Sub-figure sweeps (a)/(b), one variable at a time | secondary | tifs_001 |
| Interpretation embedded in results; no standalone Discussion | both | both |
| Short conclusion, one future-work sentence | both | both |

### Language Style Profile
| Dimension | Observed norm | Corpus role |
|---|---|---|
| Voice | active "we" for design, passive for procedure | both |
| Sentence length | short-to-medium, direct (primary); varied (secondary) | primary wins |
| Hedging level | low | both |
| Mathematical density | moderate (primary), heavy in protocol/proofs (secondary) | combine by section |
| Transition style | structural headers, run-in headings, explicit section/figure/equation references | both |

### Conflict Table: Corpus Signals vs Static Base Rules (user's master command, PART 10/11, used as the static layer)
| Dimension | Static Base Rule | Target Journal Pattern | Secondary Pattern | Resolution |
|---|---|---|---|---|
| Voice | formal, precise | active "we" | active + passive | Follow corpus: active "we" for design, passive for procedure |
| Contribution format | evidence-supported, no exaggeration | 3 bullets incl. "first" claim | same | Keep bullet format; **drop "first" claims** unless literature-verified (user rule wins on substance) |
| Hedging | "appropriate academic hedging" | low | low | Low hedging on measured results; explicit scoping on security claims without formal proofs |
| Literature placement | Related Work as Section 2 | Background before formulation | Related Work after evaluation | Follow user's ordering (Section 2), using the primary's run-in category style |
| Discussion scope | separate Discussion + Limitations sections | none | none | **User rule wins**: separate Discussion and Limitations sections (journal requirement), written in the corpus's terse register |
| Statistics | error bars where supported | none | none | **User rule wins**: mean ± std over seeds 1–3 |
| Notation table | required | absent | absent | **User rule wins**: include a notation table |
| Security analysis | distinguish proofs / informal / empirical | none | theorem–proof | Use the secondary's ordering; label each item's evidence level; no theorem claimed without proof |

### Red Flags (patterns absent from both references, avoid)
1. Numeric results in the abstract (both abstracts are qualitative) — conflicts with the user's request to report actual findings; resolve by at most one headline figure, see dynamic skill.
2. Decorative or presentation-style figures — both use functional schematics.
3. Generic transitions and filler openers.
4. Long literature lists without a stated limitation per group.
5. Undefined symbols in equations.
6. Results sections not organized by the stated objectives.
7. Security claims without a stated assumption or collusion bound.
