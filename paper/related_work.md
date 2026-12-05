# Related Work and Positioning — working draft (2026-12-06)

This file is the single source for Section 2 (Related Work) and for the
contribution/novelty wording in the Introduction. It supersedes the
novelty map and gap table in ARCHITECTURE.md §7 (kept there for history).
Every citation key below is in `paper/references.bib` and listed in
`paper/references_verification.md`.

Tone rule for this section (from the 2026-12-06 decision): state plainly
what JANUS-FL delivers and has measured; do not claim "first"; name the
closest works and say where each is stronger; admit our trade-offs
before a reviewer has to raise them, and give the reason for each.

---

## 2.1 Draft text (paste-ready, LaTeX citation keys)

**Secure aggregation and private input validation.** Secure aggregation
lets a server learn the sum of client updates without seeing any single
update, using pairwise and self masks with dropout recovery
\cite{bonawitz2017secagg} and, more efficiently, sparse communication
graphs \cite{bell2020secagg}. Hiding the update also hides a poisoned
update, so later work adds zero-knowledge input validation: RoFL checks
$\ell_2$ and $\ell_\infty$ bounds on masked updates at a single server
\cite{lycklama2023rofl}, ACORN supports $\ell_0$, $\ell_2$ and
$\ell_\infty$ predicates with lower client communication
\cite{bell2023acorn}, and PINE verifies an exact Euclidean bound on a
vector secret-shared between two non-colluding servers
\cite{rothblum2024pine}. Approximate norm checks based on random
projections have been used in the two-server setting
\cite{talwar2022secrecy}. These systems validate inputs but do not
consider who submitted them: participation is authenticated, not
anonymous, and a rejected client is simply excluded.

**Byzantine-robust aggregation.** Robust aggregation rules such as Krum
\cite{blanchard2017krum}, coordinate-wise median and trimmed mean
\cite{yin2018byzantine}, and FLTrust \cite{cao2021fltrust} bound the
influence of malicious updates by inspecting them, which requires the
server to see individual updates in the clear; adaptive attacks remain
effective against several of them \cite{fang2020local}. They are
complementary to cryptographic validation and do not provide anonymity
or accountability.

**Anonymous and accountable authentication.** Ring signatures hide the
signer within a set \cite{rivest2001leak}; linkable variants expose a key
image that reveals double use within a scope \cite{liu2004lsag,
goodell2019clsag}. Group signatures add an opening authority that can
identify a signer \cite{chaum1991group}, and accountable ring signatures
let the signer designate who may open \cite{bootle2015accountable}.
Anonymous blacklisting blocks a misbehaving user without identifying it
\cite{tsang2011nymble}. Controlled and selective linkability separate
linking from identification by encrypting a value derived from the
signer's secret and proving that both use the same secret
\cite{hwang2013controllable, garms2019selective}; JANUS-FL's consistency
relation uses the same proof pattern, applied to a different statement
(see below). Samplable Anonymous Aggregation hides which sampled clients
contributed to a two-server aggregate \cite{talwar2024saa}.

**Accountability for anonymous clients in FL.** WhiteCloak extends
ACORN with anonymous credentials and multilevel blacklisting, so that an
excluded client cannot re-enter under a new credential while its
identity stays hidden \cite{lu2026whitecloak}. FedTracker traces leaked
models to clients through watermarks rather than tracing submissions
\cite{shao2025fedtracker}, and VerifyNet makes aggregation verifiable for
non-anonymous clients \cite{xu2020verifynet}. In concurrent work, VeilFL
\cite{mishra2026veilfl} adds staged accountability to PINE: a confirmed
fault is first linked to a stable anonymous handle, and the client is
identified only after a set number of linked faults. VeilFL assumes two
honest-but-curious, non-colluding aggregators and reports the
cryptographic cost of its credential and opening layer; it does not
evaluate federated training.

**Where JANUS-FL sits.** JANUS-FL targets a single, possibly malicious
server, the setting of RoFL and ACORN, and combines four properties that
the works above provide separately: (i) anonymous, scope-linkable
authentication of every submission; (ii) confidentiality of individual
updates through double-masked aggregation; (iii) zero-knowledge
validation of a hidden, sketched update norm whose proof cost does not
grow with the model dimension; and (iv) threshold, publicly verifiable
tracing of a misbehaving client, with the trigger calibrated to a target
false-accusation rate. A single consistency proof ties the
identity escrow to the signer of the ring signature and to the update's
commitment, which closes an identity-laundering attack that each
component alone admits. Unlike the works above, JANUS-FL is evaluated
end to end: 50 clients, 20 rounds, two models and two datasets (IID and
writer-partitioned), three seeds, seven adversaries, with live identity
openings checked against the true attackers.

**Trade-offs relative to the closest designs.** Two choices differ from
VeilFL's and we state them explicitly. First, JANUS-FL links all
submissions of a client within an epoch through a pseudonym, including
honest ones, because its opening trigger accumulates statistical
evidence over rounds; VeilFL links only confirmed faults, but can act
only on faults a check proves outright. The epoch length sets this
trade-off (Section 4.x), and accepted submissions remain unlinkable
across epochs. Second, as in every pairwise-mask design
\cite{bonawitz2017secagg, lu2026whitecloak}, removing a rejected
submission from the aggregate requires releasing mask material shared
with its author, so the server learns which clients were rejected. A
rejection is a cryptographic proof that the update violated the bound,
so no client whose update is valid is exposed this way; avoiding the
disclosure altogether requires two non-colluding servers, the assumption
JANUS-FL is designed to avoid.

---

## 2.2 Positioning table (verified sources only)

✓ provided · ◐ partial / under a stronger assumption · ✗ not provided

| | update conf. | anonymous submissions | ZK input validation | tracing / opening | opening trigger | verifiable aggregation | server trust | FL evaluation |
|---|---|---|---|---|---|---|---|---|
| SecAgg \cite{bonawitz2017secagg} | ✓ | ✗ | ✗ | ✗ | — | ✗ | 1 server | ✗ |
| RoFL \cite{lycklama2023rofl} | ✓ | ✗ | ✓ ℓ2/ℓ∞ | ✗ | — | ✗ | 1 server | ✓ |
| ACORN \cite{bell2023acorn} | ✓ | ✗ | ✓ ℓ0/ℓ2/ℓ∞ | ✗ | — | ✗ | 1 server | ◐ |
| PINE \cite{rothblum2024pine} | ✓ | ✗ | ✓ exact ℓ2 | ✗ | — | ✗ | 2 non-colluding | ✗ |
| VerifyNet \cite{xu2020verifynet} | ✓ | ✗ | ✗ | ✗ | — | ✓ | 1 server | ✓ |
| WhiteCloak \cite{lu2026whitecloak} | ✓ | ✓ | ✓ (ACORN) | ◐ blacklist, no identity | — | ✗ | 1 server | ✓ |
| VeilFL \cite{mishra2026veilfl} (concurrent, preprint) | ✓ | ✓ | ✓ (PINE) | ✓ two-stage | fixed count q | ✗ | 2 non-colluding, honest-but-curious | ✗ (crypto cost only) |
| **JANUS-FL** | ✓ | ✓ | ✓ sketched ℓ2 | ✓ threshold, verifiable | calibrated to α | ◐ inputs bound (V5), sketch-checked (F7e) | 1 server, malicious | ✓ |

Notes for the authors (not for the paper): ACORN "◐ FL evaluation"
means aggregation benchmarks rather than training runs -- confirm before
use. Veri-CS-FL, ZKP-FedEval and CryptoFair-FL from ARCHITECTURE.md's
old gap table are not in this table: none could be located.

---

## 2.3 Contribution wording (replaces ARCHITECTURE.md §7 N1-N11)

Use these in the Introduction's contribution list; no "first".

| # | Wording for the paper | Evidence |
|---|---|---|
| N1 | We identify an identity-laundering attack on escrow-based traceable FL, in which a client attaches an escrow of another client's identity to its own update, and close it with one consistency proof binding the escrow to the signer's key images and to the update's commitment (proof pattern as in \cite{hwang2013controllable, garms2019selective}). | Lemma 3, Thms 6-7; `attacks/a5_splice.py` |
| N2 | An opening trigger calibrated to a target false-accusation rate α, rather than a fixed fault count. | Thm 9 (statistical, assumption stated); 0/16 clean runs opened anyone; 28/28 openings named real attackers |
| N3/N8 | Dual-scope tags (per-round and per-epoch) that make the anonymity-accountability trade-off an explicit parameter, with residual anonymity H(T) after openings. | Lemma 2; Thm 2 leakage (1); H(T) |
| N4 | A hidden-sketch norm proof at a single server whose proof cost is independent of the model dimension. | Lemma 4, Thm 4; microbenchmark; scale notebook |
| N5 | Dealer-free threshold escrow with verifiable committee rotation that keeps the escrow key fixed. | Thms 8, 10 |
| N6 | No single party holds both update secrets and identity secrets, against a malicious server. | Thms 1, 2 |
| N7 | Evaluated at the model scale of the closest peer work (WhiteCloak's two configurations), with proof cost shown to be independent of model size up to ResNet-50's dimension. | headline runs; `RUN_SKETCH_DISTORTION_AND_SCALE` |
| N9 | The anonymous channel is built and measured in the round loop (3-hop onion cascade), not assumed. | mixnet run, 10/10 checks |
| N10 | Aggregation inputs are publicly bound (V5) and the unmasked aggregate is sketch-checked (F7e). | Thm 5, with its stated limit |
| N11 | VRF self-sampling: the server neither chooses nor identifies the cohort, and V6 rejects updates that contradict a client's own sampling bit. | Thm 11 |

---

## 2.4 Reviewer questions we expect, with the answers

**"VeilFL links only faults. Why does JANUS-FL link honest participation
within an epoch?"** Because JANUS-FL's trigger acts on behaviour that
passes every cryptographic check but is anomalous over time (N2); that
evidence can only accumulate under a pseudonym that persists across
rounds. VeilFL acts only on faults proved outright (double submission,
norm-bound violation) and therefore needs no such pseudonym. The epoch
length is the dial: a one-round epoch gives VeilFL-like unlinkability of
honest rounds and disables accumulation. Accepted submissions are
unlinkable across epochs, and no identity is revealed without a
threshold opening.

**"The server learns who was rejected. VeilFL avoids this."** Removing a
rejected update from a pairwise-masked sum needs mask material shared
with its author; this holds for SecAgg, WhiteCloak and JANUS-FL alike.
Rejections are proofs of misbehaviour (V1-V4, V6), so clients whose
updates are valid are never exposed. VeilFL avoids the disclosure by
splitting each update between two non-colluding aggregators; JANUS-FL
keeps a single, possibly malicious server and accepts this disclosure as
the price.

**"VeilFL's norm check is exact; yours is a sketch."** Yes: the sketch
trades exactness for a single-server proof whose cost does not grow with
the model. The distortion of the sketch on real updates is measured
(`RUN_SKETCH_DISTORTION_AND_SCALE`) and the bound is set with that
distortion in view.

**"Why compare with an unrefereed preprint?"** We cite VeilFL as
concurrent work for completeness and do not compare against it
experimentally.
