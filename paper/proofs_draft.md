# Full proofs for Lemma 2 and Lemma 4 — draft on branch `proof-fixes` (2026-12-10)

Status: written by us, not peer-reviewed. Replaces the two "expert check" items in
`paper/manuscript/supervisor_review/missing_information.md` once the demo
(`notebooks/RUN_PROOF_FIXES_DEMO.ipynb`) passes and the branch is merged. A reader
should still check every step; the places where a reviewer is most likely to push are
marked **[check]**.

Code it refers to: `crypto/norm_proof.py::subset_sum_challenge` ({0,1} weights from
SHAKE-256), `crypto/clsag.py::_transcript` (scopes hashed), both changed on this branch.

## 0. Setting and assumptions

- 𝔾: ristretto255, prime order L ≈ 2^252, base point G; no cofactor (every encoded
  point is in the prime-order group). H: second Pedersen generator, log_G H unknown.
- Random oracles: H_p : {0,1}* → 𝔾∖{0} (hash to point), H : {0,1}* → ℤ_L
  (Fiat–Shamir challenges), H_w : {0,1}* → {0,1}^m (wraparound weights; SHAKE-256).
- Assumptions: discrete logarithm (DL), decisional Diffie–Hellman (DDH) in 𝔾.
- Σ-protocol facts used (Lemma 1 of the paper): Schnorr, Chaum–Pedersen (equality of
  discrete logs) and the bit-decomposition range proof are 2-special-sound and special
  HVZK; under strong Fiat–Shamir in the ROM they are NIZK proofs of knowledge, with
  extraction by the general forking lemma (Bellare–Neven 2006).
- For z ∈ ℤ_L, z̄ denotes its centred representative in (−L/2, L/2].

---

## Part A. Lemma 4 — the wraparound tests

### A.1 What the protocol checks

The client commits to sketch coordinates y_1..y_m ∈ ℤ_L with Pedersen commitments
C_i = y_i G + r_i H. Weights are fixed only afterwards:
w^(j) = H_w(seed ‖ transcript ‖ C_1 ‖ … ‖ C_m ‖ j) ∈ {0,1}^m, for j = 1..n_w
(`wraparound_seed`, then SHAKE-256 bit expansion). For each j the client sends a range
proof that a commitment C'_j opens to a value in [0, 2^b), and a Schnorr proof that
C'_j − Σ_i w^(j)_i C_i − W·G is a multiple of H. Here
W = m·⌈dδ⌉·2^(q−1) (public window) and b = ⌈log2(2W+2)⌉.

By binding of Pedersen commitments (DL) and soundness of the two proofs, an accepted
test j means: s_j := Σ_i w^(j)_i y_i + W (mod L) lies in [0, 2^b).

### A.2 Statement

**Lemma 4 (wraparound soundness).** Suppose 2^b < L/4 and m·2^(2b) < L/2. Let a
prover make at most Q queries to H_w and output commitments C_1..C_m with n_w
accepting wraparound tests. Then, except with probability
ε_bind + ε_sound + Q·2^(−n_w), every committed value satisfies |ȳ_i| < 2^b, and
Σ_i ȳ_i² < L/2, so the squared norm v opened from Σ_i C_{y_i²} equals the integer
‖ȳ‖².

### A.3 Proof

*Step 1 (one test, fixed commitments).* Fix the commitments, hence y (binding). Suppose
some coordinate i* has |ȳ_{i*}| ≥ 2^b. Let
T = { w ∈ {0,1}^m : Σ_i w_i y_i + W mod L ∈ [0, 2^b) }.
The map φ(w) = w ⊕ e_{i*} (flip the i*-th weight between 0 and 1) is an involution of
{0,1}^m without fixed points, so it splits the cube into 2^(m−1) pairs {w, φ(w)}.
If both w and φ(w) were in T, their two sums would both lie in [0, 2^b) and differ by
exactly ±y_{i*} (mod L). Then y_{i*} ≡ d (mod L) for an integer d with |d| < 2^b; since
2^b < L/2, d is the centred representative, so |ȳ_{i*}| < 2^b — a contradiction. Hence
each pair has at most one member in T, and |T| ≤ 2^(m−1).

*Step 2 (randomness of the weights).* In the ROM, w^(j) = H_w(…‖C_1‖…‖C_m‖j) is uniform
on {0,1}^m and independent across j, and the input contains every commitment, so the
weights are independent of y. By Step 1, Pr[w^(j) ∈ T] ≤ 1/2 per test, and all n_w tests
pass with probability ≤ 2^(−n_w).

*Step 3 (grinding).* A prover can try Q different commitment sets (one H_w query each);
by a union bound the probability that some set with an out-of-range coordinate passes
all tests is ≤ Q·2^(−n_w). Add ε_bind (opening a commitment two ways ⇒ log_G H) and
ε_sound (an accepting range or Schnorr proof of a false statement).

*Step 4 (no wraparound in v).* With every |ȳ_i| < 2^b, Σ_i ȳ_i² < m·2^(2b) < L/2, so
the sum over the integers equals its residue mod L. The square proofs make C_{y_i²}
commit to ȳ_i² (mod L), and the opened v = Σ_i ȳ_i² mod L is therefore the integer
‖ȳ‖². ∎

### A.4 Parameters

W = m·⌈dδ⌉·2^15 with m = 2^13, δ = 1/3:
- tiny_cnn (d = 20,586): ⌈dδ⌉ = 6,862 < 2^13 ⇒ W < 2^41, b ≤ 43 ⇒ m·2^(2b) ≤ 2^99.
- ResNet-50 size (d = 23.5M): ⌈dδ⌉ < 2^23 ⇒ W < 2^51, b ≤ 53 ⇒ m·2^(2b) ≤ 2^119.
Both are far below L/2 ≈ 2^251, and 2^b < L/4 holds.

**Completeness.** An honest coordinate satisfies |y_i| ≤ ⌈dδ⌉·2^15, so
|Σ_i w_i y_i| ≤ W for any w ∈ {0,1}^m and s_j ∈ [0, 2W] ⊂ [0, 2^b).

### A.5 Why the two code changes were needed

- **±1 weights (old):** flipping one weight changes the sum by 2y_{i*}. Then the
  pairing argument only gives |2y_{i*} mod L| < 2^(b+1), which also allows
  y_{i*} ≈ L/2 (half-integral residues). Concrete attack (now a test,
  `tests/test_proof_fixes.py`): four coordinates equal to (L+1)/2 make every ±1 test
  sum small and give v = 4·((L+1)/2)² ≡ 1 (mod L) — a sketch with coordinates around
  2^251 that reads as squared norm 1. With {0,1} weights the same sketch fails each test
  with probability 1/2.
- **LCG-generated weights (old):** Step 2 needs each w to be uniform on {0,1}^m. A 64-bit
  linear congruential generator produces at most 2^64 of the 2^m possible vectors, and
  φ(w) of a reachable vector is in general unreachable, so Step 1's counting does not
  bound the probability. This is a gap in the proof, not a known attack. SHAKE-256 bits
  close it in the ROM.

**[check]** The ROM treatment of "SHA-256 seed, then SHAKE-256 expansion" as one random
oracle on the commitments.

---

## Part B. Lemma 2 — the two-scope linkable ring signature

### B.1 The scheme as implemented (`crypto/clsag.py`)

- KeyGen: x ← ℤ_L∖{0}, P = xG. Ring R = (P_1, …, P_n), all non-identity.
- Sign(x_π, π, R, μ, ρ_t, ρ_e): B_t = H_p(ρ_t), B_e = H_p(ρ_e); key images I = x_π B_t,
  J = x_π B_e. Statement encoding (length-prefixed, injective)
  T = ("janus-fl-ring-sig:v2", digest(R), μ, ρ_t, ρ_e, B_t, B_e, I, J).
  Pick α; c_{π+1} = H(T, αG, αB_t, αB_e). For i = π+1, …, π−1 (mod n): pick s_i and set
  c_{i+1} = H(T, s_iG + c_iP_i, s_iB_t + c_iI, s_iB_e + c_iJ). Close with
  s_π = α − c_π x_π. Output σ = (c_1..c_n, s_1..s_n, I, J).
- Verify: recompute every link c_{i+1} from (c_i, s_i) and compare with the stored c_{i+1}
  for all i (equivalent to closing the ring from c_1).

### B.2 What it is

For each ring member i, let Σ_i be the three-base Chaum–Pedersen Σ-protocol for
P_i = xG ∧ I = xB_t ∧ J = xB_e (one witness, shared challenge and response). The
signature is exactly the Abe–Ohkubo–Suzuki 1-out-of-n construction (Abe, Ohkubo and
Suzuki 2002, DOI 10.1007/3-540-36178-2_26) applied to Σ_1, …, Σ_n, made non-interactive
with Fiat–Shamir over the full statement T. It is the LSAG construction of Liu, Wei and
Wong (2004) with two key images that share the witness, not CLSAG: there is no
aggregation coefficient. Consequently it proves knowledge for the relation
R_link = { ((R, I, J), (π, x)) : P_π = xG ∧ I = xB_t ∧ J = xB_e }.

### B.3 Properties and proofs

**B3.1 Knowledge soundness (used by Lemma 3, R_cons).** From any adversary that outputs
an accepting σ with probability ε after q_H queries to H, the general forking lemma
(Bellare–Neven 2006: rewind at the hash query that closes the ring, answer it afresh)
yields
two accepting signatures with the same T and the same first message at some index i
but c_i ≠ c'_i. Then x = (s_i − s'_i)/(c'_i − c_i) satisfies P_i = xG, I = xB_t and
J = xB_e. Success probability ≈ ε²/q_H.

**B3.2 Unforgeability.** An adversary that corrupts some ring members and outputs an
accepting signature on a fresh (μ, ρ_t, ρ_e) with a key image of an uncorrupted member
i yields log_G P_i by B3.1, contradicting DL. Its signing oracle is simulated without
secrets: program H_p(ρ) = r_ρ G (so x·H_p(ρ) = r_ρ P is computable from P) and
program H with the HVZK simulator of the closing step.

**B3.3 Linkability (round scope, V2).** An adversary holding k ring secrets cannot output
k+1 accepting signatures under the same ρ_t with pairwise distinct round key images I.
Extract from each (B3.1): each gives x with I = xB_t and xG ∈ R. Distinct I give distinct
x (B_t ≠ 0 and 𝔾 has prime order), so the adversary knows k+1 distinct ring secrets,
one of them uncorrupted ⇒ DL. **[check]** Extracting from k+1 signatures uses the
multi-forking argument of Liu–Wei–Wong; the loss grows with k.

**B3.4 Non-slanderability.** An adversary that corrupts every member except h, and gets
h's signatures on any scopes it chooses, cannot output an accepting σ* (not an oracle
answer) whose round key image is h's for that scope (I* = x_h·H_p(ρ_t*)), or whose
epoch key image is h's (J* = x_h·H_p(ρ_e*)). Extract (π, x) from σ*: I* = x·B_t* and
I* = x_h·B_t* give x = x_h (prime order), so the adversary computed x_h ⇒ DL. The
oracle is simulated as in B3.2. Because ristretto255 has no cofactor, the Monero 2017
key-image malleability (adding a small-order component to I) has no analogue.
Code check: `test_honest_key_image_cannot_be_moved_onto_another_signature`.

**B3.5 Anonymity with epoch linkability — the definition this protocol needs.**
Textbook ring-signature anonymity says no two signatures can be told apart. That is
false here by design: all of a client's signatures in one epoch carry the same J. The
definition below allows exactly that linking and nothing more.

*Game Anon-EL.* The game follows the game-based anonymity definitions of Bender, Katz
and Morselli (2009): adversarially corrupted members, a signing oracle, and a challenge
on two honest members. It adds one restriction for epoch linkability. The challenger
generates all keys and gives the adversary the ring and
the secrets of any members it asks to corrupt, plus a signing oracle Sign(i, μ, ρ_t, ρ_e)
for uncorrupted i. At the challenge the adversary picks two uncorrupted members a, b,
a message and scopes (ρ_t*, ρ_e*) such that **neither a nor b is ever queried (before or
after) under ρ_t* or ρ_e***. The challenger flips β and returns Sign(a or b, μ*, ρ_t*,
ρ_e*). The adversary wins if it guesses β. Signatures of a and b under all other scopes,
including other epochs, are allowed.

*Claim.* Adv^{Anon-EL} ≤ 2·n·q_{H_p}·Adv^{DDH} + negl.

*Proof.* (H1) Simulate every signature with programmed oracles (H_p(ρ) = r_ρ G for
ρ ≠ ρ_t*, ρ_e*; HVZK simulator for the ring). Statistically close. (H2) Flip β at the
start, guess the ring index that the adversary will name as the β-th challenge member
(factor n; abort on a wrong guess or if that member is corrupted) and which H_p query is
ρ_t* (factor q_{H_p}), and embed a DDH instance (G, X, Y, Z) with X as that member's
public key, H_p(ρ_t*) = Y and I* = Z; do the same for J* with a second
instance (re-randomised). Every other key image of a or b is r_ρ·P, computable without
the secret. If Z = xY the view is real; if Z is uniform, I* and J* are uniform points
independent of β, and the simulated ring part is independent of β. Two hybrids, each
bounded by Adv^{DDH}. ∎ **[check]** the factor-n guess is the standard
loss for adaptively chosen challenge members; it is polynomial (n = 50).

*Corollary (cross-epoch unlinkability).* Take ρ_e* to be a new epoch in which neither a
nor b has signed. The adversary sees a's and b's tags in earlier epochs (oracle answers)
and cannot tell whose the new epoch tag is: "X7 in epoch 0" cannot be linked to "Q2 in
epoch 1".

*What the definition does not cover (by design).* Within one epoch all signatures of a
client share J and can be linked; this is the leakage stated in the paper's
anonymity theorem. **[check]** Whether a reviewer prefers a simulation-based definition
with an explicit leakage function instead of the game-based restriction above.

*What no linkable ring signature can give.* Bender, Katz and Morselli's strongest notion,
anonymity against full key exposure, hands the adversary every secret key. No linkable
scheme meets it: with x_a the adversary computes x_a·H_p(ρ_t*) and compares it with the
challenge key image. Anon-EL therefore keeps the challenge members' keys secret, which
is the standard setting for linkable ring signatures.

### B.4 Why the code change was needed

Before 2026-12-10 the hash input was (digest(R), μ, I, J), without ρ_t, ρ_e or the
bases. A signature still failed under other scopes, because the bases enter every
s_iB + c_iI term, but the reduction above treats σ as a strong-Fiat–Shamir proof, which
must hash the whole statement (Bernhard, Pereira and Warinschi 2012). The scopes and
bases are now in T, length-prefixed.

---

## References used here

All five were checked against the publisher or IACR records on 2026-12-10.

- M. Abe, M. Ohkubo, K. Suzuki. 1-out-of-n signatures from a variety of keys.
  ASIACRYPT 2002, LNCS 2501, pp. 415–432. DOI 10.1007/3-540-36178-2_26.
  *Used for:* the construction (B.2).
- J. K. Liu, V. K. Wei, D. S. Wong. Linkable spontaneous anonymous group signature for
  ad hoc groups. ACISP 2004 (`liu2004lsag`). *Used for:* key images; multi-extraction
  in linkability (B3.3).
- M. Bellare, G. Neven. Multi-signatures in the plain public-key model and a general
  forking lemma. ACM CCS 2006, pp. 390–399. DOI 10.1145/1180405.1180453.
  *Used for:* extraction by rewinding at an arbitrary oracle query (B3.1, Part A).
- A. Bender, J. Katz, R. Morselli. Ring signatures: stronger definitions, and
  constructions without random oracles. J. Cryptology 22(1):114–138, 2009 (extended
  abstract TCC 2006). DOI 10.1007/s00145-007-9011-9. *Used for:* the style of the
  anonymity game and the full-key-exposure remark (B3.5).
- D. Bernhard, O. Pereira, B. Warinschi. How not to prove yourself. ASIACRYPT 2012
  (`bernhard2012pitfalls`). *Used for:* why the whole statement is hashed (B.4).

Removed from the earlier draft: Pointcheval–Stern 2000, superseded here by the general
forking lemma (the manuscript keeps it for Lemma 1's Schnorr-type proofs).
