# JANUS-FL — Formal Security Analysis

Status: draft for the manuscript's security section, 2026-12-05. Every
theorem below is stated for the protocol **as implemented in this
repository after the 2026-12-05 fixes** (strong Fiat–Shamir, R_cons
rewrite, wraparound weights after commitment, `n_tests = 40`). Each
statement names the code that realises it. Proofs are reductions to
standard assumptions, written at the level of detail of a journal
security section (games and reduction steps), not machine-checked.
Items marked **[expert check]** use a construction that is not a
verbatim published scheme and should be read by a cryptographer before
submission.

Dropped from the earlier plan (ARCHITECTURE.md §8), by decision of
2026-12-04: differential privacy (old T12), not claimed. Sampling
integrity (old T11) was dropped on 2026-12-04 and is **back** since
2026-12-06 as Theorem 11: R_cons now publishes and proves the round's VRF
point, and V6 checks the update against the sampling bit.

---

## 1. Model

**Entities.** Clients `C_1..C_n` (n = 50) with long-term keys
`(sk_k, pk_k = sk_k·G)`; the ring `R = (pk_1..pk_n)`; aggregation server
`S`; trace committee of `n_c = 10` key holders with threshold `t = 7`
holding Shamir shares of `sk_trace`, `PK_trace = sk_trace·G` (dealer-free
Pedersen DKG, `crypto/dkg.py`); an administrator `Adm` who proposes
committee rosters; a 3-hop mix cascade (`crypto/mixnet.py`,
`fl/anon_transport.py`); a public bulletin board `BB`.

**Adversary.** Static, probabilistic polynomial time. Unless a theorem
says otherwise it may corrupt `S`, `Adm`, up to `t − 1 = 6` key holders,
up to 2 of the 3 mix nodes, and any set of clients other than the honest
clients the theorem is about. `S` is fully malicious (it may deviate,
choose `σ_t`, reorder, drop and inject messages). Network timing is
outside the model (§8).

**Notation.** `G` the ristretto255 group of prime order `L ≈ 2^252`
(RFC 9496), `G` its base point, `H` the second Pedersen generator.
`H_p(·)` hashes to the group. `ρ_t`, `ρ_e` are the public round and epoch
scopes. `Com(v; r) = v·G + r·H`.

**Assumptions.**
- (DL) discrete logarithm and (DDH) decisional Diffie–Hellman are hard in
  ristretto255.
- (ROM) `H_p`, the Fiat–Shamir hash (SHA-512, `crypto/ristretto.py::
  fiat_shamir_challenge`) and the wraparound-seed hash are random oracles.
- (PRG) AES-256-CTR keyed by SHA-256 of the seed is a PRG
  (`crypto/prg.py`), as in Bonawitz et al. [bonawitz2017secagg].
- (KA) X25519 key agreement is secure (pairwise mask secrets,
  `fl/round_loop.py::precompute_pairwise_secrets`).
- (PKE) libsodium's sealed box (X25519 + XSalsa20-Poly1305) is IND-CCA2
  (mix-layer encryption).
- (JL) the sparse ±1 projection of density 1/3 [achlioptas2003] is a
  Johnson–Lindenstrauss embedding: for a fixed vector `q` independent of
  the seed, `‖Πq‖² ∈ (1 ± ε)‖q‖²` except with probability `δ_JL(m, ε)`.
- (EXCH) for T9 only: an honest client's per-round norm ratio
  `‖q‖/B_t` is distributed as the server root-set ratios used to
  calibrate `θ` (an assumption about the data, not about cryptography).

---

## 2. Building blocks

### Lemma 1 (Σ-protocols under strong Fiat–Shamir)
The following are 3-move public-coin protocols that are complete,
2-special-sound and special honest-verifier zero-knowledge (SHVZK):
Schnorr [schnorr1991]; the AND-composition over a common witness;
Maurer's linear-relation protocol for several witnesses
[maurer2009unifying]; the CDS OR-composition [cramer1994partial]; the
Chaum–Pedersen equality-of-discrete-logs proof [chaum1992wallet]; and
the square proof of `crypto/norm_proof.py::prove_square` (knowledge of
`(y, r_y, r_c)` with `C_y = Com(y; r_y)`, `C_c = Com(y²; r_c)`; special
soundness: two accepting transcripts with challenges `e ≠ e'` give
`y = (u−u')/(e−e')`, `r_y`, and `r_c` from check (ii)).

All are compiled with Fiat–Shamir **including the statement** (bases,
public points and commitments) in the hash
(`crypto/schnorr_nizk.py`, `crypto/norm_proof.py`, since 2026-12-05).
In the ROM the result is a NIZK proof of knowledge: zero-knowledge by
programming the oracle with the SHVZK simulator, knowledge-soundness by
the forking lemma [pointcheval2000forking] with extraction loss
`≈ q_H` per extracted proof.

*Why the statement must be hashed.* With weak Fiat–Shamir (statement
omitted, the repository's behaviour before 2026-12-05) a prover who may
pick the statement after the challenge forges: choose `s`, `R_i`, set
`c = H(B_i, R_i)` and `P_i = c^{-1}(s·B_i − R_i)`. This is the pitfall of
[bernhard2012pitfalls]; `tests/test_strong_fiat_shamir.py` reproduces the
forgery and checks it now fails.

### Lemma 2 (dual-scope linkable ring signature) **[expert check]**
`crypto/clsag.py` is an LSAG-type ring signature [liu2004lsag] with two
key images per signature, `I_t = sk·H_p(ρ_t)` and `P_e = sk·H_p(ρ_e)`,
and the ring hashed into every challenge. Each ring step proves, with one
shared challenge, `L_j = r_j·G + c_j·pk_j`, `R^t_j = r_j·H_p(ρ_t) + c_j·I_t`,
`R^e_j = r_j·H_p(ρ_e) + c_j·P_e`.

- *Unforgeability / knowledge.* By the forking-lemma argument for LSAG
  [liu2004lsag], an accepting signature yields an index `π` and a scalar
  `x` with `pk_π = x·G`, `I_t = x·H_p(ρ_t)` and `P_e = x·H_p(ρ_e)` (the
  three equations at step `π` share the response and challenge). Hence
  under DL no signature can be produced for a ring of honest keys only.
- *Scoped linkability.* For fixed `ρ_t`, the map `sk ↦ sk·H_p(ρ_t)` is
  injective, so two accepting signatures by the same key in round `t`
  carry the same `I_t` (V2, `fl/server.py::check_V2_no_double_submission`).
- *Anonymity.* The view of a signature by `sk_a` vs `sk_b` differs only in
  `(I_t, P_e)`. Given `pk_a, pk_b` and random-oracle points
  `H_p(ρ_t), H_p(ρ_e)`, the tuple `(G, pk, H_p(ρ), sk·H_p(ρ))` is a DDH
  tuple; a hybrid over the two scopes (and over all rounds and epochs the
  adversary observes, `Q_s` scopes in total) bounds the advantage by
  `2·Q_s·Adv^DDH + negl`, with the ring-step simulation as in LSAG.
  Across epochs `P_e` changes, so pseudonyms are unlinkable across
  epochs; within an epoch all submissions by one key share `P_e`
  **by design** (this is what accumulates evidence, N8).

The construction is a two-tag variant of LSAG, not a verbatim published
scheme. The argument above follows the LSAG proofs and CLSAG's
treatment of multiple key images [goodell2019clsag]; a full proof in the
CLSAG security model (including the non-slanderability game) should be
checked by an expert.

### Lemma 3 (R_cons soundness and zero-knowledge)
`crypto/r_cons.py` proves, with Maurer's protocol over witnesses
`(sk, e)`, the statement

```
I_t = sk·H_p(ρ_t),   P_e = sk·H_p(ρ_e),   c1 = e·G,   c2 = sk·G + e·PK_trace,
Γ_t = sk·H_vrf(α_t)
```

where `(I_t, P_e)` are the **submission's own ring-signature key images**
and `(c1, c2)` its **escrow ciphertext** (`fl/server.py::
check_V4_consistency` takes all four from the submission, none from the
proof), under a transcript binding `c_k` and the masked-vector hash.
By Lemma 1 an accepting proof yields `(sk, e)` satisfying all four
equations, so `Dec_{sk_trace}(c1, c2) = sk·G`. Combined with Lemma 2,
the `sk` behind `I_t` is the secret key of the ring member `π`; hence

> an accepted submission's escrow decrypts to the public key of the ring
> member who produced its signature.

Zero-knowledge: the simulator outputs the five commitment points and two
responses; besides them only `Γ_t` is on the wire, which is
DDH-pseudorandom exactly like the key images (Lemma 2's argument with a
third scope), so no public key is
(`tests/test_r_cons_consistency.py::test_the_proof_carries_no_public_key`,
`test_vrf_tag_is_proven_and_gives_the_clients_own_sampling_bit`).

*Correction recorded.* Before 2026-12-05 the R_cons object carried
`pk = sk·G` and the VRF point in the clear and V4 checked it against the
proof's own copies of the key images; that version de-anonymised every
submission and did not bind the escrow. The theorems below hold for the
current version only.

### Lemma 4 (hidden-sketch norm proof with wraparound tests)
For each client, phase 2 commits `C_{y_i} = Com(y_i; r_i)` and
`C_{y_i²}` for an `m`-coordinate integer sketch `y = Π_{σ_t} q`, proves
each square relation (Lemma 1), opens `Σ_i C_{y_i²}` to the public
`v ≤ ⌊B_t²·m·density⌋` (V3), and runs `n_tests` wraparound tests: public
±1 weight vectors `w^(j)` derived from `H(σ_t, transcript, C_{y_1..y_m})`
(`crypto/norm_proof.py::wraparound_seed`), each with a bit-decomposition
range proof that `⟨w^(j), y⟩ + W ∈ [0, 2^{n_bits})` for the public window
`W = m·⌈d·density⌉·2^{quant_bits−1}`, bound to the `C_{y_i}` by a Schnorr
proof.

Claim. Let `ȳ` be the centered representative of `y` in
`(−L/2, L/2]^m`. If some `|ȳ_i| > W`, then for weights sampled after the
commitments, each test passes with probability at most 1/2 (pair each
`w` with `w` flipped at `i`; the two sums differ by `2ȳ_i`, and both lie
in `[−W, W]` only if `|2ȳ_i mod L| ≤ 2W`). Hence a prover that tries `Q`
re-randomised commitment sets passes all tests with probability at most
`Q·2^{−n_tests}`. With `n_tests = 40` and the honest window, every
accepted sketch satisfies `‖ȳ‖_∞ ≤ W` except with that probability, so
`m·W² < L/2` and `v = Σ ȳ_i²` holds over the integers (no reduction
mod L).

Remaining edge case **[expert check]**: coordinates `ȳ_i ≡ δ/2 (mod L)`
for odd `δ` (i.e. `|ȳ_i| ≈ L/2`) evade the flip argument; four such
coordinates keep every weighted sum and `Σ y_i²` integral and small.
They contribute only `Σδ_i²/4` to `v` and `Σ±δ_i/2` to the aggregate
sketch, both bounded by the window, so they cannot hide a large update;
a full proof should state this case explicitly.

*Correction recorded.* With weights derived from `σ_t` alone (before
2026-12-05) a client knowing the weights in advance could place a pair of
coordinates `X, X` with opposite weights and `2X² ≡ s (mod L)` for small
`s`; every V3 check passed with `|X| ≈ 2^250`
(`tests/test_f7_norm_proof.py::test_wraparound_attack_passes_if_weights_are_known_in_advance`).

---

## 3. Confidentiality of updates

**Theorem 1 (update confidentiality, with explicit leakage).** Against an
adversary corrupting `S` and at most `n − 2` clients, the view of a round
can be simulated given only the leakage

```
L_conf = ( Σ_{k∈A} q_k ;  v_k for every submission ;  B_t ;  accept/reject
           of every submission ;  partial sums Σ_{k∈G} q_k for every F7f
           group G with |G| ≥ 4 that a failed F7e check produces )
```

where `A` is the accepted set.

*Proof (sketch).* Hybrids. (H1) Replace pairwise mask seeds between
honest clients by random (KA). (H2) Replace honest pairwise masks and
self masks by uniform vectors over `Z_{P_MASK}` (PRG); now each honest
masked vector is uniform subject to the sum constraint, exactly as in
[bonawitz2017secagg], and unmasking reveals only `Σ_{k∈A} q_k`
(Shamir secrecy of self-mask shares held by `< t_sa` corrupted parties).
(H3) Pedersen commitments `c_k`, `C_{y_i}`, `C_{y_i²}` are perfectly
hiding: replace by commitments to 0. (H4) Replace every NIZK (square,
range, wraparound bindings, R_cons) by its simulation (Lemma 1, ROM).
The masked blinding vector `ρ_{k,i} = r_{k,i} + masks` (F7e) is uniform
by the same PRG argument. What remains is `L_conf`: `v_k` is public by
design (the V3 bound is checked on it), and F7f's subgroup reconstruction
reveals the partial sum of each localised group, bounded below by
`min_group_size = 4` (`crypto/norm_proof.py::partition_group`). □

Code: `crypto/secagg.py`, `crypto/prg.py`, `crypto/norm_proof.py`,
`fl/server.py::run_round`, `fl/client.py`.

---

## 4. Anonymity, linkability

**Theorem 2 (anonymity of accepted submissions).** Consider two honest
clients `a, b` and a challenge round in which one of them, chosen by a
bit `β`, submits update `q^*` (both choose `q^*` if sampled, both submit
a dummy otherwise). Against an adversary corrupting `S`, `Adm`, up to
`t − 1` key holders, up to 2 of 3 mix nodes and any other clients, and
seeing all public and server-side data, `|Pr[β' = β] − 1/2|` is at most

```
2·Q_s·Adv^DDH  +  Adv^{IND-CPA}_{ElGamal, PK_trace}  +  Adv^{ZK}_{R_cons, norm, range}
  +  Adv^{IND-CCA2}_{sealed box}  +  negl
```

provided the challenge submission is **accepted**, no F7f bisection
involves it, and both `a` and `b` are in the same epoch-pseudonym state
(neither has been opened).

*Proof (sketch).* (G1) Replace the escrow by an encryption of `G`
(IND-CPA of ElGamal under `PK_trace`; the adversary holds at most `t − 1`
shares, so by DKG secrecy [gennaro2003applications] it learns nothing of
`sk_trace` beyond `PK_trace`). (G2) Simulate R_cons and the norm proofs
(Lemma 3, Lemma 1). (G3) Replace `(I_t, P_e)` by random group elements
(Lemma 2, DDH hybrid). (G4) The cascade: with one honest mix node, which
peels its layer and applies a uniform shuffle, the order and timing-free
content of fixed-size cells leaving it is independent of which input
was whose (IND-CCA2 of the layer encryption; equal cell counts and
sizes per client, `fl/anon_transport.py::send_batch`). In G4 the
challenge submission is independent of `β`. □

**Explicit leakage outside the theorem's conditions** (all stated in the
paper):
1. *Within an epoch*, all submissions of one client are linked by `P_e`
   (by design, N8).
2. *Rejected or dropped submissions.* Cancelling the pairwise masks of a
   submission outside the accepted set requires the accepted clients to
   release the seeds they share with that submission's author, so the
   server learns the identity set of excluded authors. For a rejected
   submission this de-anonymises its author outside the committee's
   threshold. V1–V4 rejections are cryptographic proofs of misbehaviour
   (no false positives against honest clients), so the paper frames this
   as accountability for provably invalid submissions; dropouts reveal
   only that they dropped, not any content.
3. *F7f bisection* (only after a failed F7e check) localises a fault to
   a client group of size ≥ 4 known by identity.
3a. *Cohort.* `Γ_t` is public, so the server learns which ANONYMOUS
   submissions of a round are sampled (and the cohort size), never whose
   they are. The tag changes every round, so this links nothing across
   rounds beyond what `P_e` already links within an epoch.
4. *Network timing* between hops is not modelled (§8).

*How the paper frames leakages 1 and 2* (see `paper/related_work.md`
§2.4). Leakage 1 is the price of N2: statistical evidence can only
accumulate under a pseudonym that persists across rounds; the epoch
length is the dial, and a one-round epoch makes honest rounds unlinkable
(VeilFL's choice, which can then act only on faults proved outright).
Leakage 2 is shared by every pairwise-mask design (SecAgg, WhiteCloak);
it exposes only clients whose submissions were proven invalid, and
avoiding it requires two non-colluding servers, the assumption JANUS-FL
avoids.

**Theorem 3 (scoped linkability, V2).** Two accepted submissions in the
same round with the same signing key carry the same `I_t` and the second
is rejected. *Proof:* Lemma 2 (knowledge + injectivity). □

**Residual anonymity.** After `o` openings in an epoch the anonymity set
of every remaining accepted submission is the ring minus the opened keys;
`H(T) = log₂(n − o)` bits (`fl/trace.py::residual_anonymity_bits`).

---

## 5. Integrity of inputs and of the aggregate

**Theorem 4 (input validity).** Let `C ⊆ A` be the corrupted clients
accepted in a round in which F7e passes. Then, except with probability
`ε_4 = Q·2^{−n_tests} + δ_JL + negl`,

```
‖ Π_{σ_t} Σ_{k∈C} q_k ‖₂  ≤  |C| · √v_max,     v_max = ⌊B_t²·m·density⌋,
```

and for each corrupted client `k` that is the only corrupted client in
`A`, `‖q_k‖₂ ≤ (1+ε)·B_t`.

*Proof (sketch).* By Lemma 4 each accepted `y_k` has integral `v_k ≤ v_max`,
so `‖y_k‖ ≤ √v_max`. F7e (`crypto/norm_proof.py::verify_aggregate_sketch`)
checks, coordinate by coordinate and exactly, that `Σ_{k∈A} y_k = Π Σ_{k∈A} q_k`
(binding of the per-coordinate Pedersen commitments and of the
pairwise-masked blinding sums). Honest clients have `y_k = Π q_k`, so
`Σ_{k∈C} y_k = Π Σ_{k∈C} q_k`; the triangle inequality gives the first
bound. With a single corrupted client, `y_k = Π q_k`. The seed `σ_t` is
revealed after `c_k` (which binds the masked vector by its signed hash,
F7a), so `q_k` is fixed independently of `Π` and the JL assumption gives
`‖q_k‖ ≤ (1+ε)‖Π q_k‖/√(m·density)` normalisation as in
`crypto/sketch.py::int_sketch_norm_sq_bound`. □

*What is not claimed.* A coalition can redistribute norm among its
members (the bound is on the coalition's sum); when F7e fails the round
aborts and F7f bisects. The JL guarantee needs `Π` independent of `q`:
`S` chooses `σ_t` but commits to `H(σ_t)` before the round, so `S` cannot
adapt `Π` to a client's update; a malicious `S` colluding with clients
could, which is outside Theorem 4 (it would need `S` to help a poisoner).

**Theorem 5 (aggregation binding, V5).** If V5 passes, the published sum
value equals `Σ_{k∈A} digest_{ρ_t}(x_k)` of exactly the masked vectors
whose authors committed `c_k`, `k ∈ A`; no masked vector can be added,
removed or replaced by `S` without breaking Pedersen binding (DL).
*Proof:* `Π_{k∈A} c_k = Com(Σ digest_k; Σ r_k)`; an alternative opening
yields a DL relation between `G` and `H`. □

*What is not claimed.* V5 binds the masked inputs, not the unmasking
step. F7e additionally binds the unmasked aggregate's sketch to the
clients' committed sketches, so a server that subtracts wrong mask
material is detected unless its error lies in `ker Π_{σ_t}`; because the
server knows `σ_t` in advance it can choose such an error. Full
verifiability of the unmasked aggregate needs the unmasking material to
be posted to `BB` (it is safe to publish under Bonawitz's model) so any
party can recompute the aggregate; the harness passes it to the server
function and does not post it. Stated as a limitation.

---

## 6. Traceability

**Theorem 6 (traceability soundness).** Every accepted submission's
escrow, opened by any `t` honest-or-verified partial decryptions,
yields the public key of the ring member who signed it.
*Proof:* Lemma 3 (R_cons soundness) + Lemma 2 (key-image knowledge) +
ElGamal correctness + Lemma 1 for the Chaum–Pedersen partials. □

**Theorem 7 (non-frameability).** An adversary corrupting `S`, `Adm`,
`t − 1` key holders and any clients except an honest `h` cannot produce
an accepted submission whose opening names `pk_h`, except with
probability `Adv^{forge}_{ring} + Adv^{sound}_{R_cons} + negl`.
*Proof (sketch).* By Theorem 6 the opening of an accepted submission
names its signer. Naming `pk_h` therefore requires an accepting ring
signature whose extracted key is `sk_h`, contradicting DL (Lemma 2), or
an accepting R_cons proof for a false statement (Lemma 3). The
identity-laundering attack (escrow of `pk_h` attached to the attacker's
own update) is exactly the second case;
`attacks/a5_splice.py::run_attack` shows V4 rejects it and that without
R_cons the opening would name the victim. □

**Theorem 8 (verifiable, threshold opening).** (i) Fewer than `t` key
holders learn nothing about any escrowed key beyond what IND-CPA allows
(Shamir secrecy of `sk_trace` [shamir1979share], DKG secrecy
[pedersen1991threshold; gennaro2003applications]). (ii) A published
opening — `t` partials each with a Chaum–Pedersen proof against the
holder's Feldman-committed share [feldman1987vss] — that verifies
(`verifier/audit.py::independent_opening_reverification`) names the key
encrypted in the escrow: a corrupted partial is rejected by
Chaum–Pedersen soundness, so the combination is a correct decryption.
(iii) Any third party can re-run the check from `BB` data alone. □

**Theorem 9 (bounded false accusation) — statistical, assumption-
dependent.** Opening requires the accumulated norm-only evidence of an
epoch pseudonym to exceed `θ`, calibrated as the empirical `(1−α)`
quantile of simulated honest epoch totals from root-set norms
(`fl/evidence.py::calibrate_theta_from_norms`, α = 0.05). Under (EXCH),
`Pr[an honest client is opened in an epoch] ≤ α + ε_MC`, with `ε_MC` the
Monte-Carlo quantile error of `n_perm = 2000` resamples (DKW bound
`√(ln(2/η)/(2·n_perm))` with confidence `1−η`). (EXCH) can fail under
non-IID data; the measured false-opening count is reported instead of
relying on the bound alone (0 of 16 clean runs opened anyone,
`results/PAPER_RESULTS.md`).

**Theorem 10 (committee reconfiguration).** (i) A new roster is installed
only with valid Schnorr signatures [schnorr1991] of `t` distinct outgoing
members on the proposal (`crypto/committee.py::install_roster`); an
adversary holding `Adm` and `t − 1` members cannot install a roster
(EUF-CMA of Schnorr signatures in the ROM). (ii) Verifiable resharing
(`crypto/reshare.py`) gives the new members Feldman-checkable shares of
the same `sk_trace` (`PK_trace` invariant) [herzberg1995pss]. (iii) Old
shares become useless against the new sharing only if outgoing members
erase them (proactive model); this is an assumption, not enforced. □

**Theorem 11 (sampling integrity, V6).** Let `p` be the sampling rate.
For every accepted submission, its update is consistent with the
sampling bit `b = is_sampled(SHA-256(Γ_t), p)` of the ring member who
signed it: if `b = 0` the committed update is zero, and if `b = 1` it is
not the empty update -- except with probability
`Adv^{sound}_{R_cons} + ε_4 + negl`. No client can choose its bit.
*Proof (sketch).* By Lemma 3 (fifth equation) `Γ_t = sk·H_vrf(α_t)` for
the signer's `sk`, so `b` is the bit that signer's VRF gives it
(`crypto/vrf.py::evaluate` computes the same `Γ`); `Γ_t` is a
deterministic function of `sk` and the round, so it cannot be ground,
and `α_t` is fixed before the round. V6 (`fl/server.py::
check_V6_sampling`) rejects `b = 0, v ≠ 0` and `b = 1, v = 0`. With
`v = 0`, Lemma 4 gives an integral zero sketch, and `Π q = 0` for `q`
fixed before `σ_t` implies `q = 0` except with the JL failure
probability. □
*What is not claimed:* a sampled client that sends a tiny non-zero
update it did not train is not caught; no FL protocol can prove local
training happened (it would need a proof of training).

---

## 7. Mapping to novelty claims

| Claim | Supported by |
|---|---|
| N1 R_cons / identity laundering | Lemma 3, Theorems 6–7, `attacks/a5_splice.py` |
| N2 calibrated opening trigger | Theorem 9 (statistical, assumption stated) |
| N3/N8 accountability–anonymity budget, dual-scope tags | Lemma 2, Theorem 2 leakage (1), `H(T)` |
| N4 sketched norm proof | Lemma 4, Theorem 4 |
| N5 dealer-free threshold escrow, verifiable rotation | Theorems 8, 10 |
| N6 privilege separation | Theorems 1, 2 (server holds neither shares nor keys) |
| N9 anonymous channel constructed | Theorem 2 step G4; `fl/anon_transport.py` in the round loop |
| N10 publicly verifiable aggregation | Theorem 5 (inputs); unmasking verifiability is a stated limitation |
| N11 VRF self-sampling | Theorem 11 (server can neither choose nor identify the cohort; clients cannot lie about their bit) |

---

## 8. Not claimed (limitations section)

1. **Proof of training.** V6 enforces the sampling bit, but a sampled
   client can still send a small non-zero update it did not train for
   (common to all FL protocols).
2. **Differential privacy.** Disabled (`σ = 0`); no DP guarantee.
3. **Network timing.** The cascade hides order and content but not timing
   correlations; batching windows (`mixnet.window_ms`) are configured but
   the evaluation runs in one process.
4. **Excluded-submission identities** are revealed by unmasking (§4,
   leakage 2); F7f groups by identity (leakage 3).
5. **Unmasking verifiability** is not provided by V5 alone (§5).
6. **Proof sizes are linear** in the sketch size (§9 of ARCHITECTURE.md;
   `tools/proof_system_comparison.py`); a SNARK or Bulletproofs back end
   is an efficiency upgrade, not a security change.
7. **Dual-scope ring signature** and the Lemma 4 edge case are marked
   **[expert check]**.
