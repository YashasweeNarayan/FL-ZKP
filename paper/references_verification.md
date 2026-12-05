# Bibliography verification (2026-12-05)

Every DOI in `paper/references.bib` was resolved at Crossref (doi.org as fallback) with the
Claude Science `verify_dois` helper: **39 checked, 0 not found, 0 unverified, 0 retracted**,
and no correction or expression-of-concern notice on any record. Title, first author and year
of each record were compared with the intended work; all match.

| key | verdict | registry title | first author | year |
|---|---|---|---|---|
| bonawitz2017secagg | matches | Practical Secure Aggregation for Privacy-Preserving Machine Learning | Keith Bonawitz | 2017 |
| bell2020secagg | matches | Secure Single-Server Aggregation with (Poly)Logarithmic Overhead | James Henry Bell | 2020 |
| lycklama2023rofl | matches | RoFL: Robustness of Secure Federated Learning | Hidde Lycklama | 2023 |
| bunz2018bulletproofs | matches | Bulletproofs: Short Proofs for Confidential Transactions and More | Benedikt Bunz | 2018 |
| groth2016size | matches | On the Size of Pairing-Based Non-interactive Arguments | Jens Groth | 2016 |
| bootle2016efficient | matches | Efficient Zero-Knowledge Arguments for Arithmetic Circuits in the Discrete Log Setting | Jonathan Bootle | 2016 |
| liu2004lsag | matches | Linkable Spontaneous Anonymous Group Signature for Ad Hoc Groups | Joseph K. Liu | 2004 |
| rivest2001leak | matches | How to Leak a Secret | Ronald L. Rivest | 2001 |
| shamir1979share | matches | How to share a secret | Adi Shamir | 1979 |
| feldman1987vss | matches | A practical scheme for non-interactive verifiable secret sharing | Paul Feldman | 1987 |
| pedersen1991commit | matches | Non-Interactive and Information-Theoretic Secure Verifiable Secret Sharing | Torben Pryds Pedersen | n/a (proceedings; year from venue) |
| pedersen1991threshold | matches | A Threshold Cryptosystem without a Trusted Party | Torben Pryds Pedersen | n/a (proceedings; year from venue) |
| gennaro2007dkg | matches | Secure Distributed Key Generation for Discrete-Log Based Cryptosystems | Rosario Gennaro | 2006 |
| herzberg1995pss | matches | Proactive Secret Sharing Or: How to Cope With Perpetual Leakage | Amir Herzberg | 1995 |
| elgamal1985 | matches | A public key cryptosystem and a signature scheme based on discrete logarithms | T. Elgamal | 1985 |
| chaum1992wallet | matches | Wallet Databases with Observers | David Chaum | n/a (proceedings; year from venue) |
| schnorr1991 | matches | Efficient signature generation by smart cards | C. P. Schnorr | 1991 |
| cramer1994partial | matches | Proofs of Partial Knowledge and Simplified Design of Witness Hiding Protocols | Ronald Cramer | n/a (proceedings; year from venue) |
| fiat1986 | matches | How To Prove Yourself: Practical Solutions to Identification and Signature Problems | Amos Fiat | n/a (proceedings; year from venue) |
| micali1999vrf | matches | Verifiable random functions | S. Micali | n/a (proceedings; year from venue) |
| rfc9381 | matches | Verifiable Random Functions (VRFs) | S. Goldberg | 2023 |
| rfc9496 | matches | The ristretto255 and decaf448 Groups | H. de Valence | 2023 |
| chaum1981mix | matches | Untraceable electronic mail, return addresses, and digital pseudonyms | David L. Chaum | 1981 |
| danezis2009sphinx | matches | Sphinx: A Compact and Provably Secure Mix Format | George Danezis | 2009 |
| achlioptas2003 | matches | Database-friendly random projections: Johnson-Lindenstrauss with binary coins | Dimitris Achlioptas | 2003 |
| angelopoulos2023conformal | matches | Conformal Prediction: A Gentle Introduction | Anastasios N. Angelopoulos | 2023 |
| lecun1998mnist | matches | Gradient-based learning applied to document recognition | Y. Lecun | 1998 |
| cohen2017emnist | matches | EMNIST: Extending MNIST to handwritten letters | Gregory Cohen | 2017 |
| xu2020verifynet | matches | VerifyNet: Secure and Verifiable Federated Learning | Guowen Xu | 2020 |
| kairouz2021advances | matches | Advances and Open Problems in Federated Learning | Peter Kairouz | 2021 |
| wu2018groupnorm | matches | Group Normalization | Yuxin Wu | 2018 |
| he2016resnet | matches | Deep Residual Learning for Image Recognition | Kaiming He | 2016 |
| chaum1991group | matches | Group Signatures | David Chaum | 1991 |
| bootle2015accountable | matches | Short Accountable Ring Signatures Based on DDH | Jonathan Bootle | 2015 |
| campanelli2019legosnark | matches | LegoSNARK | Matteo Campanelli | 2019 |
| cao2021fltrust | matches | FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping | Xiaoyu Cao | 2021 |
| abadi2016dpsgd | matches | Deep Learning with Differential Privacy | Martin Abadi | 2016 |
| bellare1993ro | matches | Random oracles are practical | Mihir Bellare | 1993 |
| shao2025fedtracker | matches | FedTracker: Furnishing Ownership Verification and Traceability for Federated Learning Model | Shuo Shao | 2025 |

Entries without a DOI (checked against arXiv's API, 2026-12-05, or the IACR ePrint page):

| key | source checked | note |
|---|---|---|
| mcmahan2017fedavg | arXiv 1602.05629 (journal_ref: AISTATS 2017, PMLR 54) | matches |
| zhu2019dlg | arXiv 1906.08935 | venue NeurIPS 2019 |
| geiping2020inverting | arXiv 2003.14053 | venue NeurIPS 2020 |
| bagdasaryan2020backdoor | arXiv 1807.00459 | venue AISTATS 2020, PMLR 108 |
| blanchard2017krum | arXiv 1703.02757 | preprint title differs; published title used (NIPS 2017) |
| yin2018byzantine | arXiv 1803.01498 | venue ICML 2018, PMLR 80 |
| fang2020local | arXiv 1911.11815 | venue USENIX Security 2020 |
| fung2020foolsgold | arXiv 1808.04866 | preprint title differs; published title used (RAID 2020) |
| sun2019backdoor | arXiv 1911.07963 | preprint |
| caldas2018leaf | arXiv 1812.01097 | preprint (FEMNIST source) |
| gabizon2019plonk | IACR ePrint 2019/953 | preprint; proof size 9 G1 + 6 Fr used in tools/proof_system_comparison.py |
| goodell2019clsag | IACR ePrint 2019/654 | preprint; Crossref lookup returned a different paper (Triptych), so the ePrint record is cited |

For the no-DOI conference entries, the arXiv record confirms the paper and its authors; the
conference names, volumes and published titles were not read from a registry and should be
confirmed against the proceedings page before submission.

Added for the security analysis (Crossref `crossref_lookup`, 2026-12-05; title, first author and
year match the intended work):

| key | DOI | registry title | first author | year |
|---|---|---|---|---|
| pointcheval2000forking | 10.1007/s001450010003 | Security Arguments for Digital Signatures and Blind Signatures | Pointcheval | 2000 |
| maurer2009unifying | 10.1007/978-3-642-02384-2_17 | Unifying Zero-Knowledge Proofs of Knowledge | Maurer | 2009 |
| bernhard2012pitfalls | 10.1007/978-3-642-34961-4_38 | How Not to Prove Yourself: Pitfalls of the Fiat-Shamir Heuristic and Applications to Helios | Bernhard | 2012 |
| gennaro2003applications | 10.1007/3-540-36563-X_26 | Secure Applications of Pedersen's Distributed Key Generation Protocol | Gennaro | 2003 |
| dodis2005vrf | 10.1007/978-3-540-30580-4_28 | A Verifiable Random Function with Short Proofs and Keys | Dodis | 2005 |

The volume/page fields of these five and the conference names of the LNCS chapters were not read
from the registry; confirm against the publisher pages before submission.

Added 2026-12-06 (model-scale anchors for N7, and a close competitor found while searching):

| key | checked against | verdict |
|---|---|---|
| lu2026whitecloak | Crossref, DOI 10.14722/ndss.2026.230142 | matches (Lu, 2026, NDSS) |
| commey2026pqsbfl | arXiv 2505.01866 (journal_ref: Expert Systems with Applications 131449, 2026; DOI 10.1016/j.eswa.2026.131449 from the arXiv record, not resolved separately) | matches |
| mishra2026veilfl | arXiv 2611.01082 (31 Oct 2026, preprint) | matches; **close competitor -- must be discussed in related work** |

Added 2026-12-06 for the related-work section:

| key | checked against | verdict |
|---|---|---|
| hwang2013controllable | Crossref, DOI 10.1016/j.ins.2012.07.065 | matches (Hwang, 2013, Information Sciences 222:761-778) |
| talwar2024saa | Crossref, DOI 10.1145/3658644.3690224 | matches (Talwar, 2024, CCS, 2859-2873) |
| tsang2011nymble | Crossref, DOI 10.1109/TDSC.2009.38 | matches (Tsang, 2011, IEEE TDSC 8(2)) |
| garms2019selective | Crossref `crossref_lookup` -> 10.1007/978-3-030-17253-4_7 | matches (Garms, 2019); conference name from memory, confirm |
| rothblum2024pine | USENIX Security '24 program page and proceedings PDF (no DOI) | matches, pp. 6975-6992 |
| bell2023acorn | USENIX Security '23 program page; IACR ePrint 2022/1461 (no DOI) | matches, pp. 4805-4822 |
| talwar2022secrecy | arXiv 2202.10618 (search result) | exists; prior JL-based two-server norm estimation -- relevant to N4 |

**Still to resolve.** ARCHITECTURE.md's gap table names Veri-CS-FL, ZKP-FedEval and
CryptoFair-FL. No record for these was located in this pass; they must be found and verified,
or removed from the related-work table, before the manuscript cites them.
