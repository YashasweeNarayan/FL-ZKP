# Bound-rule results (median_clip)

These runs back the norm-bound rule merged from `bound-fix`. That rule sets the bound to 1.5 × the median of proven-sampled sketched norms, with client-side clipping and worst-case θ. Each file was copied unchanged from the branch named below, and each file's own `commit` field records the code it ran on.

| Folder / file | What it is | Results branch | Code commit |
|---|---|---|---|
| `t1_clean_10r/clean_medianclip_{tiny_cnn,small_resnet}_{mnist,femnist}.json` | T1: clean runs, 10 rounds, 4 configs | `results-clean-final-{config}` | 222f034 |
| `t3_parity_20r/clean_medianclip_tiny_cnn_mnist_r20.json` | T3: accuracy parity, 20 rounds | `results-clean-final-tiny-cnn-mnist` | 1d9f6ab |
| `t3_parity_20r/clean_medianclip_tiny_cnn_femnist_r20.json` | T3 | `results-clean-final-tiny-cnn-femnist` | 1d9f6ab |
| `t3_parity_20r/clean_medianclip_small_resnet_femnist_r20.json` | T3 | `results-clean-final-small-resnet-femnist` | 1d9f6ab |
| `t3_parity_20r/clean_medianclip_small_resnet_mnist_r20.json` | T3: rounds 15–19 resumed from the round-14 state; rounds 0–14 checked identical to the first run | `results-clean-final-small-resnet-mnist-r15` | c457cb2 |
| `t2_protocol_and_attacks/final_protocol_check_boundfix.json` | T2a: full-protocol check, 7 model-replacement attackers | `results-final-protocol-check-boundfix` | 1d9f6ab |
| `t2_protocol_and_attacks/boundfix_attack_{scale,noise,lowslow}.json` | T2b–d: bound-manipulation attacks, 10 of 50 attackers (low-and-slow: 25 rounds) | `results-boundfix-attack-{scale,noise,lowslow}` | 1d9f6ab |
| `t4_bound_rule_benchmark/bound_rule_benchmark_{config}.json` | T4: plaintext benchmark, 6 bound rules × 4 scenarios × 2 seeds, 20 rounds | `results-bound-rule-benchmark-{config}` | see note |
| `final_check_recheck/final_check_recheck_{config}.json` | Final-protocol check on the final code, all 4 configs: 7 model-replacement attackers, 4 rounds, mixnet on, every opening checked by the key holders against the public evidence board; plus the framing-server attack (A8) | `results-final-check-recheck-{config}` | 46f3ca1 |
| `evidence_old_bound/clean_corrected_*.json` | The previous rule (EMA of median+3·MAD over accepted norms) failing on clean runs: the reason for the change | `results-clean-corrected-{config}` | f71566e |

**Note on T4 small_resnet.** Both small_resnet T4 files record `f8a2e43` in their `commit` field because they resumed from checkpoints started on that commit. Runs 7–48 ran on `c457cb2`. The two commits differ only in the client clip loop, which this benchmark does not use, and in how a diverged run is recorded. Every non-diverging run therefore gives the same output on both.

**Initialisation.** Model weights are not seeded (data splits and protocol randomness are), so two runs of one notebook start from different weights. Example: the final check on tiny_cnn+MNIST reached 0.9732 at round 3 in T2a and 0.9659 in the re-run. Run-to-run variation is what the five headline runs per configuration measure.

**Reproducing.** The exact notebooks behind each file are in `notebooks/bound_fix/`, without the token. T1–T3 run through `fl/round_loop.py` with `configs/mvp_3day.yaml` (`norm_rule.rule: median_clip`). T4 runs through `baselines/bound_rule_benchmark.py`.
