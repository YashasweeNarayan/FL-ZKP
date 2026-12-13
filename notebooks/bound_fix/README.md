# Notebooks behind results/bound_fix/

These are the exact notebooks that produced the results in `results/bound_fix/`. Each file name ends in the commit it pins. The first cell checks out that commit and asserts it before anything runs.

The run copies had a GitHub token pasted in. Here that line is replaced by the standard hidden prompt (`_token = getpass(...)`), so running a notebook asks for a personal access token with push access. Nothing else differs from the copies that ran: the cells, their order and every other line are byte-for-byte the same.

| Notebook | Result file (in `results/bound_fix/`) |
|---|---|
| `RUN_T1_CLEAN_{config}__222f034` | `t1_clean_10r/clean_medianclip_{config}.json` |
| `RUN_T2_FINAL_CHECK__1d9f6ab` | `t2_protocol_and_attacks/final_protocol_check_boundfix.json` |
| `RUN_T2_ATTACK_{SCALE,NOISE,LOWSLOW}__1d9f6ab` | `t2_protocol_and_attacks/boundfix_attack_{scale,noise,lowslow}.json` |
| `RUN_T3_PARITY_{config}__1d9f6ab` | `t3_parity_20r/clean_medianclip_{config}_r20.json` |
| `RUN_T3_PARITY_SMALL_RESNET_MNIST_r00-14__1d9f6ab`, then `..._r15-19__c457cb2` | `t3_parity_20r/clean_medianclip_small_resnet_mnist_r20.json` (rounds 15–19 resumed from the round-14 checkpoint) |
| `RUN_T4_BENCH_TINY_CNN_{MNIST,FEMNIST}__f8a2e43` | `t4_bound_rule_benchmark/bound_rule_benchmark_tiny_cnn_{mnist,femnist}.json` |
| `RUN_T4_BENCH_SMALL_RESNET_{config}_runs01-06__f8a2e43`, then `..._runs07-48__c457cb2` | `t4_bound_rule_benchmark/bound_rule_benchmark_small_resnet_{config}.json` (resumes from the saved progress) |

Hardware: Kaggle GPU T4. Each notebook pushes checkpoints and results to its own results branch, named in the push cell (`CKPT_BRANCH`).
