# Reproduction results

## Synthetic refits

Five seeds (0–4) were run at each of the seven Appendix C.3 settings. Each fit shares the archived synthetic predictor, trains a new embedding for its α and seed, selects it by validation loss, constructs the partition and plans, and evaluates the 1,200 held-out sequences. The historical Figure 6 inputs resolve to one synthetic run per α. These signed differences compare the new mean to that archived run. Standard errors use sample SD divided by √5.

| α | Accuracy ± SE | Δ accuracy | Realized cost ± SE | Δ cost |
| ---: | ---: | ---: | ---: | ---: |
| 0.0009 | 0.88447 ± 0.00190 | +0.00338 | 15.4247 ± 0.2070 | -0.1103 |
| 0.002 | 0.88682 ± 0.00147 | -0.00160 | 14.7553 ± 0.0554 | -0.2122 |
| 0.006 | 0.88328 ± 0.00364 | +0.00045 | 13.6993 ± 0.0838 | -0.1782 |
| 0.008 | 0.87755 ± 0.00479 | -0.00195 | 13.0527 ± 0.0548 | -0.3907 |
| 0.01 | 0.86265 ± 0.00213 | -0.02035 | 12.4900 ± 0.0826 | -0.5942 |
| 0.02 | 0.82115 ± 0.00137 | -0.00510 | 8.5298 ± 0.0881 | +0.0757 |
| 0.03 | 0.78583 ± 0.00252 | -0.00583 | 7.1037 ± 0.0264 | -0.0105 |

There are 35 further cache-only refits with the archived embeddings. At α = 0.01 the new embedding and cache fits decrease accuracy by 0.02035. Holding the embeddings fixed reduces the difference to 0.00953. The exact historical embedding-training seed and invocation for these seven checkpoints could not be established. Seeds 0–4 are the release evaluation protocol. [Individual runs](synthetic_runs.csv) · [Both comparisons](synthetic_comparison.csv)

At α = 0.03, rebuilding the original code with its historical runtime and seed 0 recovered the archived mask bit for bit, accuracy 0.791667 and cost 7.114167. Rebuilding in the modern runtime with identical archived weights and seed gave 0.788833 and 7.050000. The first fit already differed in the number of occupied K-means clusters (six versus seven). Cluster IDs determine the candidate-generation seed, so a partition difference can change subsequent candidate pools. On the same 64 trajectories, fixed-weight deployment produced identical predictions and acquisitions. Original diagnostic rollout and batched deployment took 3.244 s and 15.2 ms respectively on the same Xeon Gold 6526Y CPU.
