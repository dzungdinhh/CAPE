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

At α = 0.03, rebuilding the original code with its historical runtime and seed 0 recovered the archived mask bit for bit, accuracy 0.791667 and cost 7.114167. Rebuilding in the modern runtime with identical archived weights and seed gave 0.788833 and 7.050000. The first fit already differed in the number of occupied K-means clusters (six versus seven). Cluster IDs determine the candidate-generation seed, so a partition difference can change subsequent candidate pools. Fixed-input scoring and deployment comparisons below isolate those stages from refitting.

## Fixed-input equivalence

Across 63 archived full-test runs, every final feature-by-visit acquisition mask and realized mean cost matched. The maximum absolute prediction difference was 1.79 × 10⁻⁷ and the maximum AUROC difference was 5.97 × 10⁻⁸. Run counts were Synthetic 7, ADNI 21, WOMAC 7, KLG 5 and ILIADD 23. The diagnostic includes two additional WOMAC α values outside the paper grid. [Per-run comparisons](archive_replays.csv)

On the same Intel Xeon Gold 6526Y CPU, we compared the original diagnostic runner and the release using the same 64 synthetic trajectories, weights and cache. All 2,665 unique candidate templates agreed. For 256 fixed candidates the maximum objective and future cross-entropy differences were 8.89 × 10⁻¹⁶. Incremental costs, the top ten plans, acquired masks and predictions matched. Median wall time after warmup (three timings) was 94.9 ms versus 44.7 ms for scoring, and 3.244 s versus 15.2 ms for deployment. The original rollout also records per-step diagnostics. These times cover the tested workload.

## Clinical reruns

### Independent model training

We trained a fresh predictor at seed 2 for each dataset, selected checkpoints on validation, trained a separate embedding for each α and seed, and rebuilt each cache at seed 0. The table covers every displayed ADNI, WOMAC and KLG operating point on its full original test split. ADNI shares its predictor across 21 embeddings and averages the three original embedding seeds at each α. Each OAI task uses one embedding per α at the resolved config seed 2. All 15 settings were fixed before evaluation. The GPU fits used TensorFlow 2.15.1, Keras 2.15.0, NumPy 1.26.4 and scikit-learn 1.7.2 on NVIDIA L40S GPUs. [Per-run AUROC and cost](clinical_refits.csv)

| Dataset | α | Runs | Archive AUROC → refit | Δ AUROC | Archive cost → refit | Δ cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ADNI | 0.07 | 3 | 0.74716 → 0.74858 | +0.00141 | 2.7808 → 2.8075 | +0.0267 |
| ADNI | 0.05 | 3 | 0.74789 → 0.75351 | +0.00562 | 2.8208 → 3.0158 | +0.1950 |
| ADNI | 0.01 | 3 | 0.75024 → 0.75916 | +0.00892 | 5.0183 → 5.0258 | +0.0075 |
| ADNI | 0.006 | 3 | 0.75004 → 0.76240 | +0.01235 | 6.2833 → 6.6600 | +0.3767 |
| ADNI | 0.003 | 3 | 0.75089 → 0.75735 | +0.00646 | 8.2558 → 8.5533 | +0.2975 |
| ADNI | 0.001 | 3 | 0.75649 → 0.76313 | +0.00664 | 11.2375 → 11.1242 | -0.1133 |
| ADNI | 0.0007 | 3 | 0.75717 → 0.75693 | -0.00024 | 12.0125 → 11.9033 | -0.1092 |
| WOMAC | 0.009 | 1 | 0.62769 → 0.61789 | -0.00980 | 8.6728 → 9.2064 | +0.5336 |
| WOMAC | 0.006 | 1 | 0.61748 → 0.62330 | +0.00582 | 10.3744 → 10.6531 | +0.2787 |
| WOMAC | 0.005 | 1 | 0.62201 → 0.61144 | -0.01056 | 11.2155 → 11.8188 | +0.6034 |
| WOMAC | 0.0025 | 1 | 0.62194 → 0.61946 | -0.00248 | 17.3950 → 18.4135 | +1.0185 |
| KLG | 0.006 | 1 | 0.81534 → 0.82766 | +0.01232 | 9.1473 → 9.7605 | +0.6132 |
| KLG | 0.005 | 1 | 0.81475 → 0.82768 | +0.01293 | 9.2312 → 10.0915 | +0.8603 |
| KLG | 0.0025 | 1 | 0.82526 → 0.83383 | +0.00857 | 13.0578 → 13.8440 | +0.7862 |
| KLG | 0.001 | 1 | 0.83492 → 0.84159 | +0.00668 | 33.7580 → 40.2456 | +6.4877 |

To investigate differences, we held the acquired measurements fixed and scored them with both predictors. The entries below are AUROC on the same test targets. ADNI averages the three embedding seeds. Changing the predictor alone can move AUROC even when realized cost is fixed.

| Dataset | α | Archived predictor, archived acquisitions | New predictor, archived acquisitions | Archived predictor, new acquisitions | New predictor, new acquisitions |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADNI | 0.003 | 0.75089 | 0.76162 | 0.75173 | 0.75735 |
| WOMAC | 0.009 | 0.62769 | 0.62369 | 0.61910 | 0.61789 |
| KLG | 0.006 | 0.81534 | 0.80562 | 0.81222 | 0.82766 |

At the high-cost KLG point (α = 0.001), mean realized cost increased from 33.7580 in the archive to 40.2456 in the full refit. Rebuilding the cache with both archived models gave 34.4610. Holding the archived embedding fixed and substituting the fresh predictor gave 39.3426. Holding the archived predictor fixed and substituting the fresh embedding gave 36.4430. Each build used the same splits, seed 0, K = 5 and 5,000 candidates per region. In this comparison, changing the predictor used to score plans produced the larger cost shift.

The WOMAC predictor uses two 32-unit hidden layers with 0.5 dropout after each, class-balanced training, 232 training masks per valid visit and five validation masks. The saved checkpoint and original training notebook identify positive-class validation PR-AUC as the selection metric. The exact training RNG state was unavailable. The final test score on the plot is ROC AUC.

The archived KLG predictor has two 32-unit hidden layers and no dropout. The surviving KLG predictor notebook saves a different dropout checkpoint. The original training invocation and initialization for the plotted KLG predictor remain unresolved. ILIADD verification covers full-test archive replay, a full cache refit using archived weights, and short training checks. A full from-scratch ILIADD training comparison remains unverified.

### Cache refits with archived weights

Each row below uses the specified archived model pair, original prepared training and validation splits, 5,000 candidate plans per region and the entire test split. Archive values refer to that same model pair. Both training entry points were also exercised on 128 authorized training and validation sequences per task for one epoch.

| Dataset | α | Embedding / cache seed¹ | Archive AUROC → refit | Archive cost → refit |
| --- | ---: | ---: | ---: | ---: |
| ADNI | 0.003 | 2 / 0 | 0.755337 → 0.756015 | 8.23750 → 8.48000 |
| WOMAC | 0.009 | 2 / 0 | 0.627690 → 0.630482 | 8.67279 → 8.64820 |
| KLG | 0.006 | 2 / 0 | 0.815338 → 0.813546 | 9.14732 → 9.04668 |
| ILIADD | 0.01 | 1 / 1 | 0.785646 → 0.783244 | 17.67150 → 17.20586 |

¹ For WOMAC and KLG, 2 is the resolved config seed. Their saved embeddings carry no independent seed identifier. The ADNI and ILIADD model tags explicitly identify their training seeds. On ILIADD the saved predictor widths are 64, 64, 3 and the embedding widths are 128, 128, 128, 128. Appendix C.3 describes hidden widths of 32 and 64. The configs follow the weights used for the plot.

## Historical Figure 6

The reconstructed figure matches the published PNG in every RGB pixel (10,195 × 1,956). All 25 displayed CAPE points matched means from identified per-run costs and metrics. Synthetic, WOMAC and KLG have one archived policy per point. ADNI averages embeddings 1, 2 and 3. ILIADD uses one or two completed runs as present in its plotting summary, including only seed 1 at α = 0.007. Initial masks on ILIADD vary by embedding seed and α. [Per-point membership](figure6_cape.csv) · [All panel inputs](figure6.csv)

The historical selection used summary test metrics for K in the selection scripts and fixed overrides for particular datasets. The released configs fix K in advance (100, 50, 50, 5, 100 in panel order). The historical builder clipped cost windows and removed selected baseline costs by rank. On ILIADD it also removed CAPE AUROC below 0.75 and ACO AUROC below 0.70. The five-run synthetic sweep uses every configured α. The clinical curve command uses every displayed α for the selected task. No new run was selected on test performance.

The archived error column reproduces the original drawing rule. DIME, RAS, ASAC, AS and DiFA use the supplied dispersion divided by √5. ACO retains its supplied dispersion. CAPE retains the supplied ADNI dispersion and the sample SD on ILIADD, with missing errors rendered as zero. The historical CSVs cannot substantiate a five-run standard error for every Figure 6 series. The black horizontal references are the archived all-features predictor metrics. [Figure 6](https://arxiv.org/html/2507.12412v3#A2.F6)
