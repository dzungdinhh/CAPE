# CAPE

**Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data**

Dzung Dinh, Boqi Chen, Yunni Qu, Marc Niethammer and Junier Oliva · NeurIPS 2026. [Paper](https://arxiv.org/html/2507.12412v3)

CAPE learns which measurements to acquire and when to acquire them. A masked predictor estimates the label from observations available by each visit. During training, CAPE scores candidate future measurement plans using prediction loss plus α times the cost of additional observations. A contrastive encoder groups partially observed trajectories with similar distributions of useful acquisitions. For each α and timepoint, CAPE partitions those embeddings and caches ranked plans per centroid.

At deployment, the nearest centroid supplies a plan. CAPE acquires the available features at the plan’s earliest selected visit, observes their values, embeds the updated trajectory, and replans. Skipped visits expire. An empty plan ends acquisition. The reported horizontal coordinate is the mean realized cost per sequence, including initial measurements.

**What you can reproduce.** A public clone regenerates all five Figure 6 panels from the archived numerical inputs and exactly replays the seven synthetic policies. Retraining produces a new estimate of the curve. The release includes clinical training and evaluation code and configs for all four tasks. Running those experiments requires authorized prepared splits. We independently refit every displayed ADNI, WOMAC and KLG point. For ILIADD we verified 23 archived deployments, rebuilt one cache and exercised both training stages. Across all four clinical tasks, 56 full-test replays matched the archived acquisitions and costs. [Verification results](results/README.md)

## Quickstart

From a Linux shell with Python 3.10, clone the release and install its CPU dependencies in an isolated environment.

```bash
git clone --branch release/neurips-2026 https://github.com/dzungdinhh/CAPE.git
cd CAPE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Generate all 8,000 sequences and evaluate the released α = 0.03 embedding and policy on the 1,200 held-out sequences.

```bash
python -m cape.synthetic && python -m cape.policy synthetic --alpha 0.03 --cache checkpoints/synthetic/policy_0.03.npz
```

Expected accuracy is **0.7916667** over 12,000 predictions and mean cost is **7.1141667**. Metrics print to the terminal and are written to `outputs/synthetic/embedding_2/seed_0/0.03/metrics.json`. Seven synthetic embeddings and their matching compact caches are included. Each cache records the weight-file hashes, α, seeds, initial mask and costs.

```bash
python -m unittest discover -s tests -v
python -m cape.figure --output outputs/figure6.png
```

## Figure 6

![Five panels comparing accuracy or AUROC against average realized acquisition cost on Synthetic, ADNI, WOMAC, KLG and ILIADD](figures/figure6.png)

The figure command renders every displayed method and all five all-features references from 160 archived operating points and five reference values. Figure 6 is by Dinh et al., distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original figure and caption](https://arxiv.org/html/2507.12412v3#A2.F6) · [Plot data](results/figure6.csv)

| Dataset | Lower-cost CAPE (cost, performance) | Higher-cost CAPE (cost, performance) | All-features performance |
| --- | ---: | ---: | ---: |
| Synthetic, accuracy | 7.114, 0.792 | 13.8775, 0.883 | 0.845 |
| ADNI, AUROC | 2.781, 0.747 | 12.013, 0.757 | 0.757 |
| WOMAC, AUROC | 8.673, 0.628 | 17.395, 0.622 | 0.683 |
| KLG, AUROC | 9.147, 0.815 | 33.758, 0.835 | 0.843 |
| ILIADD, AUROC | 16.672, 0.786 | 86.450, 0.846 | 0.882 |

The table includes the CAPE operating points cited in Table 1 and the endpoints displayed for ADNI. Archived Figure 6 uses a curated subset of the grid and several error-bar conventions. Its source rows do not establish five independent CAPE runs at every point. The new five-run synthetic curve reports the sample standard error for both coordinates. [Run counts, selection and verification](results/README.md)

For the standalone Synthetic panel, run `python -m cape.figure_synthetic`. [Synthetic panel inputs](results/figure6_synthetic.csv)

## Synthetic data and training

Digits are uniform on {0, 1, 2}. The label at each of ten visits is the cumulative sum of digits at positions with counter zero. Both features cost 1. The archived generator concatenates countdowns starting at **1 or 2**. Section 4.1 describes starts at **0, 1 or 2**. The default reconstructs the training, validation and test arrays used for Figure 6. For the process described in the text, run `python -m cape.synthetic --mode paper`, which writes a separate `data/synthetic-paper` directory.

The generator uses NumPy’s MT19937 (`RandomState(42)`), drawing a start and its entire chunk of digits together, then truncating at ten. The split uses contiguous generated row indices [0, 5600), [5600, 6800) and [6800, 8000). Both features use one scalar training mean and standard deviation. The regression tests check the worked example and SHA-256 of each archived split in row order. [Expected array checksums](tests/test_synthetic.py)

Rebuild one partition and cache with the released predictor and embedding, or fit all seven α-specific embeddings and caches with five seeds, sharing the archived masked predictor.

```bash
python -m cape.policy synthetic --alpha 0.03
python -m cape.curve
```

The full command uses seeds 0–4 and the Appendix C.3 grid in `configs/synthetic.json`. It writes an embedding, policy and held-out metrics per run to `outputs/synthetic-curve/run_*/` and writes `curve.csv` and `curve.png` in `outputs/synthetic-curve/`. To vary only the cache and partition seed, run `python -m cape.curve --fixed-embeddings --output outputs/fixed-embeddings`. Refit timings depend on hardware. The verification sweep ran independent jobs on NVIDIA L40S GPUs. CPU installation also supports training.

For a short end-to-end training run, `bash quickstart.sh` fits both models on subsets, builds a policy, and evaluates all 1,200 test sequences. The verified CPU smoke run reached accuracy 0.71650 at cost 9.87333. To train the masked predictor at full scale and use the resulting weights throughout a single run, use the following commands.

```bash
python -m cape.train predictor synthetic --seed 2 --output outputs/models/predictor.h5
python -m cape.train embedding synthetic --alpha 0.03 --seed 2 --predictor outputs/models/predictor.h5 --output outputs/models/embedding.h5
python -m cape.policy synthetic --alpha 0.03 --seed 0 --embedding-seed 2 --predictor outputs/models/predictor.h5 --embedding outputs/models/embedding.h5
```

To draw the verified five-run synthetic curve from the compact results, run `python -m cape.curve --plot results/synthetic_comparison.csv --output outputs/verified-curve`. Both error bars are standard errors across five fits.

The predictor selects by validation accuracy for Synthetic, positive-class precision–recall AUC for WOMAC, and validation ROC AUC for ADNI, KLG and ILIADD. The embedding selects the lowest validation contrastive loss. Cache construction then pools training and validation sequences, samples 5,000 random, sparse and structured plans per region, and retains the ten best after availability and expiration masking. Test target values enter metric computation. The historical OAI and ILIADD evaluators also use label availability to exclude visits after the last valid target. The source plotting pipeline’s historical selection rules are documented with the numerical results.

## Clinical experiments

Use prepared, authorized train, validation and test splits. If you have the harmonized ADNI file, combined OAI file or ILIADD v3 windows, `python -m cape.prepare` rebuilds the split files locally. The loader accepts three NPZ files named `train_data.npz`, `val_data.npz` and `test_data.npz`. Arrays are sequence × visit × feature in the original file order. Place the files under `data/<dataset>/` or pass `--data` to all three stages. Keep clinical checkpoints, policy caches, per-person predictions and acquisition traces in private storage. The public `results/` CSVs contain experiment-level statistics. [Access, split sizes and field definitions](DATA.md)

With the files from the preparation commands in DATA.md, these commands refit the CAPE points displayed in each panel. The ILIADD command reads its authorized `initial_masks.json` from the same directory as the splits.

```bash
python -m cape.clinical adni
python -m cape.clinical womac --data data/oai
python -m cape.clinical klg --data data/oai
python -m cape.clinical iliadd
```

For a single point, set `ADNI_SPLITS` or `KLG_SPLITS` to the authorized directory and run the corresponding command.

```bash
python -m cape.clinical adni --data "$ADNI_SPLITS" --alphas 0.003
python -m cape.clinical klg --data "$KLG_SPLITS" --alphas 0.006
```

Each command trains one masked predictor at seed 2, fits a separate embedding for each α and seed, and builds each cache on the training and validation splits. The seed membership follows the historical plot. ADNI averages three embedding seeds (1, 2 and 3) at each α. WOMAC and KLG have one embedding per point. ILIADD uses the one or two seeds recorded for that α. The command writes each policy and held-out metrics to `outputs/clinical/<dataset>/`, with mean AUROC, realized cost and the standard errors in `curve.csv`. A single run has no estimable between-run standard error. Use `--output` for a private destination or `--predictor` to share a locally fitted predictor across invocations. [Per-point seed membership](results/figure6_cape.csv)

For an Appendix C.3 setting outside the plotted window, use the same three stages individually. The following example fits KLG at α = 0.00075.

```bash
python -m cape.train predictor klg --data data/oai --seed 2 --output outputs/klg/predictor.h5
python -m cape.train embedding klg --data data/oai --alpha 0.00075 --seed 2 --predictor outputs/klg/predictor.h5 --output outputs/klg/embedding_0.00075.h5
python -m cape.policy klg --data data/oai --alpha 0.00075 --seed 0 --embedding-seed 2 --predictor outputs/klg/predictor.h5 --embedding outputs/klg/embedding_0.00075.h5
```

For a small training check, add `--epochs 1 --limit 128 --masks 8` to each training command. For deployment with an existing private policy, pass `--cache` and the corresponding predictor, embedding and seeds to `cape.policy`. [From-scratch and archive comparisons](results/README.md)

## Citation and license

```bibtex
@inproceedings{dinh2026cape,
  title = {Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data},
  author = {Dinh, Dzung and Chen, Boqi and Qu, Yunni and Niethammer, Marc and Oliva, Junier},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2507.12412}
}
```

The authors have yet to select a software license. Figure attribution and the clinical data providers’ access terms apply separately.
