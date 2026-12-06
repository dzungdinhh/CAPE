# CAPE

**Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data**

Dzung Dinh, Boqi Chen, Yunni Qu, Marc Niethammer and Junier Oliva · NeurIPS 2026. [Paper](https://arxiv.org/html/2507.12412v3)

CAPE learns which measurements to acquire and when to acquire them. A masked predictor estimates the label from observations available by each visit. During training, CAPE scores candidate future measurement plans using prediction loss plus α times the cost of additional observations. A contrastive encoder groups partially observed trajectories with similar distributions of useful acquisitions. For each α and timepoint, CAPE partitions those embeddings and caches ranked plans per centroid.

At deployment, the nearest centroid supplies a plan. CAPE acquires the available features at the plan’s earliest selected visit, observes their values, embeds the updated trajectory, and replans. Skipped visits expire. An empty plan ends acquisition. The reported horizontal coordinate is the mean realized cost per sequence, including initial measurements.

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
python -m cape.curve --plot results/synthetic_comparison.csv --output outputs/verified-curve
```

## Synthetic performance

![Synthetic accuracy versus realized cost for CAPE, six baselines and the all-features predictor](figures/figure6-synthetic.png)

Regenerate this panel with `python -m cape.figure`. It uses the original 33 plotted points and the all-features reference. The published five-panel figure is available in the paper. [Archived synthetic plot inputs](results/figure6_synthetic.csv) · [Figure 6, Dinh et al.](https://arxiv.org/html/2507.12412v3#A2.F6)

At α = 0.03, all 1,200 test trajectories reproduce the archived acquisitions. The five new embedding and cache fits give mean accuracy 0.78583 ± 0.00252 and mean cost 7.10367 ± 0.02642 (standard error). Run the command below to draw all seven operating points with standard errors. [Recorded runs](results/synthetic_runs.csv) · [Numerical comparison](results/synthetic_comparison.csv) · [The paper’s complete Figure 6](https://arxiv.org/html/2507.12412v3#A2.F6)

```bash
python -m cape.curve --plot results/synthetic_comparison.csv --output outputs/verified-curve
```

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

The predictor selects the checkpoint with the highest validation accuracy. The embedding selects the lowest validation contrastive loss. Cache construction then pools training and validation sequences, samples 5,000 random, sparse and structured plans per region, and retains the ten best after availability and expiration masking. The held-out synthetic labels enter only metric computation.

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

The authors have yet to select a software license.
