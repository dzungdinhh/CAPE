# CAPE (Contrastive Acquisition-Plan Embeddings)

This repository contains the official code for the NeurIPS 2026 paper [Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data](https://arxiv.org/abs/2507.12412).

CAPE learns which measurements to acquire and when. It groups partially observed trajectories with similar acquisition needs and caches a plan for each group. At deployment, it retrieves the nearest group’s plan, takes the earliest scheduled measurements, and replans once their values are observed.

![Offline, CAPE embeds partial histories and caches acquisition plans. At deployment, it retrieves the nearest centroid’s plan, observes the next measurements, and reassesses.](figures/method.png)

## Quickstart

With Python 3.10, install the dependencies and run a short synthetic experiment.

```bash
git clone --branch release/neurips-2026 https://github.com/dzungdinhh/CAPE.git
cd CAPE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash quickstart.sh
```

## Synthetic data and training

Generate 8,000 digit-and-countdown sequences, then train the masked predictor and run the five-seed acquisition-cost sweep.

```bash
python -m cape.synthetic
python -m cape.curve
```

## Clinical experiments

Contact the corresponding author for access to the ADNI, WOMAC, KLG, and ILIADD data. After preparing the inputs, run the command for your dataset. [Data preparation](DATA.md)

```bash
python -m cape.clinical adni
python -m cape.clinical womac --data data/oai
python -m cape.clinical klg --data data/oai
python -m cape.clinical iliadd
```

## Results

![Figure 6. Accuracy on Synthetic and AUROC on ADNI, WOMAC, KLG, and ILIADD versus average realized acquisition cost. The dotted lines show all-features performance.](figures/figure6.png)

Figure 6 from the paper’s appendix, Dinh et al. Redraw it with `python -m cape.figure`. [Figure and caption](https://arxiv.org/html/2507.12412v3#A2.F6) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Repository Structure

```text
cape/            Data generation, training, acquisition policies, and plotting
configs/         Dataset settings, acquisition costs, and experiment seeds
checkpoints/     Local model checkpoints
figures/         Method overview from the poster and Figure 6 from the paper
results/         Published Figure 6 plotting inputs
tests/           Tests for data preparation, training, and acquisition behavior
DATA.md          Clinical input formats and preparation commands
quickstart.sh    Short synthetic training and evaluation run
requirements.txt Pinned Python dependencies
```

## Citation

```bibtex
@inproceedings{dinh2026cape,
  title = {Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data},
  author = {Dinh, Dzung and Chen, Boqi and Qu, Yunni and Niethammer, Marc and Oliva, Junier},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2507.12412}
}
```
