"""Run five CAPE fits per clinical operating point on authorized prepared splits."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

from .curve import validate_run_seeds


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("adni", "womac", "klg", "iliadd"))
    parser.add_argument(
        "--data", type=Path, help="Directory containing the three authorized splits"
    )
    parser.add_argument(
        "--alphas", type=float, nargs="+", help="Subset of the configured alpha grid"
    )
    parser.add_argument(
        "--output", type=Path, help="Private destination for this experiment"
    )
    parser.add_argument(
        "--predictor", type=Path, help="Reuse a locally fitted predictor"
    )
    args = parser.parse_args()
    task = args.dataset
    data = args.data or Path("data") / task
    output = args.output or Path("outputs/clinical") / task

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    alphas = json.loads((config_dir / f"{task}.json").read_text())["alphas"]
    if args.alphas:
        if set(args.alphas) - set(alphas):
            parser.error(f"Alpha outside the configured {task} grid")
        alphas = list(dict.fromkeys(args.alphas))
    with (config_dir / "clinical_runs.csv").open() as handle:
        row = next(row for row in csv.DictReader(handle) if row["dataset"] == task)
    seeds = [int(seed) for seed in row["embedding_seeds"].split()]
    validate_run_seeds(seeds)

    predictor = args.predictor or output / "predictor.h5"
    if args.predictor is None:
        run_module(
            "cape.train",
            "predictor",
            task,
            "--data",
            data,
            "--seed",
            2,
            "--output",
            predictor,
        )
    elif not predictor.is_file():
        parser.error(f"Missing predictor: {predictor}")

    summary = []
    for alpha in alphas:
        scores, costs = [], []
        for seed in seeds:
            embedding = output / "embeddings" / f"seed_{seed}" / f"{alpha}.h5"
            inputs = [task, "--data", data, "--alpha", alpha, "--predictor", predictor]
            run_module(
                "cape.train",
                "embedding",
                *inputs,
                "--seed",
                seed,
                "--output",
                embedding,
            )
            run_module(
                "cape.policy",
                *inputs,
                "--embedding",
                embedding,
                "--seed",
                seed,
                "--embedding-seed",
                seed,
                "--output",
                output,
            )
            directory = (
                output / task / f"embedding_{seed}" / f"seed_{seed}" / str(float(alpha))
            )
            metrics = json.loads((directory / "metrics.json").read_text())
            scores.append(metrics["auroc"])
            costs.append(metrics["avg_cost"])
        n = len(seeds)
        summary.append(
            (
                alpha,
                n,
                mean(scores),
                stdev(scores) / n**0.5,
                mean(costs),
                stdev(costs) / n**0.5,
            )
        )
    with (output / "curve.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("alpha", "runs", "auroc", "auroc_se", "mean_cost", "cost_se"))
        writer.writerows(summary)


if __name__ == "__main__":
    main()
