"""Refit the displayed clinical CAPE operating points on authorized prepared splits."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("adni", "womac", "klg", "iliadd"))
    parser.add_argument(
        "--data", type=Path, help="Directory containing the three authorized splits"
    )
    parser.add_argument(
        "--alphas", type=float, nargs="+", help="Subset of displayed operating points"
    )
    parser.add_argument(
        "--output", type=Path, help="Private destination for this experiment"
    )
    parser.add_argument(
        "--predictor", type=Path, help="Reuse a locally fitted predictor"
    )
    parser.add_argument(
        "--initial-masks", type=Path, help="Authorized ILIADD initial_masks.json"
    )
    args = parser.parse_args()
    task = args.dataset
    data = args.data or Path("data") / task
    output = args.output or Path("outputs/clinical") / task

    source = Path(__file__).resolve().parents[1] / "results/figure6_cape.csv"
    with source.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == task]
    if args.alphas:
        missing = set(args.alphas) - {float(row["alpha"]) for row in rows}
        if missing:
            parser.error(
                f"Values outside the displayed {task} curve: {sorted(missing)}"
            )
        rows = [row for row in rows if float(row["alpha"]) in args.alphas]
    # Single OAI embeddings lack a saved seed tag. Use their resolved config seed.
    points = {
        row["alpha"]: [int(seed) for seed in row["embedding_seeds"].split()] or [2]
        for row in rows
    }
    mask_args = []
    if task == "iliadd":
        from .policy import settings

        mask_path = args.initial_masks or data / "initial_masks.json"
        try:
            for alpha, seeds in points.items():
                for seed in seeds:
                    settings(task, float(alpha), seed, mask_path)
        except ValueError as error:
            parser.error(str(error))
        mask_args = ["--initial-masks", mask_path]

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
    for alpha, seeds in points.items():
        scores, costs = [], []
        for seed in seeds:
            cache_seed = seed if task == "iliadd" else 0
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
                cache_seed,
                "--embedding-seed",
                seed,
                "--output",
                output,
                *mask_args,
            )
            directory = (
                output
                / task
                / f"embedding_{seed}"
                / f"seed_{cache_seed}"
                / str(float(alpha))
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
                stdev(scores) / n**0.5 if n > 1 else None,
                mean(costs),
                stdev(costs) / n**0.5 if n > 1 else None,
            )
        )
    with (output / "curve.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("alpha", "runs", "auroc", "auroc_se", "mean_cost", "cost_se"))
        writer.writerows(summary)


if __name__ == "__main__":
    main()
