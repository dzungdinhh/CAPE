"""Fit and evaluate the synthetic curve. Each run has one embedding and cache per alpha."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument(
        "--predictor", type=Path, help="Reuse a locally trained masked predictor"
    )
    parser.add_argument(
        "--plot", type=Path, help="Plot a previously aggregated curve CSV and exit"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic-curve"))
    parser.add_argument(
        "--fixed-embeddings",
        type=Path,
        nargs="?",
        const=Path("checkpoints/synthetic"),
        metavar="DIR",
        help="Build caches from local siamese_synthetic_<alpha>.h5 files in DIR",
    )
    args = parser.parse_args()
    if args.plot:
        plot_summary(args.plot, args.output / "curve.png")
        return
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/synthetic.json").read_text()
    )
    alphas = args.alphas or config["alphas"]
    if args.fixed_embeddings:
        if args.predictor is None:
            args.predictor = args.fixed_embeddings / "predictor.h5"
        for alpha in alphas:
            embedding = args.fixed_embeddings / f"siamese_synthetic_{alpha}.h5"
            if not embedding.is_file():
                parser.error(f"Missing embedding {embedding}")
    if args.predictor is not None and not args.predictor.is_file():
        parser.error(f"Missing predictor {args.predictor}")
    if args.predictor is None:
        args.predictor = args.output / "predictor.h5"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cape.train",
                "predictor",
                "synthetic",
                "--seed",
                "2",
                "--output",
                str(args.predictor),
            ],
            check=True,
        )
    rows = []
    for seed in args.seeds:
        for alpha in alphas:
            output = args.output / f"run_{seed}"
            embedding_seed = 2 if args.fixed_embeddings else seed
            if args.fixed_embeddings:
                embedding = args.fixed_embeddings / f"siamese_synthetic_{alpha}.h5"
            else:
                embedding = output / "embeddings" / f"{alpha}.h5"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "cape.train",
                        "embedding",
                        "synthetic",
                        "--seed",
                        str(seed),
                        "--alpha",
                        str(alpha),
                        "--output",
                        str(embedding),
                        "--predictor",
                        str(args.predictor),
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cape.policy",
                    "synthetic",
                    "--seed",
                    str(seed),
                    "--alpha",
                    str(alpha),
                    "--predictor",
                    str(args.predictor),
                    "--embedding",
                    str(embedding),
                    "--embedding-seed",
                    str(embedding_seed),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            result = (
                output
                / "synthetic"
                / f"embedding_{embedding_seed}"
                / f"seed_{seed}"
                / str(alpha)
            )
            rows.append(json.loads((result / "metrics.json").read_text()))
    write_summary(rows, args.output / "curve.csv")
    plot_summary(args.output / "curve.csv", args.output / "curve.png")


def plot_summary(path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with path.open() as handle:
        rows = sorted(
            (
                row
                for row in csv.DictReader(handle)
                if row.get("experiment", "refit_embedding_and_cache")
                == "refit_embedding_and_cache"
            ),
            key=lambda row: float(row["mean_cost"]),
        )

    def values(column):
        return [float(row[column]) if row[column] else 0.0 for row in rows]

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(
        values("mean_cost"),
        values("accuracy"),
        xerr=values("cost_se"),
        yerr=values("accuracy_se"),
        fmt="D-",
        color="#b00020",
        capsize=3,
    )
    ax.set(
        xlabel="Average realized acquisition cost", ylabel="Accuracy", title="Synthetic"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_summary(rows, path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("alpha", "runs", "mean_cost", "cost_se", "accuracy", "accuracy_se")
        )
        for alpha in sorted({row["alpha"] for row in rows}):
            group = [row for row in rows if row["alpha"] == alpha]
            values = np.array([[row["avg_cost"], row["accuracy"]] for row in group])
            n = len(group)
            means = values.mean(axis=0)
            se = values.std(ddof=1, axis=0) / np.sqrt(n) if n > 1 else [None, None]
            writer.writerow((alpha, n, means[0], se[0], means[1], se[1]))


if __name__ == "__main__":
    main()
