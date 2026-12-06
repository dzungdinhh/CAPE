"""Render the Synthetic panel from its archived numerical inputs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLES = {
    "CAPE": ("#B00020", "D"),
    "DIME": ("#0072B2", "o"),
    "RAS": ("#009E73", "s"),
    "ASAC": ("#E69F00", "^"),
    "AS": ("#CC79A7", "v"),
    "DiFA": ("#56B4E9", "P"),
    "ACO": ("#6A3D9A", "*"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/figure6-synthetic.png")
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "results/figure6.csv"
    with source.open() as f:
        rows = [row for row in csv.DictReader(f) if row["dataset"] == "synthetic"]
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for method, (color, marker) in STYLES.items():
        series = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda r: float(r["cost"]),
        )
        ax.errorbar(
            [float(row["cost"]) for row in series],
            [float(row["metric"]) for row in series],
            yerr=[float(row["error"] or 0) for row in series],
            label=method,
            color=color,
            marker=marker,
            capsize=2,
            linewidth=2 if method == "CAPE" else 1.3,
        )
    reference = next(r for r in rows if r["method"] == "All Features")
    ax.axhline(
        float(reference["metric"]), label="All Features", color="black", linestyle="--"
    )
    ax.set(
        xlabel="Average realized acquisition cost",
        ylabel="Accuracy",
        xlim=(3, 14),
        title="Synthetic",
    )
    ax.legend(ncol=4, frameon=False, loc="lower right")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
