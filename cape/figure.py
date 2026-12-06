from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

CAPE = "CAPE"
ALL_FEATURES = "All Features"

DATASET_ORDER = ["synthetic", "adni", "womac", "klg", "iliadd"]
DATASET_TITLES = {
    "synthetic": "Synthetic",
    "adni": "ADNI",
    "womac": "WOMAC",
    "klg": "KLG",
    "iliadd": "ILIADD",
}
COST_AXIS_LIMITS = {
    "synthetic": (3.0, 14.0),
    "adni": (1.0, None),
    "womac": (None, 30.0),
    "klg": (None, 40.0),
    "iliadd": (None, 120.0),
}
Y_AXIS_LIMITS = {
    ("adni", "roc"): (0.64, 0.78),
    ("klg", "roc"): (0.48, None),
    ("iliadd", "roc"): (0.54, None),
}
METHOD_ORDER = [CAPE, "DIME", "RAS", "ASAC", "AS", "DiFA", "ACO", ALL_FEATURES]

COLORS = {
    CAPE: "#B00020",
    "DIME": "#0072B2",
    "RAS": "#009E73",
    "ASAC": "#E69F00",
    "AS": "#CC79A7",
    "DiFA": "#56B4E9",
    "ACO": "#6A3D9A",
    ALL_FEATURES: "#000000",
}
MARKERS = {
    CAPE: "D",
    "DIME": "o",
    "RAS": "s",
    "ASAC": "^",
    "AS": "v",
    "DiFA": "P",
    "ACO": "*",
}

STYLE = {
    CAPE: {"linewidth": 5.2, "markersize": 12, "alpha": 1.0, "zorder": 10},
    "ACO": {"linewidth": 3.8, "markersize": 13, "alpha": 0.82, "zorder": 5},
    "default": {"linewidth": 3.6, "markersize": 8, "alpha": 0.80, "zorder": 4},
}


def numeric(value: object) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def metric_for_version(dataset: str, metric_version: str) -> str:
    return "accuracy" if dataset == "synthetic" else metric_version


def metric_label(metric_name: str) -> str:
    return {"accuracy": "Accuracy", "ap": "AP", "roc": "ROC"}[metric_name]


def plot_yerr(part: pd.DataFrame) -> pd.Series:
    yerr = part["error"]
    return yerr.fillna(0)


def finite_yerr(part: pd.DataFrame) -> pd.Series | None:
    yerr = plot_yerr(part)
    if not yerr.fillna(0).gt(0).any():
        return None
    return yerr


def method_style(method: str) -> dict[str, float]:
    if method == CAPE:
        return STYLE[CAPE]
    if method == "ACO":
        return STYLE["ACO"]
    return STYLE["default"]


def legend_handles() -> list[Line2D]:
    handles = []
    for method in METHOD_ORDER:
        if method == ALL_FEATURES:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=COLORS[method],
                    linestyle=":",
                    linewidth=3.2,
                    label=method,
                )
            )
            continue
        style = method_style(method)
        handles.append(
            Line2D(
                [0],
                [0],
                color=COLORS[method],
                marker=MARKERS[method],
                linestyle="-",
                linewidth=style["linewidth"],
                markersize=style["markersize"],
                alpha=style["alpha"],
                label=method,
            )
        )
    return handles


def all_feature_value(
    all_features: pd.DataFrame, dataset: str, metric_name: str
) -> float | None:
    part = all_features[
        (all_features["dataset"] == dataset)
        & (all_features["metric_name"] == metric_name)
        & (all_features["method"] == ALL_FEATURES)
    ]
    if part.empty:
        return None
    value = numeric(part.iloc[0]["metric"])
    return None if np.isnan(value) else value


def axis_limits(
    part: pd.DataFrame,
    all_features: pd.DataFrame,
    dataset: str,
    metric_name: str,
) -> tuple[float, float]:
    metric = pd.to_numeric(part["metric"], errors="coerce")
    values = list(metric.dropna())
    yerr = plot_yerr(part)
    if len(part):
        values.extend((metric - yerr).clip(lower=0).dropna().tolist())
        values.extend((metric + yerr).clip(upper=1).dropna().tolist())
    hline = all_feature_value(all_features, dataset, metric_name)
    if hline is not None:
        values.append(hline)
    if not values:
        return 0.0, 1.0
    ymin = max(0.0, min(values))
    ymax = min(1.0, max(values))
    pad = max(0.025, (ymax - ymin) * 0.12)
    return max(0.0, ymin - pad), min(1.0, ymax + pad)


def display_axis_limits(
    part: pd.DataFrame,
    all_features: pd.DataFrame,
    dataset: str,
    metric_name: str,
) -> tuple[float, float]:
    ymin, ymax = axis_limits(part, all_features, dataset, metric_name)
    override = Y_AXIS_LIMITS.get((dataset, metric_name))
    if override is None:
        return ymin, ymax

    override_min, override_max = override
    if override_min is not None:
        ymin = override_min
    if override_max is not None:
        ymax = override_max
    return ymin, ymax


def plot_combined_row(
    points: pd.DataFrame,
    all_features: pd.DataFrame,
    metric_version: str,
    show_std: bool,
    output_path: Path,
    datasets: list[str] | None = None,
    ylabel: str | None = None,
) -> None:
    datasets = DATASET_ORDER if datasets is None else datasets
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.8 * len(datasets), 7.8), sharey=False
    )
    axes = np.atleast_1d(axes)

    for ax, dataset in zip(axes, datasets):
        metric_name = metric_for_version(dataset, metric_version)
        part = points[
            (points["dataset"] == dataset)
            & (points["metric_name"] == metric_name)
            & (points["method"] != ALL_FEATURES)
        ].copy()

        for method in METHOD_ORDER:
            if method == ALL_FEATURES:
                continue
            method_part = part[part["method"] == method].sort_values("cost")
            if method_part.empty:
                continue
            style = method_style(method)
            if show_std:
                yerr = finite_yerr(method_part)
                if yerr is not None:
                    lower = (method_part["metric"] - yerr).clip(lower=0)
                    upper = (method_part["metric"] + yerr).clip(upper=1)
                    ax.fill_between(
                        method_part["cost"],
                        lower,
                        upper,
                        color=COLORS[method],
                        alpha=0.13 if method == CAPE else 0.10,
                        linewidth=0,
                        zorder=max(style["zorder"] - 3, 1),
                    )
            ax.plot(
                method_part["cost"],
                method_part["metric"],
                color=COLORS[method],
                marker=MARKERS[method],
                linewidth=style["linewidth"],
                markersize=style["markersize"],
                alpha=style["alpha"],
                zorder=style["zorder"],
            )

        hline = all_feature_value(all_features, dataset, metric_name)
        if hline is not None:
            ax.axhline(
                hline,
                color=COLORS[ALL_FEATURES],
                linestyle=":",
                linewidth=3.2,
                alpha=0.92,
                zorder=1,
            )

        ax.set_title(DATASET_TITLES[dataset], fontsize=36, pad=14)
        ax.set_xlabel("Cost", fontsize=31, labelpad=8)
        ax.set_ylabel(ylabel or metric_label(metric_name), fontsize=31, labelpad=8)
        ax.set_ylim(*display_axis_limits(part, all_features, dataset, metric_name))
        xmin, xmax = COST_AXIS_LIMITS.get(dataset, (None, None))
        ax.set_xlim(left=xmin, right=xmax)
        ax.tick_params(axis="both", labelsize=26, width=1.8, length=7)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(color="#9A9A9A", linestyle="--", linewidth=0.9, alpha=0.45)
        for spine in ax.spines.values():
            spine.set_linewidth(1.4)

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=len(METHOD_ORDER),
        frameon=False,
        fontsize=26,
        handlelength=2.2,
        columnspacing=0.9,
        handletextpad=0.5,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.subplots_adjust(left=0.055, right=0.995, top=0.80, bottom=0.30, wspace=0.32)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render Figure 6 from the archived plot inputs."
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/figure6.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        Path(__file__).resolve().parents[1] / "results/figure6.csv",
        float_precision="round_trip",
    )
    plot_combined_row(data, data, "roc", True, args.output)
