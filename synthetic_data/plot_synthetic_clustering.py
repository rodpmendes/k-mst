"""Generate figures from existing CSV files of metrics, partitions and tree edges.

Compare the known classes with the Euclidean MST and k-MST partitions.
On Two Moons, show the WCSS-selected cut and the best-ARI cut on each tree.
The best-ARI cut is a supervised diagnostic only. Point colors and reported
ARI values always reflect the original clustering in the Two Moons cut figure.

With the metrics, partitions and edges CSV files in synthetic_data/results/,
run python synthetic_data/plot_synthetic_clustering.py from the repository root.
Figures are saved in synthetic_data/results/figures/.
"""

import csv
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


# Select the published run. To plot another run, use the timestamp shared by its three CSV files.
TIMESTAMP = "20261214_021320_498370"
SEED = 42
RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "figures"
DATASETS = ["Gaussian Blob", "Two Blobs", "Anisotropic Clusters", "Two Moons"]
METHODS = ["Euclidean MST", "k-MST"]
COLORS = ["#2066A4", "#E68A19"]


def read_rows(prefix):
    path = RESULTS / f"{prefix}_{TIMESTAMP}.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["seed"]) == SEED:
                yield row


def read_flag(value):
    value = value.strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise ValueError(f"Invalid Two Moons cut flag: {value!r}")


def load_results():
    metrics = {}
    samples = {}
    edges = {method: [] for method in METHODS}
    for row in read_rows("results_synthetic"):
        key = (row["dataset_name"], row["method"])
        if row["status"] != "ok":
            raise ValueError(f"{key}: {row['error']}")
        metrics[key] = row
        samples[key] = {}

    for row in read_rows("results_synthetic_partitions"):
        key = (row["dataset_name"], row["method"])
        index = int(row["sample_index"])
        samples[key][index] = row

    partitions = {}
    for key, rows in samples.items():
        # Index the coordinates by sample_index, independent of CSV row order.
        ordered = [rows[i] for i in range(int(metrics[key]["n_samples"]))]
        xy = np.array([[float(r["x"]), float(r["y"])] for r in ordered])
        truth = np.array([int(r["true_label"]) for r in ordered])
        predicted = np.array([int(r["predicted_label"]) for r in ordered])
        partitions[key] = (xy, truth, predicted)

    for row in read_rows("results_synthetic_edges"):
        if row["dataset_name"] == "Two Moons":
            edges[row["method"]].append((
                int(row["source"]), int(row["target"]),
                read_flag(row["selected_cut"]), read_flag(row["alternative_cut"]),
            ))
    return metrics, partitions, edges


def display_colors(truth, labels):
    # These datasets have at most two classes. Only the palette is permuted.
    classes = np.unique(truth)
    clusters = np.unique(labels)
    if len(classes) != len(clusters):
        raise ValueError("Unexpected number of clusters")
    best_count = -1
    for order in permutations(classes):
        mapping = dict(zip(clusters, order))
        count = sum(mapping[label] == actual for label, actual in zip(labels, truth))
        if count > best_count:
            best_count = count
            best_mapping = mapping
    palette = dict(zip(classes, COLORS))
    return [palette[best_mapping[label]] for label in labels]


def draw_samples(ax, xy, truth, labels, size):
    ax.scatter(xy[:, 0], xy[:, 1], c=display_colors(truth, labels),
               s=size, linewidths=0, zorder=2)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.06)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_partitions(metrics, partitions):
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 4.50), sharex="col", sharey="col",
                             gridspec_kw={"height_ratios": [1, 1.1, 1.1]})
    fig.subplots_adjust(left=0.045, right=0.995, bottom=0.045, top=0.95,
                        wspace=0.05, hspace=0.055)
    for col, name in enumerate(DATASETS):
        xy, truth, _ = partitions[name, METHODS[0]]
        draw_samples(axes[0, col], xy, truth, truth, 2.4)
        # Use grid positions so equal-aspect axes cannot shift the text.
        box = axes[0, col].get_position(original=True)
        center = (box.x0 + box.x1) / 2
        fig.text(center, 0.985, name, ha="center", va="top", fontsize=9, fontweight="bold")
        for row, method in enumerate(METHODS, start=1):
            key = (name, method)
            xy, truth, predicted = partitions[key]
            ax = axes[row, col]
            draw_samples(ax, xy, truth, predicted, 2.4)
            ari = float(metrics[key]["ari"])
            box = ax.get_position(original=True)
            ax.set_position([box.x0, box.y0 + 0.03, box.width, box.height - 0.03])
            fig.text(center, box.y0 + 0.015, f"ARI = {ari:.4f}", ha="center", va="center")

    for row, title in enumerate(["Ground truth", *METHODS]):
        axes[row, 0].set_ylabel(title, labelpad=5, fontweight="bold")
    return fig


def plot_cuts(metrics, partitions, edges):
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.875, bottom=0.255, wspace=0.035)
    colors = ["#D71920", "#008542"]
    for ax, method, letter in zip(axes, METHODS, "ab"):
        key = ("Two Moons", method)
        xy, truth, predicted = partitions[key]
        scores = metrics[key]
        draw_samples(ax, xy, truth, predicted, 1.15)
        ax.set_title(f"({letter}) {method}", fontsize=8, pad=2)
        ax.set_xlabel(f"ARI = {float(scores['ari']):.3f}", fontsize=7, labelpad=1)

        segments = []
        selected = []
        alternative = []
        for source, target, is_selected, is_alternative in edges[method]:
            segment = xy[[source, target]]
            segments.append(segment)
            if is_selected:
                selected.append(segment)
            if is_alternative:
                alternative.append(segment)
        if len(segments) != len(xy) - 1 or len(selected) != 1 or len(alternative) != 1:
            raise ValueError(f"Incomplete tree or invalid cut flags for {method}")
        ax.add_collection(LineCollection(segments, colors="#B5B5B5", linewidths=0.35,
                                         zorder=1))

        for segment, color in zip([selected[0], alternative[0]], colors):
            ax.plot(segment[:, 0], segment[:, 1], color=color, linewidth=1.25,
                    solid_capstyle="round", zorder=4)
            midpoint = segment.mean(axis=0)
            ax.scatter(*midpoint, s=54, marker="o", facecolors="none",
                       edgecolors=color, linewidths=0.9, zorder=5)

    handles = []
    for color, label in zip(colors, ["Selected cut", "Best-ARI cut"]):
        handles.append(Line2D([], [], color=color, linewidth=1, marker="o",
                              markerfacecolor="none", markersize=5, label=label))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, fontsize=7, frameon=False, borderaxespad=0, borderpad=0,
               handlelength=1.5, handletextpad=0.5, columnspacing=1.5)
    return fig


def save_figure(fig, name):
    for extension in ("png", "pdf"):
        path = FIGURES / f"{name}_compact.{extension}"
        fig.savefig(path, dpi=300, facecolor="white")
        print(path, flush=True)
    plt.close(fig)


def main():
    metrics, partitions, edges = load_results()
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.size": 8, "axes.titlesize": 9,
                         "axes.titleweight": "bold", "legend.fontsize": 8,
                         "pdf.fonttype": 42, "axes.facecolor": "white"}):
        save_figure(plot_partitions(metrics, partitions), "synthetic_clustering_partitions")
        save_figure(plot_cuts(metrics, partitions, edges), "two_moons_cut_analysis")


if __name__ == "__main__":
    main()
