"""Measure curvature sensitivity to small multiplicative input perturbations."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn import metrics, preprocessing
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits

if __package__:
    from .kmst_descriptor_analysis import LOCAL, load_samples, curvature_estimation
else:
    from kmst_descriptor_analysis import LOCAL, load_samples, curvature_estimation


COLON = "AP_Colon_Prostate"
DATASETS = ["iris", "digits", "led7", "AP_Uterus_Kidney", COLON]
SCORES = {
    "ari": metrics.adjusted_rand_score,
    "ami": metrics.adjusted_mutual_info_score,
    "fm": metrics.fowlkes_mallows_score,
    "vm": metrics.v_measure_score,
}
FIELDS = "dataset n m k run seed max_abs_diff mean_abs_diff pct_above_001 spearman".split()
FIELDS += ["edges", "cuts", "partition", *SCORES]
for baseline in ("euclidean", "reference"):
    for field in ("edges_replaced", "cuts_replaced", "same_partition", "partition_ari"):
        FIELDS.append(f"{baseline}_{field}")
    FIELDS.extend(f"{baseline}_delta_{key}" for key in SCORES)
FIELDS += ["status", "error"]


def descriptor(data, k):
    raw = curvature_estimation(data, k)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite raw descriptor.")
    low, high = np.min(raw), np.max(raw)
    if low == high:
        raise ValueError("Constant raw descriptor.")
    span = high - low
    normalized = (raw - low) / span
    if not np.isfinite(span) or not np.isfinite(normalized).all():
        raise ValueError("Nonfinite normalization.")
    if np.min(normalized) == np.max(normalized):
        raise ValueError("Constant normalized descriptor.")
    return normalized


def candidate_graph(data, k):
    def distance_graph(count):
        matrix = kneighbors_graph(data, n_neighbors=count, mode="distance")
        return nx.from_numpy_array(matrix.toarray())

    tree = nx.minimum_spanning_tree(distance_graph(len(data) - 1))
    graph = distance_graph(k)
    graph.add_weighted_edges_from(tree.edges(data="weight"))
    if not nx.is_connected(graph):
        raise RuntimeError("Disconnected candidate graph.")
    return graph


def labels_from_forest(forest):
    labels = np.zeros(len(forest), dtype=int)
    for label, nodes in enumerate(nx.connected_components(forest)):
        labels[list(nodes)] = label
    return labels


def divisive_wcss(tree, data, classes):
    # At fixed cluster count, maximizing CH is equivalent to minimizing WCSS.
    # Preserve edge iteration, reinsertion and first-maximum tie breaking.
    forest = tree.copy()
    cuts = []
    for _ in range(classes - 1):
        edges = list(forest.edges())
        scores = []
        for u, v in edges:
            forest.remove_edge(u, v)
            labels = labels_from_forest(forest)
            scores.append(metrics.calinski_harabasz_score(data, labels))
            forest.add_edge(u, v)
        edge = edges[np.argmax(scores)]
        forest.remove_edge(*edge)
        cuts.append(edge)
    return cuts, labels_from_forest(forest)


def edge_set(edges):
    return {tuple(sorted(edge)) for edge in edges}


def cluster(graph, data, target, values=None):
    # Weight only a private copy. The candidate distances stay fixed.
    if values is not None:
        graph = graph.copy()
        for u, v, attributes in graph.edges(data=True):
            attributes["weight"] *= values[u] + values[v]
    tree = nx.minimum_spanning_tree(graph)
    cuts, labels = divisive_wcss(tree, data, len(np.unique(target)))
    result = dict(edges=sorted(edge_set(tree.edges())), cuts=cuts,
                  partition=labels.tolist())
    for key, score in SCORES.items():
        result[key] = score(target, labels)
    return result


def compare(row, baseline, other):
    for field in ("edges", "cuts"):
        removed = edge_set(other[field]) - edge_set(row[field])
        row[f"{baseline}_{field}_replaced"] = len(removed)
    # Components are numbered by first appearance in the fixed node order.
    row[f"{baseline}_same_partition"] = row["partition"] == other["partition"]
    row[f"{baseline}_partition_ari"] = metrics.adjusted_rand_score(
        other["partition"], row["partition"]
    )
    for key in SCORES:
        row[f"{baseline}_delta_{key}"] = row[key] - other[key]


def record_error(row, exc):
    row.update(status="error", error=f"{type(exc).__name__}: {exc}")


def analyze(name):
    info = dict(dataset=name, status="ok")
    row = dict(info, run="reference")
    try:
        data, target = load_samples(name, "builtin" if name in LOCAL else 1)
        target = preprocessing.LabelEncoder().fit_transform(target)
        data = preprocessing.scale(np.nan_to_num(data))
        n, m = data.shape
        k = round(np.log2(n))
        info.update(n=n, m=m, k=k)
        row.update(info)
        reference = descriptor(data, k)
    except Exception as exc:
        record_error(row, exc)
        yield row
        return

    graph = euclidean = original = None
    if name == COLON:
        euclidean_row = dict(info, run="euclidean")
        try:
            graph = candidate_graph(data, k)
            euclidean = cluster(graph, data, target)
            euclidean_row.update(euclidean)
        except Exception as exc:
            record_error(euclidean_row, exc)
        yield euclidean_row
        try:
            if graph is None:
                raise RuntimeError("Candidate graph unavailable.")
            original = cluster(graph, data, target, reference)
            row.update(original)
            if euclidean is not None:
                compare(row, "euclidean", euclidean)
        except Exception as exc:
            record_error(row, exc)
    yield row

    for seed in range(20):
        row = dict(info, run="replica", seed=seed)
        try:
            epsilon = np.random.default_rng(seed).standard_normal(data.shape)
            values = descriptor(data * (1 + 1e-12 * epsilon), k)
            difference = np.abs(values - reference)
            row.update(max_abs_diff=difference.max(), mean_abs_diff=difference.mean(),
                       pct_above_001=100 * np.mean(difference > 0.01),
                       spearman=spearmanr(reference, values)[0])
            if name == COLON:
                if graph is None:
                    raise RuntimeError("Candidate graph unavailable.")
                row.update(cluster(graph, data, target, values))
                if euclidean is not None:
                    compare(row, "euclidean", euclidean)
                if original is not None:
                    compare(row, "reference", original)
                if euclidean is None or original is None:
                    raise RuntimeError("Incomplete comparisons. See baseline errors.")
        except Exception as exc:
            record_error(row, exc)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iris-only", action="store_true", help="Run only Iris.")
    names = ["iris"] if parser.parse_args().iris_only else DATASETS
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = folder / f"kmst_perturbation_analysis_{stamp}"
    print(f"Output: {base}.csv and {base}.txt", flush=True)
    with threadpool_limits(limits=1, user_api="blas"), \
            base.with_suffix(".csv").open("x", newline="", encoding="utf-8") as table, \
            base.with_suffix(".txt").open("x", encoding="utf-8") as report:
        writer = csv.DictWriter(table, fieldnames=FIELDS)
        writer.writeheader()
        report.write(
            f"Curvature perturbation analysis | {stamp}\n"
            "Full PCA when m > 50 | One BLAS thread | k = round(log2(n))\n"
            "Only curvature receives X * (1 + 1e-12 * N(0,1)). Seeds 0 through 19.\n"
            "Differences use independently normalized descriptors. Threshold > 0.01.\n"
            "AP_Colon_Prostate uses fixed candidate distances and fixed WCSS data.\n"
            "Reference denotes the unperturbed k-MST. Cuts follow removal order.\n"
            "Scores use true labels. Deltas subtract the named baseline score.\n"
            "Replacements count missing baseline edges or cuts, ignoring orientation.\n"
            "Partition ARI compares cluster assignments with the named baseline.\n"
            "Blank fields are unavailable or inapplicable.\n"
        )
        for index, name in enumerate(names, 1):
            print(f"[{index}/{len(names)}] Loading {name}", flush=True)
            for row in analyze(name):
                writer.writerow(row)
                report.write("\n" + "\n".join(f"{key} = {row[key]}" for key in FIELDS
                                               if key in row) + "\n")
                table.flush()
                report.flush()
                print(f"  {name} {row['run']} {row.get('seed', '')} "
                      f"{row['status']} {row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
