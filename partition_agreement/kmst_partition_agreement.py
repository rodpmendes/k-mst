"""Compare clustering partitions using the second experiment protocol."""

import csv
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import umap
from sklearn import preprocessing
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    fowlkes_mallows_score,
    v_measure_score,
)
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.preprocessing import LabelEncoder


DATASETS = ["GLI", "AP_Breast_Kidney", "AP_Colon_Kidney", "AP_Colon_Prostate"]
KMEANS_RUNS = 100
METRICS = ["ari", "ami", "fm", "vm", "ari_vs_kmst"]


def load_data(name):
    dataset = fetch_openml(name=name, version=1)
    components = 80 if name == "GLI" else 100
    data = umap.UMAP(n_components=components, random_state=42).fit_transform(dataset.data)
    target = LabelEncoder().fit_transform(dataset.target)
    return preprocessing.scale(np.nan_to_num(data)), target


def estimate_curvature(data, k):
    n, m = data.shape
    if m > 50:
        m = 25
        data = PCA(n_components=m).fit_transform(data)

    squared = np.zeros((m, m))
    cross = np.zeros((m, m * (m - 1) // 2))
    curvatures = np.zeros(n)
    neighbors = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="auto")
    _, indices = neighbors.fit(data).kneighbors(data)

    for i in range(n):
        # First fundamental form and local principal directions.
        first = np.cov(data[indices[i, 1:]].T) + 0.0001 * np.eye(m)
        values, vectors = np.linalg.eig(first)
        basis = vectors[:, values.argsort()[::-1]]

        # Keep the quadratic terms in the original column order.
        for j in range(m):
            squared[:, j] = basis[:, j] ** 2
        column = 0
        for j in range(m):
            for other in range(j + 1, m):
                cross[:, column] = basis[:, j] * basis[:, other]
                column += 1

        design = np.column_stack((np.ones(m), basis, squared, cross))
        h = design[:, m + 1:]
        second = np.dot(h, h.T)
        curvatures[i] = np.linalg.det(-np.dot(second, first))
    return curvatures


def build_tree(data, k):
    curvature = estimate_curvature(data, k)
    weights = (curvature - curvature.min()) / (curvature.max() - curvature.min())

    # Augment the k-NN graph with the complete graph's Euclidean MST.
    complete = kneighbors_graph(data, n_neighbors=len(data) - 1, mode="distance")
    mst = nx.minimum_spanning_tree(nx.from_numpy_array(complete.toarray()))
    neighbors = kneighbors_graph(data, n_neighbors=k, mode="distance")
    graph = nx.from_numpy_array(neighbors.toarray())
    graph.add_weighted_edges_from((u, v, d["weight"]) for u, v, d in mst.edges(data=True))
    if not nx.is_connected(graph):
        raise RuntimeError("The MST-augmented kNN graph must be connected.")

    graph = graph.copy()
    for u, v, d in graph.edges(data=True):
        d["weight"] *= weights[u] + weights[v]
    return nx.minimum_spanning_tree(graph)


def label_samples(tree):
    labels = np.zeros(len(tree))
    for code, nodes in enumerate(nx.connected_components(tree)):
        labels[list(nodes)] = code
    return labels


def split_tree(tree, data, classes):
    forest = tree.copy()
    for _ in range(classes - 1):
        # Preserve the original edge traversal and first-maximum tie breaking.
        edges = []
        scores = []
        for u, v in forest.edges():
            edges.append((u, v))
            forest.remove_edge(u, v)
            scores.append(calinski_harabasz_score(data, label_samples(forest)))
            forest.add_edge(u, v)
        forest.remove_edge(*edges[np.argmax(scores)])
    return label_samples(forest)


def run_experiment(name):
    data, target = load_data(name)
    classes = len(np.unique(target))
    k = round(np.log2(len(data)))
    tree = build_tree(data, k)

    spectral = SpectralClustering(n_clusters=classes, affinity="nearest_neighbors").fit(data)
    hdbscan = HDBSCAN(min_cluster_size=10).fit(data)
    kmeans_labels = []
    for _ in range(KMEANS_RUNS):
        model = KMeans(n_clusters=classes, init="random", n_init=1)
        kmeans_labels.append(model.fit(data).labels_)

    kmst = split_tree(tree, data, classes)
    partitions = {
        "k-MST": [kmst],
        "Spectral": [spectral.labels_],
        "HDBSCAN": [hdbscan.labels_],
        "K-means": kmeans_labels,
    }
    return target, partitions


def save_results(name, target, partitions, writer, report):
    kmst = partitions["k-MST"][0]
    report.write(f"\n{name}\nTarget labels = {target.tolist()}\n")
    for method, runs in partitions.items():
        rows = []
        for run, labels in enumerate(runs, start=1):
            # The four original scores use the ground truth, including all noise points.
            agreement = adjusted_rand_score(kmst, labels)
            rows.append(dict(
                dataset=name, method=method, run=run,
                ari=adjusted_rand_score(target, labels),
                ami=adjusted_mutual_info_score(target, labels),
                fm=fowlkes_mallows_score(target, labels),
                vm=v_measure_score(target, labels),
                ari_vs_kmst=agreement,
                identical_to_kmst=agreement == 1.0,
                labels=labels.astype(int).tolist(),
            ))

        # ARI detects identical partitions even when cluster IDs are permuted.
        count = sum(int(row["identical_to_kmst"]) for row in rows)
        report.write(f"\n{method} | Identical to k-MST = {count}/{len(rows)}\n")
        for metric in METRICS:
            mean = sum(row[metric] for row in rows) / len(rows)
            report.write(f"Mean {metric} = {mean}\n")
        for row in rows:
            writer.writerow(dict(row, identical_count=count, total_runs=len(rows)))
            scores = " ".join(f"{key}={row[key]}" for key in METRICS)
            report.write(f"Run {row['run']} {scores} labels={row['labels']}\n")


def main():
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = directory / f"partition_agreement_{timestamp}"
    fields = ["dataset", "method", "run", *METRICS, "identical_to_kmst",
              "identical_count", "total_runs", "labels", "error"]
    with base.with_suffix(".csv").open("x", newline="", encoding="utf-8") as output, \
            base.with_suffix(".txt").open("x", encoding="utf-8") as report:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        report.write(f"Partition agreement {timestamp}\n")
        for name in DATASETS:
            print(f"Processing {name}...")
            try:
                target, partitions = run_experiment(name)
            except Exception as error:
                print(f"Error processing {name}: {error}")
                writer.writerow(dict(dataset=name, error=str(error)))
                report.write(f"\n{name} failed with {error}\n")
            else:
                save_results(name, target, partitions, writer, report)
            output.flush()
            report.flush()


if __name__ == "__main__":
    main()
