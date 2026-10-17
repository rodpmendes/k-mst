"""Curvature-aware k-MST clustering for nonlinear data.

Experiment 2 - Sampling stability.

The experiment evaluates three datasets with random subsampling:
    satimage: 50%, pendigits: 50%, letter: 25%.

Each dataset uses 30 sampling seeds, plus seed 42 as a manuscript reference.
The reference run has run_type=article_reference and is excluded from
30-seed stability statistics. Neighborhood size: k = round(log2(n)).

Outputs per dataset (in results/):
    <dataset>-kmst_sampling_stability_results.csv
    <dataset>-kmst_sampling_stability_execution_log.txt

Author of experiment:
    Rodrigo P. Mendes
"""

import csv
import sys
import time
import traceback
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
import scipy.sparse
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    fowlkes_mallows_score,
    v_measure_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
warnings.simplefilter(action="ignore")

# Seed used in the experiments reported in the manuscript.
ARTICLE_SEED = 42

# Thirty predefined seeds for the sampling-stability experiment.
# The same set is used for all three datasets.
# ARTICLE_SEED=42 is deliberately not included here.
STABILITY_SEEDS = [
    21066, 88803, 38106, 81104, 2530,
    82417, 9436, 49625, 99818, 71019,
    89624, 30525, 16490, 55234, 90948,
    56536, 99406, 82184, 5725, 32235,
    94677, 22320, 58991, 27071, 20484,
    90853, 73071, 93858, 16319, 54840,
]
RUN_SEEDS = STABILITY_SEEDS + [ARTICLE_SEED]

# Fixed PCA random state.
PCA_RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------


class Tee:
    """Write the same stream to terminal and execution log."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def compute_global_euclidean_mst_backbone(dados):
    """Compute the global Euclidean MST used to guarantee connectivity."""
    n = dados.shape[0]
    complete_graph = sknn.kneighbors_graph(
        dados,
        n_neighbors=n - 1,
        mode="distance",
    )
    W_K = complete_graph.toarray()
    K_n = nx.from_numpy_array(W_K)
    W_mst = nx.minimum_spanning_tree(K_n)
    mst_edges = [
        (u, v, d["weight"])
        for (u, v, d) in W_mst.edges(data=True)
    ]
    return W_mst, mst_edges


def build_KNN_Graph(dados, k, mst_edges):
    """Build k-NN graph and add the precomputed Euclidean MST backbone."""
    knn_graph = sknn.kneighbors_graph(
        dados,
        n_neighbors=k,
        mode="distance",
    )
    W = knn_graph.toarray()
    G = nx.from_numpy_array(W)
    G.add_weighted_edges_from(mst_edges)
    if not nx.is_connected(G):
        raise RuntimeError("The MST-augmented kNN graph must be connected.")
    return G


def prepare_curvature_representation(dados):
    """
    PCA to 25 dimensions is used only for curvature estimation when m > 50.
    """
    if dados.shape[1] > 50:
        return PCA(
            n_components=25,
            random_state=PCA_RANDOM_STATE,
        ).fit_transform(dados)
    return dados


def Curvature_Estimation(dados, k):
    """Compute determinant-based local curvature scores."""
    n = dados.shape[0]
    m = dados.shape[1]
    I = np.zeros((m, m))
    Squared = np.zeros((m, m))
    ncol = (m * (m - 1)) // 2
    Cross = np.zeros((m, ncol))
    II = np.zeros((m, m))
    S = np.zeros((m, m))
    curvatures = np.zeros(n)
    nbrs = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        algorithm="auto",
    ).fit(dados)
    _, indices = nbrs.kneighbors(dados)
    indices = indices[:, 1:]
    for i in range(n):
        amostras = dados[indices[i]]
        ni = len(indices)
        if ni > 1:
            I = np.cov(amostras.T)
            I = I + 0.0001 * np.eye(I.shape[0])
        else:
            I = np.eye(m)
        v, w = np.linalg.eig(I)
        ordem = v.argsort()
        Wpca = w[:, ordem[::-1]]
        for j in range(0, m):
            Squared[:, j] = Wpca[:, j] ** 2
        col = 0
        for j in range(0, m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j] * Wpca[:, l]
                    col += 1
        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))
        H = Wpca[:, (m + 1):]
        II = np.dot(H, H.T)
        S = -np.dot(II, I)
        curvatures[i] = np.linalg.det(S)
    return curvatures


def normalize(arr):
    """Normalize array to [0, 1], min-max rule."""
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))


def mst_clustering_divisive_WCSS_via_CH(T, dados, rotulos):
    """Greedy tree cutting by CH maximization (equivalent WCSS minimization)."""
    n = len(rotulos)
    c = len(np.unique(rotulos))
    K = c - 1
    T_ = T.copy()
    for _ in range(K):
        arestas = []
        medidas = []
        for (u, v) in list(T_.edges()):
            arestas.append((u, v))
            labels = np.zeros(n)
            T_.remove_edge(u, v)
            code = 0
            for component in nx.connected_components(T_):
                indices = np.array(list(component))
                labels[indices] = code
                code += 1
            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)
            T_.add_edge(u, v)
        best = np.array(medidas).argmax()
        edge_star = arestas[best]
        T_.remove_edge(*edge_star)
    return T_


def label_samples(T, rotulos):
    """Assign one cluster label to each connected component."""
    n = len(rotulos)
    labels = np.zeros(n)
    for code, component in enumerate(nx.connected_components(T)):
        indices = np.array(list(component))
        labels[indices] = code
    return labels


def compute_external_metrics(target, labels):
    return {
        "ARI": adjusted_rand_score(target, labels),
        "AMI": adjusted_mutual_info_score(target, labels),
        "FM": fowlkes_mallows_score(target, labels),
        "VM": v_measure_score(target, labels),
    }

# -----------------------------------------------------------------------------
# Experiment 2 datasets
# Only first-battery datasets affected by random subsampling.

# -----------------------------------------------------------------------------
DATASETS = [
    {"name": "satimage", "source": "openml", "version": 1, "train_size": 0.50},
    {"name": "pendigits", "source": "openml", "version": 1, "train_size": 0.50},
    {"name": "letter", "source": "openml", "version": 1, "train_size": 0.25},
]


def load_full_dataset(spec):
    """Load the complete dataset before subsampling."""
    name = spec["name"]
    if spec["source"] == "builtin":
        if name == "iris":
            X = skdata.load_iris()
        elif name == "wine":
            X = skdata.load_wine()
        elif name == "digits":
            X = skdata.load_digits()
        else:
            raise ValueError(f"Unknown built-in dataset: {name}")
    else:
        X = skdata.fetch_openml(
            name=name,
            version=spec.get("version", 1),
        )
    return X["data"], X["target"]


def sample_dataset(dados_full, target_full, train_size, seed):
    dados, _, target, _ = train_test_split(
        dados_full,
        target_full,
        train_size=train_size,
        random_state=seed,
    )
    return dados, target


def preprocess_dataset(dados, target):
    if scipy.sparse.issparse(dados):
        dados = dados.toarray()
        dados = np.asarray(dados)
    elif not isinstance(dados, np.ndarray):
        dados = dados.copy()
        cat_cols = dados.select_dtypes(["category"]).columns
        dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
        dados = dados.to_numpy()
    target = LabelEncoder().fit_transform(target)
    dados = np.nan_to_num(dados)
    dados = preprocessing.scale(dados)
    return dados, target

# -----------------------------------------------------------------------------
# CSV definition
# -----------------------------------------------------------------------------
CSV_FIELDS = [
    "dataset",
    "dataset_index",
    "sampling_seed",
    "run_type",
    "train_size",
    "n",
    "m_original",
    "m_curvature",
    "c",
    "k",
    "euclidean_ari",
    "euclidean_ami",
    "euclidean_fm",
    "euclidean_vm",
    "kmst_ari",
    "kmst_ami",
    "kmst_fm",
    "kmst_vm",
    "delta_ari",
    "delta_ami",
    "delta_fm",
    "delta_vm",
    "elapsed_seconds",
    "status",
    "error",
]

# -----------------------------------------------------------------------------
# Experiment
# -----------------------------------------------------------------------------


def run_one_sampling_seed(
    spec,
    dataset_index,
    dados_full,
    target_full,
    seed,
    run_type,
):
    dataset_name = spec["name"]
    start = time.time()
    dados_raw, target_raw = sample_dataset(
        dados_full,
        target_full,
        spec["train_size"],
        seed,
    )
    dados, target = preprocess_dataset(
        dados_raw,
        target_raw,
    )
    n = dados.shape[0]
    m_original = dados.shape[1]
    c = len(np.unique(target))
    # Fixed neighborhood rule from the manuscript.
    k = round(np.log2(n))
    curvature_dados = prepare_curvature_representation(dados)
    m_curvature = curvature_dados.shape[1]
    # Global Euclidean MST connectivity backbone.
    T_euclidean, mst_edges = compute_global_euclidean_mst_backbone(dados)
    # Euclidean MST baseline.
    euclidean_forest = mst_clustering_divisive_WCSS_via_CH(
        T_euclidean,
        dados,
        target,
    )
    euclidean_labels = label_samples(
        euclidean_forest,
        target,
    )
    euclidean_metrics = compute_external_metrics(
        target,
        euclidean_labels,
    )
    # Curvature-aware k-MST.
    curvatures = Curvature_Estimation(
        curvature_dados,
        k,
    )
    K_norm = normalize(curvatures)
    G = build_KNN_Graph(
        dados,
        k,
        mst_edges,
    )
    for u, v, d in G.edges(data=True):
        d["weight"] *= (K_norm[u] + K_norm[v])
    T_min = nx.minimum_spanning_tree(G)
    curvature_forest = mst_clustering_divisive_WCSS_via_CH(
        T_min,
        dados,
        target,
    )
    curvature_labels = label_samples(
        curvature_forest,
        target,
    )
    curvature_metrics = compute_external_metrics(
        target,
        curvature_labels,
    )
    elapsed = time.time() - start
    row = {
        "dataset": dataset_name,
        "dataset_index": dataset_index,
        "sampling_seed": seed,
        "run_type": run_type,
        "train_size": spec["train_size"],
        "n": n,
        "m_original": m_original,
        "m_curvature": m_curvature,
        "c": c,
        "k": k,
        "euclidean_ari": euclidean_metrics["ARI"],
        "euclidean_ami": euclidean_metrics["AMI"],
        "euclidean_fm": euclidean_metrics["FM"],
        "euclidean_vm": euclidean_metrics["VM"],
        "kmst_ari": curvature_metrics["ARI"],
        "kmst_ami": curvature_metrics["AMI"],
        "kmst_fm": curvature_metrics["FM"],
        "kmst_vm": curvature_metrics["VM"],
        "delta_ari": curvature_metrics["ARI"] - euclidean_metrics["ARI"],
        "delta_ami": curvature_metrics["AMI"] - euclidean_metrics["AMI"],
        "delta_fm": curvature_metrics["FM"] - euclidean_metrics["FM"],
        "delta_vm": curvature_metrics["VM"] - euclidean_metrics["VM"],
        "elapsed_seconds": elapsed,
        "status": "ok",
        "error": "",
    }
    return row


def run_dataset(spec, dataset_index, csv_writer, csv_file):
    dataset_name = spec["name"]
    print("\n" + "=" * 90)
    print(f"DATASET {dataset_index:02d}/{len(DATASETS)}: {dataset_name}")
    print("=" * 90)
    print(
        f"Sampling fraction = {spec['train_size']:.2f} "
        f"| stability seeds = {len(STABILITY_SEEDS)} "
        f"| article reference seed = {ARTICLE_SEED}"
    )
    print("Loading complete dataset once...")
    dados_full, target_full = load_full_dataset(spec)
    print("Dataset loaded.")
    for seed_index, seed in enumerate(RUN_SEEDS, start=1):
        if seed == ARTICLE_SEED:
            run_type = "article_reference"
        else:
            run_type = "stability"
        print()
        print(
            f"[{dataset_name}] "
            f"SEED {seed_index:02d}/{len(RUN_SEEDS)} = {seed} "
            f"({run_type})"
        )
        try:
            row = run_one_sampling_seed(
                spec=spec,
                dataset_index=dataset_index,
                dados_full=dados_full,
                target_full=target_full,
                seed=seed,
                run_type=run_type,
            )
            print(
                f"N = {row['n']} | "
                f"M = {row['m_original']} | "
                f"C = {row['c']} | "
                f"K = {row['k']}"
            )
            print(
                "Euclidean MST: "
                f"ARI={row['euclidean_ari']:.6f}, "
                f"AMI={row['euclidean_ami']:.6f}, "
                f"FM={row['euclidean_fm']:.6f}, "
                f"VM={row['euclidean_vm']:.6f}"
            )
            print(
                "k-MST: "
                f"ARI={row['kmst_ari']:.6f}, "
                f"AMI={row['kmst_ami']:.6f}, "
                f"FM={row['kmst_fm']:.6f}, "
                f"VM={row['kmst_vm']:.6f}"
            )
            print(
                "Delta (k-MST - Euclidean): "
                f"ARI={row['delta_ari']:+.6f}, "
                f"AMI={row['delta_ami']:+.6f}, "
                f"FM={row['delta_fm']:+.6f}, "
                f"VM={row['delta_vm']:+.6f}"
            )
            print(
                f"Elapsed for seed={seed}: "
                f"{row['elapsed_seconds']:.4f} s"
            )
        except Exception as exc:
            elapsed = 0.0
            error_message = f"{type(exc).__name__}: {exc}"
            print(
                f"ERROR at seed={seed}: "
                f"{error_message}"
            )
            traceback.print_exc()
            row = {
                "dataset": dataset_name,
                "dataset_index": dataset_index,
                "sampling_seed": seed,
                "run_type": run_type,
                "train_size": spec["train_size"],
                "elapsed_seconds": elapsed,
                "status": "error",
                "error": error_message,
            }
        csv_writer.writerow(row)
        csv_file.flush()


def main():
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    experiment_start = time.time()

    if len(STABILITY_SEEDS) != 30 or len(set(STABILITY_SEEDS)) != 30:
        raise ValueError("Exactly 30 distinct stability seeds are required.")
    if ARTICLE_SEED in STABILITY_SEEDS:
        raise ValueError("The article reference seed must be separate.")

    print("k-MST sampling stability experiment")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Datasets: {len(DATASETS)}")
    print(f"Stability seeds: {len(STABILITY_SEEDS)}")
    print(f"Article reference seed: {ARTICLE_SEED}")
    for dataset_index, spec in enumerate(DATASETS, start=1):
        dataset_name = spec["name"]
        csv_path = RESULTS_DIR / f"{dataset_name}-kmst_sampling_stability_results.csv"
        log_path = RESULTS_DIR / f"{dataset_name}-kmst_sampling_stability_execution_log.txt"
        with open(log_path, "w", encoding="utf-8") as log_file, open(
            csv_path, "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            csv_file.flush()
            sys.stdout = Tee(original_stdout, log_file)
            sys.stderr = Tee(original_stderr, log_file)
            dataset_start = time.time()
            try:
                print(f"Results CSV: {csv_path}")
                print(f"Execution log: {log_path}")
                run_dataset(spec, dataset_index, writer, csv_file)
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"
                print("\n" + "!" * 90)
                print(f"DATASET-LEVEL ERROR: {dataset_name}")
                print(error_message)
                traceback.print_exc()
                print("Continuing with the next dataset.")
                print("!" * 90)
                writer.writerow({
                    "dataset": dataset_name,
                    "dataset_index": dataset_index,
                    "status": "dataset_error",
                    "error": error_message,
                })
                csv_file.flush()
            finally:
                print(f"Dataset elapsed time: {time.time() - dataset_start:.2f} s")
                sys.stdout = original_stdout
                sys.stderr = original_stderr
    print("\n" + "=" * 90)
    print("EXPERIMENT FINISHED")
    print(f"Total elapsed time: {time.time() - experiment_start:.2f} s")
    print(f"Results directory: {RESULTS_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()
