"""Compare Euclidean MST and k-MST clustering on four synthetic datasets.

Known class labels let us evaluate how well each partition recovers the
classes using four external metrics (ARI, AMI, FM and VM).

On Two Moons, minimizing WCSS can favor compact groups that split a curved
class. To check whether the tree admits a better match to the true classes,
we compare the selected cut with the single cut that maximizes ARI. This
supervised diagnostic never changes the partition selected by clustering.

From the repository root, run python synthetic_data/kmst_synthetic_clustering.py
to save three CSV files and a text log in synthetic_data/results/.
"""

import csv
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import psutil
import scipy
import sklearn
import sklearn.neighbors as sknn
from sklearn import preprocessing
from sklearn.datasets import make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics.cluster import v_measure_score

SEED = 42
MAX = 20

RESULT_FIELDS = (
    "timestamp dataset_name seed n_samples n_features n_classes nn method "
    "ari ami fm vm wcss ch cut_edges interclass_edges interclass_edges_pct "
    "best_ari_cut_edge best_ari_cut_ari best_ari_cut_ami best_ari_cut_fm "
    "best_ari_cut_vm best_ari_cut_wcss best_ari_cut_ch status error"
).split()
PARTITION_FIELDS = (
    "dataset_name seed method sample_index x y true_label predicted_label alternative_label"
).split()
EDGE_FIELDS = "dataset_name seed method source target weight selected_cut alternative_cut".split()


def start_csv(file, fields):
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    file.flush()
    return writer


DATASETS = ["Gaussian Blob", "Two Blobs", "Anisotropic Clusters", "Two Moons"]


def make_dataset(name, seed):
    if name == "Gaussian Blob":
        return make_blobs(n_samples=500, centers=[[4.5, 3.0]], cluster_std=1.0,
                          random_state=seed)
    if name == "Two Blobs":
        return make_blobs(n_samples=500, centers=[[1.0, -4.0], [-6.0, -10.0]],
                          cluster_std=1.1, random_state=seed)
    if name == "Anisotropic Clusters":
        data, labels = make_blobs(n_samples=500, centers=[[-1.5, -2.0], [1.0, 3.0]],
                                  cluster_std=[0.9, 1.4], random_state=seed)
        lower = data[:, 1] < 0.5
        data[lower] = data[lower] @ np.array([[1.6, 0.15], [0.0, 0.45]])
        return data, labels
    if name == "Two Moons":
        return make_moons(n_samples=1000, noise=0.1, random_state=seed)
    raise ValueError(name)


def build_KNN_Graph(data, nn):
    n = data.shape[0]
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(data, n_neighbors=n-1, mode='distance')
    # Adjacency matrix
    W_K = CompleteGraph.toarray()
    # NetworkX format
    K_n = nx.from_numpy_array(W_K)
    # MST
    W_mst = nx.minimum_spanning_tree(K_n)
    mst = [(u, v, d) for (u, v, d) in W_mst.edges(data=True)]
    mst_edges = []
    for edge in mst:
        edge_tuple = (edge[0], edge[1], edge[2]['weight'])
        mst_edges.append(edge_tuple)
    # Create the k-NNG
    knnGraph = sknn.kneighbors_graph(data, n_neighbors=nn, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add the MST edges
    G.add_weighted_edges_from(mst_edges)

    # The MST augmentation must guarantee connectivity
    if not nx.is_connected(G):
        raise RuntimeError("The MST-augmented kNN graph must be connected.")

    return G

# Computes the curvatures of all samples in the training set
def Curvature_Estimation(data, k):
    n = data.shape[0]
    m = data.shape[1]
    if m > 50:
        m = 25
        data = PCA(n_components=m).fit_transform(data)
    # First and second fundamental forms
    I = np.zeros((m, m))
    Squared = np.zeros((m, m))
    ncol = (m*(m-1))//2
    Cross = np.zeros((m, ncol))
    # Second fundamental form
    II = np.zeros((m, m))
    S = np.zeros((m, m))
    curvatures = np.zeros(n)
    # Compute the nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='euclidean', algorithm='auto').fit(data)
    distances, indices = nbrs.kneighbors(data)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # Computes the means and covariance matrices for each patch
    for i in range(n):
        ######## First form
        samples = data[indices[i]]
        ni = len(indices)
        if ni > 1:
            # Local first form
            I = np.cov(samples.T)
            I = I + 0.0001*np.eye(I.shape[0])
        else:
            I = np.eye(m)
        # Compute the eigenvectors
        v, w = np.linalg.eig(I)
        # Sort the eigenvalues
        order = v.argsort()
        # Select the eigenvectors in decreasing order (in columns)
        Wpca = w[:, order[::-1]]
        # Second form
        for j in range(0, m):
            Squared[:, j] = Wpca[:, j]**2
        col = 0
        for j in range(0, m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j]*Wpca[:, l]
                    col += 1
        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))
        # Discard the first m columns of H
        H = Wpca[:, (m+1):]
        # Second form
        II = np.dot(H, H.T)
        S = -np.dot(II, I)
        curvatures[i] = np.linalg.det(S)    # Gaussian curvature
    return curvatures

# Normalize array to interval [0, 1]
def normalize(arr):
    norm_arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return norm_arr

# Maximize CH, which is equivalent to minimizing WCSS
def mst_clustering_divisive_WCSS_via_CH(T, data, target):
    #Number of samples
    n = len(target)
    # Number of classes
    c = len(np.unique(target))
    # Number of edges to be removed
    K = c - 1

    # Main loop
    T_ = T.copy()
    for i in range(K):
        edges = []
        scores = []
        # Find the edge that maximizes CH, equivalently minimizing WCSS
        for (u, v) in T_.edges():
            edges.append((u, v))
            labels = np.zeros(n)
            T_.remove_edge(u, v)
            clusters = nx.connected_components(T_)
            code = 0

            for c in clusters:  # c is a set
                indices = np.array(list(c))
                labels[indices] = code
                code += 1
            ch = calinski_harabasz_score(data, labels)
            scores.append(ch)
            T_.add_edge(u, v)
        best = np.array(scores).argmax()
        edge_star = edges[best]
        T_.remove_edge(*edge_star)
    return T_

# Within-cluster sum of squares, as defined in the manuscript:
# sum, over all clusters, of the squared Euclidean distances between
# each sample and the centroid of its cluster.
def within_cluster_sum_of_squares(data, labels):
    wcss = 0.0
    for cluster_id in np.unique(labels):
        cluster_samples = data[labels == cluster_id]
        centroid = np.mean(cluster_samples, axis=0)
        wcss += np.sum((cluster_samples - centroid) ** 2)
    return float(wcss)

# Label samples
def label_samples(T, target):
    # Obtain the connected components from the tree
    n = len(target)
    clusters = nx.connected_components(T)
    labels = np.zeros(n)
    code = 0
    for c in clusters:  # c is a set
        indices = np.array(list(c))
        labels[indices] = code
        code += 1
    return labels


def metrics(data, target, labels):
    ch = None
    if len(np.unique(labels)) > 1:
        ch = calinski_harabasz_score(data, labels)
    return {
        "ari": adjusted_rand_score(target, labels),
        "ami": adjusted_mutual_info_score(target, labels),
        "fm": fowlkes_mallows_score(target, labels),
        "vm": v_measure_score(target, labels),
        "wcss": within_cluster_sum_of_squares(data, labels),
        "ch": ch,
    }


def ordered_edge(u, v):
    return (int(min(u, v)), int(max(u, v)))


def diagnose_two_moons(tree, data, target):
    # Include the original cut. It may already achieve the highest ARI.
    forest = tree.copy()
    best_scores = (-np.inf, -np.inf)
    for u, v in tree.edges():
        forest.remove_edge(u, v)
        labels = label_samples(forest, target)
        forest.add_edge(u, v)
        ari = adjusted_rand_score(target, labels)
        ch = calinski_harabasz_score(data, labels)
        if (ari, ch) > best_scores:
            best_scores = (ari, ch)
            best_edge = ordered_edge(u, v)
            best_labels = labels
    return best_edge, best_labels


def evaluate_tree(tree, data, target, original, row, partitions, edges):
    # For a single class the original loop performs zero cuts.
    forest = mst_clustering_divisive_WCSS_via_CH(tree, data, target)
    labels = label_samples(forest, target)
    cuts = []
    interclass = 0
    for u, v in tree.edges():
        if not forest.has_edge(u, v):
            cuts.append(ordered_edge(u, v))
        if target[u] != target[v]:
            interclass += 1

    row.update(metrics(data, target, labels))
    row["cut_edges"] = cuts
    row["interclass_edges"] = interclass
    row["interclass_edges_pct"] = 100 * interclass / tree.number_of_edges()

    alternative = None
    best_edge = None
    if row["dataset_name"] == "Two Moons":
        best_edge, alternative = diagnose_two_moons(tree, data, target)
        row["best_ari_cut_edge"] = best_edge
        for key, value in metrics(data, target, alternative).items():
            row["best_ari_cut_" + key] = value

    run = (row["dataset_name"], row["seed"], row["method"])
    for i, (x, y) in enumerate(original):
        other = None if alternative is None else int(alternative[i])
        partitions.writerow((*run, i, x, y, target[i], int(labels[i]), other))
    for u, v, weight in tree.edges(data="weight"):
        pair = ordered_edge(u, v)
        other_cut = None if best_edge is None else pair == best_edge
        edges.writerow((*run, *pair, weight, pair in cuts, other_cut))


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    prefix = folder / f"results_synthetic_{timestamp}"
    process = psutil.Process()
    started = perf_counter()

    # Exclusive creation protects previous runs.
    with open(prefix.with_suffix(".txt"), "x", encoding="utf-8") as report, \
         open(prefix.with_suffix(".csv"), "x", newline="", encoding="utf-8") as summary, \
         open(folder / f"results_synthetic_partitions_{timestamp}.csv", "x",
              newline="", encoding="utf-8") as samples, \
         open(folder / f"results_synthetic_edges_{timestamp}.csv", "x",
              newline="", encoding="utf-8") as links:

        def log(message):
            print(message, flush=True)
            print(message, file=report, flush=True)

        results = start_csv(summary, RESULT_FIELDS)
        partitions = csv.writer(samples)
        partitions.writerow(PARTITION_FIELDS)
        samples.flush()
        edges = csv.writer(links)
        edges.writerow(EDGE_FIELDS)
        links.flush()

        seeds = [SEED, *range(MAX)]
        log(f"Synthetic clustering: Euclidean MST and k-MST | {timestamp}")
        log(f"{platform.platform()} | {platform.processor()} | Python {platform.python_version()}")
        log(f"NumPy {np.__version__} | SciPy {scipy.__version__} | NetworkX {nx.__version__}")
        log(f"scikit-learn {sklearn.__version__} | psutil {psutil.__version__}")
        log(f"SEED={SEED} MAX={MAX} seeds={seeds}")
        log("Gaussian Blob | n=500 center=(4.5, 3.0) std=1.0")
        log("Two Blobs | n=500 centers=(1,-4), (-6,-10) std=1.1")
        log("Anisotropic Clusters | n=500 centers=(-1.5,-2), (1,3) std=[0.9,1.4]")
        log("For y < 0.5 multiply row vectors by [[1.6,0.15],[0.0,0.45]]")
        log("Two Moons | n=1000 noise=0.1")
        log("preprocessing.scale | nn=round(log2(n)) | ridge=0.0001 | determinant | min-max")
        log("MST-augmented kNN | k-MST weight = distance * (K[u] + K[v])")
        log("Original cut maximizes CH. Single class has no cut and undefined CH.")
        log("External metrics compare each partition with the known classes: ARI, AMI, FM and VM.")
        log("Two Moons: compare the WCSS-selected cut with the highest-ARI single cut.")
        log("The latter uses true labels for diagnosis only. Higher CH breaks ARI ties.")

        for name in DATASETS:
            for seed in seeds:
                log(f"\nDataset={name} | seed={seed} | methods=Euclidean MST, k-MST")
                common = {"timestamp": timestamp, "dataset_name": name, "seed": seed}
                preparation_error = None
                start = perf_counter()
                try:
                    original, target = make_dataset(name, seed)
                    n, m = original.shape
                    nn = round(np.log2(n))
                    common.update(n_samples=n, n_features=m,
                                  n_classes=len(np.unique(target)), nn=nn)
                    data = preprocessing.scale(original)
                    K = normalize(Curvature_Estimation(data, nn))
                    graph = build_KNN_Graph(data, nn)
                except Exception as exc:
                    preparation_error = f"{type(exc).__name__}: {exc}"
                log(f"Shared preparation (s)={perf_counter() - start}")

                for method in ("Euclidean MST", "k-MST"):
                    log(f"Dataset={name} | seed={seed} | method={method}")
                    row = dict(common, method=method, status="error", error=preparation_error)
                    start = perf_counter()
                    if preparation_error is None:
                        try:
                            if method == "Euclidean MST":
                                tree = nx.minimum_spanning_tree(graph)
                            else:
                                weighted = graph.copy()
                                for u, v, d in weighted.edges(data=True):
                                    d["weight"] *= (K[u] + K[v])
                                tree = nx.minimum_spanning_tree(weighted)
                            evaluate_tree(tree, data, target, original, row, partitions, edges)
                            row["status"] = "ok"
                        except Exception as exc:
                            row["error"] = f"{type(exc).__name__}: {exc}"

                    samples.flush()
                    links.flush()
                    results.writerow(row)
                    summary.flush()
                    for key, value in row.items():
                        if key not in ("timestamp", "dataset_name", "seed", "method"):
                            log(f"  {key} = {value if value is not None else ''}")
                    log(f"  Method elapsed (s) = {perf_counter() - start}")
                    log(f"  Process RSS after method (bytes) = {process.memory_info().rss}")
        log(f"Total elapsed (s) = {perf_counter() - started}")


if __name__ == "__main__":
    main()
