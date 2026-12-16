"""Curvature-aware k-MST clustering for nonlinear data
R1.2 descriptor ablation study.
"""

import csv
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import scipy
import networkx as nx
import sklearn.neighbors as sknn
import sklearn.datasets as skdata
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics.cluster import v_measure_score
import datetime
import platform
import sklearn
import os
import psutil

MAX = 20
warnings.simplefilter(action='ignore')


# Build the KNN graph
def build_KNN_Graph(dados, nn):
    n = dados.shape[0]
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(dados, n_neighbors=n-1, mode='distance')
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
    knnGraph = sknn.kneighbors_graph(dados, n_neighbors=nn, mode='distance')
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
def Curvature_Estimation(dados, k):
    n = dados.shape[0]
    m = dados.shape[1]
    if m > 50:
        m = 25
        dados = PCA(n_components=m).fit_transform(dados)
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
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='euclidean', algorithm='auto').fit(dados)
    distances, indices = nbrs.kneighbors(dados)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # Computes the means and covariance matrices for each patch
    for i in range(n):
        ######## First form
        amostras = dados[indices[i]]
        ni = len(indices)
        if ni > 1:
            # Local first form
            I = np.cov(amostras.T)
            I = I + 0.0001*np.eye(I.shape[0])
            # covariance = LedoitWolf().fit(amostras)
            # I = covariance.covariance_
        else:
            I = np.eye(m)
        # Compute the eigenvectors
        v, w = np.linalg.eig(I)
        # Sort the eigenvalues
        ordem = v.argsort()
        # Select the eigenvectors in decreasing order (in columns)
        Wpca = w[:, ordem[::-1]]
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
        #curvatures[i] = np.trace(S)        # Mean curvature
    return curvatures

# Normalize array to interval [0, 1]
def normalize(arr):
    norm_arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return norm_arr

# Maximize CH, which is equivalent to minimizing WCSS
def mst_clustering_divisive_WCSS_via_CH(T, dados, n_classes):
    #Number of samples
    n = len(dados)
    # Number of classes
    c = n_classes
    # Number of edges to be removed
    K = c - 1

    # Main loop
    T_ = T.copy()
    for i in range(K):
        arestas = []
        medidas = []
        # Find the edge that maximizes CH, equivalently minimizing WCSS
        for (u, v) in T_.edges():
            arestas.append((u, v))
            labels = np.zeros(n)
            T_.remove_edge(u, v)
            clusters = nx.connected_components(T_)
            code = 0

            for c in clusters:  # c is a set
                indices = np.array(list(c))
                labels[indices] = code
                code += 1
            ch = calinski_harabasz_score(dados, labels)
            medidas.append(ch)
            T_.add_edge(u, v)
        best = np.array(medidas).argmax()
        edge_star = arestas[best]
        T_.remove_edge(*edge_star)
    return T_

# Label samples
def label_samples(T, n):
    # Obtain the connected components from the tree
    clusters = nx.connected_components(T)
    labels = np.zeros(n)
    code = 0
    for c in clusters:  # c is a set
        indices = np.array(list(c))
        labels[indices] = code
        code += 1
    return labels

##############################################
############# Data loading
##############################################
datasets = [
    ('iris', None),
    ('wine', None),
    ('digits', None),
    ('mfeat-karhunen', 1),
    ('energy-efficiency', 1),
    ('spectrometer', 1),
    ('car-evaluation', 1),
    ('thyroid-new', 1),
    ('arrhythmia', 1),
    ('Touch2', 1),
    ('seeds', 1),
    ('Satellite', 1),
    ('Lung', 1),
    ('led24', 1),
    ('led7', 1),
    ('vowel', 1),
    ('soybean', 1),
    ('user-knowledge', 1),
    ('hayes-roth', 1),
    ('steel-plates-fault', 3),
    ('MLL', 1),
    ('vote', 1),
    ('zoo', 1),
    ('GLI', 1),
    ('SRBCT', 1),
    ('AP_Uterus_Kidney', 1),
    ('AP_Ovary_Kidney', 1),
    ('AP_Omentum_Kidney', 1),
    ('AP_Ovary_Lung', 1),
    ('AP_Prostate_Ovary', 1),
    ('AP_Colon_Prostate', 1),
    ('satimage', 1),
    ('pendigits', 1),
    ('letter', 1),
    ('page-blocks', 1),
]

columns = [
    "timestamp", "dataset_index", "dataset_name", "dataset_version",
    "n_samples", "n_features", "n_classes", "nn", "variant", "seed",
    "ari", "ami", "fm", "vm", "mst_edges", "common_mst_edges",
    "changed_mst_edges", "changed_mst_edges_pct", "cut_edges",
    "common_cut_edges", "changed_cut_edges", "changed_cut_edges_pct",
    "partition_agreement_ari", "interclass_edges", "interclass_edges_pct",
    "status", "error"
]


def edge_pairs(graph):
    return {(min(u, v), max(u, v)) for u, v in graph.edges()}


def compare_edges(reference, current):
    common = len(reference & current)
    changed = len(reference - current)
    percentage = 100 * changed / len(reference) if reference else None
    return common, changed, percentage


def log(report, *values):
    print(*values, flush=True)
    print(*values, file=report, flush=True)


def run_dataset(dataset_index, dataset_name, v, writer, csv_file, report):
    start = perf_counter()
    info = dict(dataset_index=dataset_index, dataset_name=dataset_name, dataset_version=v)
    log(report, f"\nDataset {dataset_index}/{len(datasets)}: {dataset_name} (version: {v})")
    setup_error = ""
    try:
        if dataset_name == 'iris':
            X = skdata.load_iris()
        elif dataset_name == 'wine':
            X = skdata.load_wine()
        elif dataset_name == 'digits':
            X = skdata.load_digits()
        else:
            X = skdata.fetch_openml(name=dataset_name, version=v)

        dados = X['data']
        target = X['target']

        if 'details' in X.keys():
            if X['details']['name'] == 'satimage':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
            elif X['details']['name'] == 'pendigits':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
            elif X['details']['name'] == 'letter':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.25, random_state=42)

        n = dados.shape[0]
        m = dados.shape[1]
        c = len(np.unique(target))
        nn = round(np.log2(n)) # Number of neighbors = base-2 logarithm n
        #nn = round(np.sqrt(n))
        info.update(n_samples=n, n_features=m, n_classes=c, nn=nn)
        log(report, f"Samples: {n}  Features: {m}  Classes: {c}  Neighbors: {nn}")

        # Sparse matrix (for some high dimensional datasets)
        if type(dados) == scipy.sparse._csr.csr_matrix:
            dados = dados.todense()
            dados = np.asarray(dados)
        else:
            # Treat categorical features
            if not isinstance(dados, np.ndarray):
                cat_cols = dados.select_dtypes(['category']).columns
                dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
                dados = dados.to_numpy()
        le = LabelEncoder()
        le.fit(target)
        target = le.transform(target)

        # Remove nan's
        dados = np.nan_to_num(dados)

        # Data standardization (to deal with variables having different units/scales)
        dados = preprocessing.scale(dados)

        # Computes the local curvatures
        curvatures = Curvature_Estimation(dados, nn)
        # Normalize the curvatures
        original = normalize(curvatures)
        # Build the KNN graph
        kNN = build_KNN_Graph(dados, nn)
    except Exception as exc:
        setup_error = f"{type(exc).__name__}: {exc}"

    log(report, "Preparation time (s):", perf_counter() - start)
    reference_mst = None
    for variant in ("constant", "original", "shuffled", "uniform"):
        seeds = [None] if variant in ("constant", "original") else range(MAX)
        for repetition, seed in enumerate(seeds, start=1):
            log(report, f"\nDataset {dataset_index}/{len(datasets)}: {dataset_name} - "
                        f"{variant} - repetition {repetition}/{len(seeds)} - seed {seed}")
            log(report, "---------------------------------------")
            start = perf_counter()
            row = info.copy()
            row.update(timestamp=datetime.datetime.now().isoformat(), variant=variant,
                       seed=seed, status="OK", error="")
            try:
                if setup_error:
                    raise RuntimeError(setup_error)
                if variant == "constant":
                    K = np.full(n, 0.5)
                elif variant == "original":
                    K = original
                elif variant == "shuffled":
                    K = np.random.default_rng(seed).permutation(original)
                else:
                    K = np.random.default_rng(seed).uniform(0, 1, n)

                G = kNN.copy()
                # Weight the edges with the sum of the curvatures of the end vertices
                for u, v, d in G.edges(data=True):
                    d['weight'] *= (K[u] + K[v])

                T = nx.minimum_spanning_tree(G)
                mst = edge_pairs(T)
                forest = mst_clustering_divisive_WCSS_via_CH(T, dados, c)
                cuts = mst - edge_pairs(forest)
                labels = label_samples(forest, n)
                if variant == "constant":
                    reference_mst = mst
                    reference_cuts = cuts
                    reference_labels = labels

                row["mst_edges"] = len(mst)
                row["cut_edges"] = sorted(cuts)
                interclass = sum(int(target[u] != target[v]) for u, v in mst)
                row["interclass_edges"] = interclass
                if mst:
                    row["interclass_edges_pct"] = 100 * interclass / len(mst)

                row["ari"] = adjusted_rand_score(target, labels)
                row["ami"] = adjusted_mutual_info_score(target, labels)
                row["fm"] = fowlkes_mallows_score(target, labels)
                row["vm"] = v_measure_score(target, labels)

                if reference_mst is None:
                    raise RuntimeError("Constant reference unavailable for comparison.")
                common, changed, pct = compare_edges(reference_mst, mst)
                row.update(common_mst_edges=common, changed_mst_edges=changed,
                           changed_mst_edges_pct=pct)
                common, changed, pct = compare_edges(reference_cuts, cuts)
                row.update(common_cut_edges=common, changed_cut_edges=changed,
                           changed_cut_edges_pct=pct)
                row["partition_agreement_ari"] = adjusted_rand_score(reference_labels, labels)
            except Exception as exc:
                row["status"] = "ERROR"
                row["error"] = setup_error or f"{type(exc).__name__}: {exc}"

            writer.writerow(row)
            csv_file.flush()
            log(report, row["timestamp"], row["status"], row["error"])
            log(report, "Elapsed time (s):", perf_counter() - start)
            log(report, "Process RSS (MiB):", psutil.Process().memory_info().rss / 1024**2)
            for field in columns[10:-2]:
                log(report, field, "=", row.get(field))


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = directory / f"kmst_ablation_{timestamp}"
    with base.with_suffix(".csv").open("x", newline="", encoding="utf-8") as csv_file, \
            base.with_suffix(".txt").open("x", encoding="utf-8") as report:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        csv_file.flush()
        log(report, "Experimental environment")
        log(report, "---------------------------------------")
        log(report, "Python:", platform.python_version())
        log(report, "Operating system:", platform.platform())
        log(report, "Processor:", platform.processor())
        log(report, "Logical CPUs:", os.cpu_count())
        log(report, "Total RAM (GiB):", psutil.virtual_memory().total / (1024 ** 3))
        log(report, "NumPy:", np.__version__)
        log(report, "SciPy:", scipy.__version__)
        log(report, "Scikit-learn:", sklearn.__version__)
        log(report, "NetworkX:", nx.__version__)
        log(report)
        log(report, "Run:", timestamp)
        log(report, "Subsampling: satimage and pendigits 50%, letter 25%, random_state=42")
        log(report, "Category codes, nan_to_num, standardization, k = round(log2(n))")
        log(report, "Curvature only: PCA to 25 components for more than 50 features")
        log(report, "Constant (0.5, reference) and original: one run each")
        log(report, f"Shuffled and uniform: {MAX} runs each, seeds 0 to {MAX-1}")
        log(report, "Changed edges are missing reference edges. Interclass edges refer to the MST.")
        for dataset_index, (dataset_name, v) in enumerate(datasets, start=1):
            run_dataset(dataset_index, dataset_name, v, writer, csv_file, report)
