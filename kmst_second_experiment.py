"""

Curvature-aware k-MST clustering for nonlinear data

Second set of experiments

Author: 
    Rodrigo P. Mendes
    Gustavo H. Chavari
    Alexandre L. M. Levada
    Michel F. C. Haddad
"""
import time
import datetime
import platform
import os
import psutil
import sklearn
from importlib.metadata import version
from logger import Logger
import warnings
import matplotlib as mpl
import numpy as np
import scipy
import umap
import networkx as nx
import matplotlib.pyplot as plt
import sklearn.neighbors as sknn
import sklearn.datasets as skdata
import sklearn.utils.graph as sksp
import statistics as stats
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.cluster import HDBSCAN
from sklearn.cluster import SpectralClustering
from sklearn import preprocessing
from sklearn import metrics
from numpy import inf
from scipy import optimize
from scipy.signal import medfilt
from networkx.convert_matrix import from_numpy_array
from sklearn.model_selection import train_test_split
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics.cluster import v_measure_score


# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

# Build the KNN graph
def build_KNN_Graph(dados, k):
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
    knnGraph = sknn.kneighbors_graph(dados, n_neighbors=k, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add te MST edges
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
            I = np.cov(amostras.T)
            I = I + 0.0001*np.eye(I.shape[0]) 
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
def mst_clustering_divisive_WCSS_via_CH(T, dados, rotulos):
    #Number of samples
    n = len(rotulos)
    # Number of classes
    c = len(np.unique(rotulos))
    # Number of edges to be removed
    K = c - 1
    # Number of edges in the MST
    n_edges = len(T.edges())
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
            arvores = []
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

# Within-cluster sum of squares, as defined in the manuscript:
# sum, over all clusters, of the squared Euclidean distances between
# each sample and the centroid of its cluster.
def within_cluster_sum_of_squares(dados, labels):
    wcss = 0.0
    for cluster_id in np.unique(labels):
        cluster_samples = dados[labels == cluster_id]
        centroid = np.mean(cluster_samples, axis=0)
        wcss += np.sum((cluster_samples - centroid) ** 2)
    return float(wcss)

# Label samples
def label_samples(T, rotulos):
    # Obtain the connected components from the tree
    n = len(rotulos)
    clusters = nx.connected_components(T)
    labels = np.zeros(n)
    code = 0
    for c in clusters:  # c is a set
        indices = np.array(list(c))
        labels[indices] = code
        code += 1
    return labels


# Plot the KNN graph
def plot_graph(G, target, layout='spring', pos=0):
	color_map = []
	for i in range(n):
		if target[i] == -1:
			color_map.append('black')
		elif target[i] == 0:
			color_map.append('blue')
		elif target[i] == 1:
			color_map.append('red')
		elif target[i] == 2:
			color_map.append('green')
		elif target[i] == 3:
			color_map.append('purple')
		elif target[i] == 4:
			color_map.append('orange')
		elif target[i] == 5:
			color_map.append('magenta')
		elif target[i] == 6:
			color_map.append('darkkhaki')
		elif target[i] == 7:
			color_map.append('brown')
		elif target[i] == 8:
			color_map.append('salmon')
		elif target[i] == 9:
			color_map.append('cyan')
		elif target[i] == 10:
			color_map.append('darkcyan')
	plt.figure(1)
	if np.isscalar(pos):
		if layout == 'spring':
			if n <= 400:
				pos = nx.spring_layout(G, iterations=1000)
			else:
				pos = nx.spring_layout(G, iterations=100)
		else:
			pos = nx.kamada_kawai_layout(G)
	if n < 1000:
		nx.draw_networkx(G, pos, node_size=25, node_color=color_map, with_labels=False, width=0.25, alpha=0.4)
	else:
		nx.draw_networkx(G, pos, node_size=12, node_color=color_map, with_labels=False, width=0.25, alpha=0.3)
	plt.show()
	return pos

##############################################
############# Data loading
##############################################
datasets = [
    ('iris', None),
    ('mfeat-karhunen', 1),
    ('mfeat-morphological', 1),
    ('mfeat-zernike', 1),
    ('energy-efficiency', 1),
    ('spectrometer', 1),
    ('arrhythmia', 1),
    ('seeds', 1),
    ('Lung', 1),
    ('soybean', 1),
    ('user-knowledge', 1),
    ('steel-plates-fault', 3),
    ('zoo', 1),
    ('GLI', 1),
    ('SRBCT', 1),
    ('AP_Breast_Kidney', 1),
    ('AP_Uterus_Kidney', 1),
    ('AP_Omentum_Kidney', 1),
    ('AP_Colon_Kidney', 1),
    ('AP_Colon_Prostate', 1),
    ('AP_Prostate_Kidney', 1),
    ('satimage', 1),
    ('letter', 1),
    ('page-blocks', 1),
    ('coil-20', 1),
    ('cnae-9', 1),
    ('11_Tumors', 1),
    ('UMIST_Faces_Cropped', 1),
    ('tr41.wc', 1),
    ('artificial-characters', 1),
    ('semeion', 1),
    ('texture', 1),
]

logger = Logger("results_second_experiment", extra_columns=[
    "original_n_features", "curvature_n_features", "umap_used",
    "dataset_version", "umap_learn_version", "kmeans_fit_elapsed"
])
umap_version = version("umap-learn")
print("Experimental environment")
print("---------------------------------------")
print("Python:", platform.python_version())
print("Operating system:", platform.platform())
print("Processor:", platform.processor())
print("Logical CPUs:", os.cpu_count())
print("Total RAM (GiB):", psutil.virtual_memory().total / (1024 ** 3))
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("NetworkX:", nx.__version__)
print("umap-learn:", umap_version)
print()

for dataset_index, (dataset_name, v) in enumerate(datasets, start=1):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = dict(timestamp=timestamp, dataset_index=dataset_index,
                   dataset_name=dataset_name, dataset_version=v,
                   umap_learn_version=umap_version, status="OK", error="")
    stages = {}
    algorithms = {}
    try:
        print(f"\nProcessing {dataset_name}...")
        if dataset_name == 'iris':
            X = skdata.load_iris()
        else:
            X = skdata.fetch_openml(name=dataset_name, version=v)

        dados = X['data']
        target = X['target']

        results["original_n_features"] = dados.shape[1]
        results["umap_used"] = False
        logger.start_monitor()
        if 'details' in X.keys():
            if X['details']['name'][:3] == 'AP_':
                dados = umap.UMAP(n_components=100, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'UMIST_Faces_Cropped':
                dados = umap.UMAP(n_components=50, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'GLI':
                dados = umap.UMAP(n_components=80, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'SRBCT':
                dados = umap.UMAP(n_components=80, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'Lung':
                dados = umap.UMAP(n_components=50, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'artificial-characters':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
            elif X['details']['name'][-2:] == 'wc':
                dados = umap.UMAP(n_components=100, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'coil-20':
                dados = umap.UMAP(n_components=100, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'cnae-9':
                dados = umap.UMAP(n_components=100, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'satimage':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
            elif X['details']['name'] == 'leukemia':
                dados = umap.UMAP(n_components=70, random_state=42).fit_transform(dados)
                results["umap_used"] = True
            elif X['details']['name'] == 'letter':
                dados, _, target, _ = train_test_split(dados, target, train_size=0.25, random_state=42)

        n = dados.shape[0]
        m = dados.shape[1]
        c = len(np.unique(target))
        k = round(np.log2(n))

        results.update(n_samples=n, n_features=m, n_classes=c, nn=k)
        results["curvature_n_features"] = 25 if m > 50 else m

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
        stages["preprocessing"] = logger.stop_monitor()

        print('Number of samples (n): ', n)
        print('Number of features (m): ', m)
        print('Number of classes (c): ', c)
        print('Number of Neighbors in k-NN graph (k): ', k)
        print()

        # Computes the local curvatures
        logger.start_monitor()
        curvatures = Curvature_Estimation(dados, k)
        stages["curvature"] = logger.stop_monitor()

        # Normalize the curvatures
        logger.start_monitor()
        K = normalize(curvatures)
        stages["normalization"] = logger.stop_monitor()

        # Build the KNN graph
        logger.start_monitor()
        kNN = build_KNN_Graph(dados, k)
        # Save a copy of the original k-NN graph
        G = kNN.copy()
        stages["knn_graph"] = logger.stop_monitor()


        # Compute the regular Euclidean MST
        logger.start_monitor()
        T_mst = nx.minimum_spanning_tree(G)
        stages["euclidean_mst"] = logger.stop_monitor()


        # Create the k-graph
        # Weight the edges with the sum of the curvatures of the end vertices
        logger.start_monitor()
        for u, v, d in G.edges(data=True):
            d['weight'] *= (K[u] + K[v])
        stages["reweighting"] = logger.stop_monitor()


        # Compute the MST (minimum curvature tree)
        logger.start_monitor()
        T_min = nx.minimum_spanning_tree(G)
        stages["kmst_mst"] = logger.stop_monitor()


        #########################################
        # Execution of Spectral clustering
        #########################################
        logger.start_monitor()
        spectral = SpectralClustering(n_clusters=c, affinity='nearest_neighbors').fit(dados)
        #spectral = SpectralClustering(n_clusters=c).fit(dados)
        algorithms["spectral"] = logger.stop_monitor()
        print()
        print('Spectral Clustering')
        print('---------------------')
        print('Elapsed time: %.4f s' %algorithms["spectral"][2])
        print('Peak memory: %.2f MiB' %algorithms["spectral"][5])
        print()
        results["spectral_ari"] = ari = adjusted_rand_score(target, spectral.labels_)
        print('Rand index: %.4f' %ari)
        results["spectral_ami"] = mi = adjusted_mutual_info_score(target, spectral.labels_)
        print('Mutual information: %.4f' %mi)
        results["spectral_fm"] = fm = fowlkes_mallows_score(target, spectral.labels_)
        print('FM: %.4f' %fm)
        results["spectral_vm"] = vm = v_measure_score(target, spectral.labels_)
        print('V-measure: %.4f' %vm)
        print()

        #########################################
        # Execution of HDBSCAN
        #########################################
        logger.start_monitor()
        hdbscan = HDBSCAN(min_cluster_size=10).fit(dados)
        algorithms["hdbscan"] = logger.stop_monitor()
        print()
        print('HDBSCAN Clustering')
        print('---------------------')
        print('Elapsed time: %.4f s' %algorithms["hdbscan"][2])
        print('Peak memory: %.2f MiB' %algorithms["hdbscan"][5])
        print()
        results["hdbscan_ari"] = ari = adjusted_rand_score(target, hdbscan.labels_)
        print('Rand index: %.4f' %ari)
        results["hdbscan_ami"] = mi = adjusted_mutual_info_score(target, hdbscan.labels_)
        print('Mutual information: %.4f' %mi)
        results["hdbscan_fm"] = fm = fowlkes_mallows_score(target, hdbscan.labels_)
        print('FM: %.4f' %fm)
        results["hdbscan_vm"] = vm = v_measure_score(target, hdbscan.labels_)
        print('V-measure: %.4f' %vm)
        print()

        MAX = 100

        #########################
        # Execution of K-Means with random initialization
        #########################
        list_ari = []
        list_mi = []
        list_fm = []
        list_vm = []
        results["kmeans_fit_elapsed"] = 0.0
        logger.start_monitor()
        for i in range(MAX):
            kmeans = KMeans(n_clusters=c, init='random', n_init=1)
            inicio = time.perf_counter()
            kmeans.fit(dados)
            results["kmeans_fit_elapsed"] += time.perf_counter() - inicio
            list_ari.append(adjusted_rand_score(target, kmeans.labels_))
            list_mi.append(adjusted_mutual_info_score(target, kmeans.labels_))
            list_fm.append(fowlkes_mallows_score(target, kmeans.labels_))
            list_vm.append(v_measure_score(target, kmeans.labels_))
        algorithms["kmeans"] = logger.stop_monitor()

        print('K-MEANS')
        print('----------')
        print('Elapsed time: %.4f s' %algorithms["kmeans"][2])
        print('Peak memory: %.2f MiB' %algorithms["kmeans"][5])
        print()
        results["kmeans_ari"] = ari = sum(list_ari)/MAX
        print('Adjusted Rand index: %.4f' %ari)
        results["kmeans_ami"] = mi = sum(list_mi)/MAX
        print('Mutual information: %.4f' %mi)
        results["kmeans_fm"] = fm = sum(list_fm)/MAX
        print('FM: %.4f' %fm)
        results["kmeans_vm"] = vm = sum(list_vm)/MAX
        print('V-measure: %.4f' %vm)
        print()

        ##############################
        # Euclidean MST clustering
        ##############################
        logger.start_monitor()
        t = mst_clustering_divisive_WCSS_via_CH(T_mst, dados, target)
        labels = label_samples(t, target)
        algorithms["euclidean"] = logger.stop_monitor()
        results["euclidean_total_elapsed"] = (
            stages["knn_graph"][2] + stages["euclidean_mst"][2]
            + algorithms["euclidean"][2]
        )

        print('MST based indices - Euclidean distance')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %algorithms["euclidean"][2])
        print('Peak memory: %.2f MiB' %algorithms["euclidean"][5])
        results["euclidean_ari"] = ari = adjusted_rand_score(target, labels)
        print('Rand index: %.4f' %ari)
        results["euclidean_ami"] = mi = adjusted_mutual_info_score(target, labels)
        print('Mutual information: %.4f' %mi)
        results["euclidean_fm"] = fm = fowlkes_mallows_score(target, labels)
        print('FM: %.4f' %fm)
        results["euclidean_vm"] = vm = v_measure_score(target, labels)
        print('V-measure: %.4f' %vm)
        print()

        ##############################
        # k-MST clustering
        ##############################
        logger.start_monitor()
        t = mst_clustering_divisive_WCSS_via_CH(T_min, dados, target)
        labels = label_samples(t, target)
        algorithms["kmst_wcss"] = logger.stop_monitor()
        results["kmst_total_elapsed"] = (
            stages["knn_graph"][2] + stages["curvature"][2] + stages["normalization"][2]
            + stages["reweighting"][2] + stages["kmst_mst"][2]
            + algorithms["kmst_wcss"][2]
        )

        print('Minimum Information Tree based indices')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %algorithms["kmst_wcss"][2])
        print('Peak memory: %.2f MiB' %algorithms["kmst_wcss"][5])
        results["kmst_wcss_ari"] = ari = adjusted_rand_score(target, labels)
        print('Rand index: %.4f' %ari)
        results["kmst_wcss_ami"] = mi = adjusted_mutual_info_score(target, labels)
        print('Mutual information: %.4f' %mi)
        results["kmst_wcss_fm"] = fm = fowlkes_mallows_score(target, labels)
        print('FM: %.4f' %fm)
        results["kmst_wcss_vm"] = vm = v_measure_score(target, labels)
        print('V-measure: %.4f' %vm)
        print()

    except Exception as e:
        if logger.memory_thread is not None:
            logger.stop_monitor()
        print(f"Error processing {dataset_name}: {e}")
        results["status"] = "ERROR"
        results["error"] = str(e)

    # Save completed measurements in CSV header order, even after an error.
    fields = ["start", "end", "elapsed", "memory_start", "memory_end", "memory_peak"]
    for algorithm, stats in algorithms.items():
        for field, value in zip(fields, stats):
            results[algorithm + "_" + field] = value
    for stage, stats in stages.items():
        for field, value in zip(fields[2:], stats[2:]):
            results[stage + "_" + field] = value
    logger.save([results.get(column) for column in logger.header])

logger.close()
