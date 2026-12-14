"""

Curvature-aware k-MST clustering for nonlinear data

First set of experiments

Author: 
    Rodrigo P. Mendes
    Gustavo H. Chavari
    Alexandre L. M. Levada
    Michel F. C. Haddad
"""

import warnings
import numpy as np
import scipy
import networkx as nx
import matplotlib.pyplot as plt
import sklearn.neighbors as sknn
import sklearn.datasets as skdata
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.cluster import HDBSCAN
from sklearn.cluster import SpectralClustering
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.cluster import calinski_harabasz_score
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics.cluster import v_measure_score
import datetime
from logger import Logger
import platform
import sklearn
import os
import psutil

# To avoid unnecessary warning messages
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
def mst_clustering_divisive_WCSS_via_CH(T, dados, rotulos):
    #Number of samples
    n = len(rotulos)
    # Number of classes
    c = len(np.unique(rotulos))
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


##############################################
############# Pipeline
##############################################

# Initialize output results
logger = Logger("results_first_experiment")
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
print()

for dataset_index, (dataset_name, v) in enumerate(datasets, start=1):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = [timestamp, dataset_index, dataset_name]

    # Initialize computational cost results for each dataset
    preprocessing_stats = [None] * 6
    knn_graph_stats = [None] * 6
    curvature_stats = [None] * 6
    normalization_stats = [None] * 6
    reweighting_stats = [None] * 6
    euclidean_mst_stats = [None] * 6
    kmst_mst_stats = [None] * 6
    euclidean_total_elapsed = None
    kmst_total_elapsed = None
    status = "OK"
    error = ""

    try:
        print(f"\nProcessing {dataset_name}...")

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
        
        results.extend([n, m, c, nn])
        
        print()
        print('Number of samples (n): ', n)
        print('Number of features (m): ', m)
        print('Number of classes (c): ', c)
        print('Number of Neighbors in k-NN graph (k): ', nn)
        print()
        # print('Press enter to continue...')
        # input()

        logger.start_monitor()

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
        preprocessing_stats = logger.stop_monitor()

        # Computes the local curvatures
        logger.start_monitor()
        curvatures = Curvature_Estimation(dados, nn)
        curvature_stats = logger.stop_monitor()

        # Normalize the curvatures
        logger.start_monitor()
        K = normalize(curvatures)
        normalization_stats = logger.stop_monitor()

        # Build the KNN graph
        logger.start_monitor()
        kNN = build_KNN_Graph(dados, nn)
        # Save a copy of the original k-NN graph
        G = kNN.copy()
        knn_graph_stats = logger.stop_monitor()

        # Compute the regular Euclidean MST
        logger.start_monitor()
        T_mst = nx.minimum_spanning_tree(G)
        euclidean_mst_stats = logger.stop_monitor()

        # Create the k-graph
        # Weight the edges with the sum of the curvatures of the end vertices
        logger.start_monitor()
        for u, v, d in G.edges(data=True):
            d['weight'] *= (K[u] + K[v])
        reweighting_stats = logger.stop_monitor()

        # Compute the MST (minimum curvature tree)
        logger.start_monitor()
        T_min = nx.minimum_spanning_tree(G)
        kmst_mst_stats = logger.stop_monitor()

        ##############################
        # MST clustering (Euclidean distance)
        ##############################
        logger.start_monitor()
        t = mst_clustering_divisive_WCSS_via_CH(T_mst, dados, target)
        labels = label_samples(t, target)
        euclidean_stats = logger.stop_monitor()

        ari = adjusted_rand_score(target, labels)
        ami = adjusted_mutual_info_score(target, labels)
        fm = fowlkes_mallows_score(target, labels)
        vm = v_measure_score(target, labels)

        print()
        print('MST based indices - Euclidean distance')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %euclidean_stats[2])
        print('Peak memory: %.2f MiB' %euclidean_stats[5])
        print()
        print('Adjusted Rand index: %.4f' %ari)
        print('Adjusted mutual information: %.4f' %ami)
        print('FM: %.4f' %fm)
        print('V-measure: %.4f' %vm)
        print()

        results.extend(euclidean_stats + [ari, ami, fm, vm])
        euclidean_total_elapsed = (
            knn_graph_stats[2] + euclidean_mst_stats[2] + euclidean_stats[2]
        )

        ##############################
        # k-MST clustering (WCSS rule)
        ##############################
        logger.start_monitor()
        t = mst_clustering_divisive_WCSS_via_CH(T_min, dados, target)
        labels = label_samples(t, target)
        kmst_stats = logger.stop_monitor()

        ari = adjusted_rand_score(target, labels)
        ami = adjusted_mutual_info_score(target, labels)
        fm = fowlkes_mallows_score(target, labels)
        vm = v_measure_score(target, labels)

        print()
        print('k-MST based indices - WCSS rule')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %kmst_stats[2])
        print('Peak memory: %.2f MiB' %kmst_stats[5])
        print()
        print('Adjusted Rand index: %.4f' %ari)
        print('Adjusted mutual information: %.4f' %ami)
        print('FM: %.4f' %fm)
        print('V-measure: %.4f' %vm)
        print()

        results.extend(kmst_stats + [ari, ami, fm, vm])
        kmst_total_elapsed = (
            knn_graph_stats[2] + curvature_stats[2] + normalization_stats[2]
            + reweighting_stats[2] + kmst_mst_stats[2] + kmst_stats[2]
        )

        ##############################
        # Spectral Clustering
        ##############################
        logger.start_monitor()
        spectral = SpectralClustering(n_clusters=c, affinity='nearest_neighbors').fit(dados)
        spectral_stats = logger.stop_monitor()

        ari = adjusted_rand_score(target, spectral.labels_)
        ami = adjusted_mutual_info_score(target, spectral.labels_)
        fm = fowlkes_mallows_score(target, spectral.labels_)
        vm = v_measure_score(target, spectral.labels_)

        print()
        print('Spectral Clustering')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %spectral_stats[2])
        print('Peak memory: %.2f MiB' %spectral_stats[5])
        print()
        print('Adjusted Rand index: %.4f' %ari)
        print('Adjusted mutual information: %.4f' %ami)
        print('FM: %.4f' %fm)
        print('V-measure: %.4f' %vm)
        print()

        results.extend(spectral_stats + [ari, ami, fm, vm])

        ##############################
        # HDBSCAN Clustering
        ##############################
        logger.start_monitor()
        hdbscan = HDBSCAN(min_cluster_size=10).fit(dados)
        hdbscan_stats = logger.stop_monitor()

        ari = adjusted_rand_score(target, hdbscan.labels_)
        ami = adjusted_mutual_info_score(target, hdbscan.labels_)
        fm = fowlkes_mallows_score(target, hdbscan.labels_)
        vm = v_measure_score(target, hdbscan.labels_)

        print()
        print('HDBSCAN Clustering')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %hdbscan_stats[2])
        print('Peak memory: %.2f MiB' %hdbscan_stats[5])
        print()
        print('Adjusted Rand index: %.4f' %ari)
        print('Adjusted mutual information: %.4f' %ami)
        print('FM: %.4f' %fm)
        print('V-measure: %.4f' %vm)
        print()

        results.extend(hdbscan_stats + [ari, ami, fm, vm])

        #########################################
        # Execution of K-Means clustering
        #########################################
        list_ari = []
        list_ami = []
        list_fm = []
        list_vm = []

        logger.start_monitor()

        for i in range(100):
            kmeans = KMeans(n_clusters=c, init='random', n_init=1).fit(dados)

            list_ari.append(adjusted_rand_score(target, kmeans.labels_))
            list_ami.append(adjusted_mutual_info_score(target, kmeans.labels_))
            list_fm.append(fowlkes_mallows_score(target, kmeans.labels_))
            list_vm.append(v_measure_score(target, kmeans.labels_))

        kmeans_stats = logger.stop_monitor()

        ari = np.mean(list_ari)
        ami = np.mean(list_ami)
        fm = np.mean(list_fm)
        vm = np.mean(list_vm)

        print()
        print('K-Means Clustering')
        print('---------------------------------------')
        print('Elapsed time: %.4f s' %kmeans_stats[2])
        print('Peak memory: %.2f MiB' %kmeans_stats[5])
        print()
        print('Adjusted Rand index: %.4f' %ari)
        print('Adjusted mutual information: %.4f' %ami)
        print('FM: %.4f' %fm)
        print('V-measure: %.4f' %vm)
        print()

        results.extend(kmeans_stats + [ari, ami, fm, vm])

    except Exception as e:
        if logger.memory_thread is not None:
            logger.stop_monitor()
        print(f"Error processing {dataset_name}: {e}")
        status = "ERROR"
        error = str(e)

    # Fill missing dataset and clustering results
    results.extend([None] * (logger.header.index("preprocessing_elapsed") - len(results)))

    # Computational cost (elapsed time and memory)
    results.extend(preprocessing_stats[2:])
    results.extend(knn_graph_stats[2:])
    results.extend(curvature_stats[2:])
    results.extend(normalization_stats[2:])
    results.extend(reweighting_stats[2:])
    results.extend(euclidean_mst_stats[2:])
    results.extend(kmst_mst_stats[2:])

    results.extend([euclidean_total_elapsed, kmst_total_elapsed, status, error])

    # Save experimental results
    logger.save(results)

logger.close()
