# Shape operator based minimum spanning tree clustering for nonlinear data

**k-MST** is a curvature-aware minimum spanning tree (MST) clustering method. It combines Euclidean proximity with a local, shape-operator-inspired descriptor computed from sample neighborhoods. The descriptor is used to reweight candidate graph edges before MST extraction, and the resulting tree is partitioned by greedy within-cluster sum-of-squares (WCSS) minimization.

This repository accompanies the manuscript *Shape operator based minimum spanning tree clustering for nonlinear data*, by **Rodrigo P. Mendes, Gustavo H. Chavari, and Alexandre L. M. Levada**. It includes the two benchmark implementations, neighborhood-size sensitivity and repeated-subsampling analyses, and the code and outputs for the synthetic-data descriptor visualization used in Fig. 1.

## Method overview

The implemented pipeline is:

1. **Construct the Euclidean neighborhood graph.** Build an exact Euclidean `k`-nearest-neighbor (`k`-NN) relation and convert it to an undirected graph by union symmetrization (retain an edge if either endpoint selects the other as a neighbor).
2. **Guarantee connectivity.** Add the edges of a global Euclidean MST computed over all samples to the symmetrized `k`-NN graph, then verify connectivity.
3. **Estimate a local descriptor.** For each sample, compute a ridge-regularized local covariance matrix (ridge coefficient `1e-4`) and a second-order Gram surrogate using squared and cross-product eigenvector components. The corresponding equations and determinant score are defined below.
4. **Reweight edges.** Apply dataset-wise min–max normalization to the *signed* raw determinant scores, then modify candidate edge weights using the normalized endpoint scores. **The main k-MST pipeline does not apply an absolute value to the raw determinant score before normalization.**
5. **Extract the k-MST.** Compute the minimum spanning tree on the reweighted candidate graph.
6. **Extract clusters.** Greedily remove `c - 1` tree edges to obtain `c` connected components. At each step, choose the candidate partition minimizing WCSS. The experimental implementation does this by **maximizing the equivalent Calinski–Harabasz (CH) index**, because all candidate cuts at a given step have the same number of clusters.

The local descriptor is defined as:

```math
\begin{aligned}
\mathcal{H}_i &= H_i H_i^{\top}, \\
\mathcal{S}_i &= -\mathcal{H}_i\Sigma_i, \qquad K_i = \det(\mathcal{S}_i)
\end{aligned}
```

The signed determinant scores are normalized across the dataset, and the candidate edge weights are updated according to:

```math
\begin{aligned}
\widetilde{K}_i &= \frac{K_i-K_{\min}}{K_{\max}-K_{\min}},\\
w_C(i,j) &= d_E(i,j)\bigl(\widetilde{K}_i+\widetilde{K}_j\bigr)
\end{aligned}
```

Here `d_E(i,j)` denotes the Euclidean distance between samples `i` and `j`.

The reference neighborhood size used for the reported benchmarks is:

```math
k_0=\mathrm{round}(\log_2 n)
```

where `n` is the number of samples. In the benchmark evaluations, the requested number of clusters `c` is taken from the number of reference classes. **Class labels are not used to compute the local descriptor, reweight edges, or select cuts**; they determine the requested cluster count and are used for external evaluation.

**Interpretation and limitation.** This is a representation-dependent, shape-operator-inspired descriptor, **not** a classical intrinsic curvature invariant or a universal boundary/outlier detector. The determinant sign depends on working-dimension parity, and the score can depend on the selected covariance eigenbasis where eigenvalues repeat. Higher normalized scores yield larger incident edge costs at a fixed Euclidean distance, but do not necessarily imply higher classical curvature. Edge weights influence the final partition **indirectly through the MST topology**: the WCSS/CH extraction criterion does **not** directly use edge weights and may favor compact partitions on non-convex datasets.

For the first benchmark and its supplementary analyses, features are standardized. When the input has more than 50 features, PCA reduces it to 25 components **only inside local descriptor estimation**. Graph construction, MST edge distances, and WCSS/CH evaluation use the standardized input representation. The second benchmark uses the dataset-specific preprocessing documented in the paper before this internal descriptor-estimation step.

## Repository structure

```text
.
├── kmst_first_experiment.py
├── kmst_second_experiment.py
├── README.md
├── .vscode/
│   └── settings.json
├── sensibility_sampling/
│   ├── k_sensibility/
│   │   ├── kmst_first_experiment_k_sensibility_batch.py
│   │   └── results/
│   │       ├── kmst_first_experiment_k_sensibility_batch_execution_log.txt
│   │       └── kmst_first_experiment_k_sensibility_batch_results.csv
│   └── sampling_stability/
│       ├── kmst_sampling_stability.py
│       ├── kmst_sampling_stability_plot_results.py
│       └── results/
│           ├── kmst_repeated_subsampling_delta.pdf
│           ├── kmst_repeated_subsampling_delta.png
│           ├── letter-kmst_sampling_stability_execution_log.txt
│           ├── letter-kmst_sampling_stability_results.csv
│           ├── pendigits-kmst_sampling_stability_execution_log.txt
│           ├── pendigits-kmst_sampling_stability_results.csv
│           ├── satimage-kmst_sampling_stability_execution_log.txt
│           └── satimage-kmst_sampling_stability_results.csv
└── synthetic_data/
    ├── generate_fig1_descriptor_heatmaps.py
    └── fig1/
        ├── fig1_descriptor_heatmaps.pdf
        └── fig1_descriptor_heatmaps.png
```

The `.vscode/` directory contains optional local editor settings; it is not required to run the experiments. Files under `results/` and `synthetic_data/fig1/` are recorded outputs. Rerunning their corresponding scripts may replace existing results, depending on the scripts' output settings.

## Experiments and supplementary analyses

### 1. Euclidean MST versus k-MST — 35 datasets

**Script:** [`kmst_first_experiment.py`](kmst_first_experiment.py)

The first benchmark compares Euclidean MST-based clustering with curvature-aware k-MST on **35 datasets**. The four external clustering indices are adjusted Rand index (**ARI**), adjusted mutual information (**AMI**), Fowlkes–Mallows (**FM**), and V-measure (**VM**).

The two methods use the same samples, standardized representation, candidate graph, connectivity backbone, requested number of clusters, and WCSS/CH cut-selection rule. They differ only in the edge weighting used to construct the final MST. Thus, this experiment evaluates the contribution of the adopted descriptor-based edge reweighting relative to the Euclidean baseline.

**Execution note:** The main script is configured through its data-loading block rather than operating as an automatic 35-dataset batch runner. In the supplied version it selects `wine` and sweeps neighborhood sizes from `k = 2` through `k = 99`. Select the desired dataset and the reference setting `k = k0` to reproduce a particular reference-setting experiment. Its internal PCA, when invoked, does not explicitly fix a random state.

### 2. k-MST versus k-means, spectral clustering, and HDBSCAN — 32 datasets

**Script:** [`kmst_second_experiment.py`](kmst_second_experiment.py)

The second benchmark evaluates **32 datasets**, comparing k-MST with **k-means**, **spectral clustering**, and **HDBSCAN**, using dataset-specific preprocessing and the reference neighborhood rule `k0` (defined above).

The paper documents the following baseline settings: k-means uses `init='random'` and `n_init=1`, with indices averaged over 100 runs; spectral clustering uses `affinity='nearest_neighbors'`; and HDBSCAN uses `min_cluster_size=10` and determines its own number of clusters. Other parameters follow the implementation's library defaults.

UMAP preprocessing is **dataset-specific**, rather than automatic for every high-dimensional dataset. The paper identifies the AP datasets, `coil-20`, `cnae-9`, and `tr41.wc` (100 UMAP components); `GLI` and `SRBCT` (80 components); and `Lung` and `UMIST_Faces_Cropped` (50 components), using `random_state=42`. The subsequent standardization and clustering operate on that working representation; the optional internal 25-component PCA is used only for k-MST descriptor estimation.

**Execution note:** As documented in the supplied repository README, this main script uses a dataset-selection block (initially `iris`) and is not a single-command batch execution of the entire 32-dataset benchmark.

### 3. Neighborhood-size sensitivity — 35 datasets

**Script:** [`sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py`](sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py)

The sensitivity analysis evaluates neighborhood sizes from `k = 2` through `min(99, n - 1)` across the 35-dataset first benchmark. For each successful dataset and neighborhood size, the script records Euclidean MST and k-MST scores for all four indices, as well as the paired difference (Δ = k-MST score − Euclidean MST score).

For datasets exceeding 50 features, the script holds a 25-component descriptor-estimation PCA realization fixed across neighborhood sizes (`random_state=42`). A result at the reference size `k0` may therefore differ from a main-script run that used another randomized PCA realization.

**Saved results:**

- [Sensitivity results (CSV)](sensibility_sampling/k_sensibility/results/kmst_first_experiment_k_sensibility_batch_results.csv)
- [Sensitivity execution log (TXT)](sensibility_sampling/k_sensibility/results/kmst_first_experiment_k_sensibility_batch_execution_log.txt)

When aggregating outputs, use successfully completed rows and ignore error-status rows without valid numerical scores. The paper reports median gaps between the best observed sweep score and the score at `k0` of **0.0564 (ARI)**, **0.0357 (AMI)**, **0.0488 (FM)**, and **0.0352 (VM)**. These show that the reference rule is not universally optimal.

### 4. Repeated-subsampling stability

**Scripts:**

- [`sensibility_sampling/sampling_stability/kmst_sampling_stability.py`](sensibility_sampling/sampling_stability/kmst_sampling_stability.py)
- [`sensibility_sampling/sampling_stability/kmst_sampling_stability_plot_results.py`](sensibility_sampling/sampling_stability/kmst_sampling_stability_plot_results.py)

This experiment repeats random, **non-stratified** subsampling, with the reference neighborhood size `k0` recalculated from each sampled dataset.

| Dataset | Rows retained | Stability runs | Separate reference |
| --- | ---: | ---: | --- |
| `satimage` | 50% | 30 | Seed 42 |
| `pendigits` | 50% | 30 | Seed 42 |
| `letter` | 25% | 30 | Seed 42 |

The 30 predefined seeds contribute to the stability summaries. The original seed-42 sample is evaluated separately and excluded from the 30-run summary statistics. Results and logs for each dataset are stored in `sensibility_sampling/sampling_stability/results/`.

**Saved figure:** [PNG](sensibility_sampling/sampling_stability/results/kmst_repeated_subsampling_delta.png) · [PDF](sensibility_sampling/sampling_stability/results/kmst_repeated_subsampling_delta.pdf)

Each plotted marker is the mean paired score difference (Δ = k-MST score − Euclidean MST score) over 30 runs, with error bars representing **one standard deviation**. Positive differences favor k-MST. In the paper, all four mean differences favor k-MST on `satimage` and the Euclidean MST on `pendigits`; for `letter`, ARI and FM are near zero, whereas AMI and VM slightly favor the Euclidean MST.

**Scope:** This analysis examines variability in *external clustering scores* under different sampled subsets. It does **not** quantify agreement between the cluster assignments across runs.

### 5. Synthetic-data descriptor visualization — Fig. 1

**Script:** [`synthetic_data/generate_fig1_descriptor_heatmaps.py`](synthetic_data/generate_fig1_descriptor_heatmaps.py)

The script corresponds to the **four-panel synthetic-data visualization of the normalized determinant-based descriptor** discussed in the final manuscript. It includes a two-moons example. The figure is described in the article as using standardized two-dimensional data and the reference neighborhood rule `k = round(log2(n))`. The plotted quantity is the dataset-wise normalized determinant score defined above; the figure displays descriptor values, **not clustering assignments or a Euclidean-MST-versus-k-MST partition comparison**.

**Saved figure:** [PNG](synthetic_data/fig1/fig1_descriptor_heatmaps.png) · [PDF](synthetic_data/fig1/fig1_descriptor_heatmaps.pdf)

![Normalized determinant-based descriptor on four synthetic datasets](synthetic_data/fig1/fig1_descriptor_heatmaps.png)

## Installation and execution

A Python environment with NumPy, SciPy, scikit-learn, NetworkX, Matplotlib, and the dependencies imported by the experiment scripts (including `umap-learn` and `xgboost`) is required. There is no pinned environment or `requirements.txt` in this repository. The second experiment imports `HDBSCAN` from `sklearn.cluster`, so use a scikit-learn release providing that estimator.

```bash
python -m pip install numpy scipy scikit-learn networkx matplotlib umap-learn xgboost
```

Run from the repository root, with dataset selections and any output settings adjusted as needed:

```bash
# Main benchmark scripts (dataset selection is configured in the scripts)
python kmst_first_experiment.py
python kmst_second_experiment.py

# Neighborhood-size sensitivity and repeated subsampling
python sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py
python sensibility_sampling/sampling_stability/kmst_sampling_stability.py
python sensibility_sampling/sampling_stability/kmst_sampling_stability_plot_results.py

# Figure 1: normalized determinant-based descriptor on synthetic datasets
python synthetic_data/generate_fig1_descriptor_heatmaps.py
```

The examples above invoke the scripts; whether an output is regenerated at its archived path depends on each script's current save-directory configuration. OpenML-based dataset retrieval requires network access, and experiments can take substantial computational resources. Preserve copies of the published output files before rerunning scripts that overwrite them.

## Reproducibility notes and limitations

- **Connectivity:** The graph is union-symmetrized and augmented with a global Euclidean MST. The latter is formed from a dense complete-distance representation, so the implementation has an `O(n²)` memory component even though the augmented candidate graph contains `O(nk)` edges.
- **Cluster extraction:** Direct greedy WCSS/CH extraction evaluates candidate cuts repeatedly and incurs substantial computational cost (analyzed in the paper as `O(cn²m)`). Tree edge weights determine which candidate partitions are available, but are **not** an argument of the WCSS/CH scoring rule.
- **Neighborhood sensitivity:** The reference rule `k0 = round(log2(n))` provides a consistent benchmark setting, not an optimized value for every dataset.
- **Representation and random variation:** PCA used internally for descriptor estimation can produce variation when randomized SVD is selected. Supplementary sensitivity experiments hold that realization fixed within each sweep; main experimental runs may not.
- **Non-convex partitions:** WCSS favors compact groups and can select undesirable cuts even if edge reweighting discourages certain connections. Weight-aware cut-selection rules remain future work.
- **Evaluation scope:** Scores are calculated against reference labels. Supplying the reference number of clusters does not mean those labels participate in descriptor or edge-weight computation. The repeated-subsampling study characterizes metric variability, not partition agreement.
- **Performance claims:** The article reports aggregate clustering comparisons but does not establish runtime or peak-memory superiority over the evaluated baselines.

## Authors

Rodrigo P. Mendes · Gustavo H. Chavari · Alexandre L. M. Levada
