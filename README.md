# Shape operator based minimum spanning tree clustering for nonlinear data

**k-MST** is a curvature-aware minimum spanning tree (MST) clustering method for nonlinear and non-convex data. It augments Euclidean proximity with a local, shape-operator-inspired descriptor estimated from neighborhoods, uses this descriptor to reweight graph edges, extracts a minimum spanning tree, and obtains clusters through greedy tree cuts.

This repository accompanies the manuscript *Shape operator based minimum spanning tree clustering for nonlinear data* by Rodrigo P. Mendes, Gustavo H. Chavari, and Alexandre L. M. Levada. It contains the main benchmark scripts, neighborhood-size sensitivity and repeated-subsampling experiments, a controlled two-moons illustration, and exploratory synthetic-data visualizations.

## Method overview

The implementation follows these steps:

1. Build an exact Euclidean $k$-nearest-neighbor ($k$-NN) graph. Convert the directed neighbor relation to an undirected graph by **union symmetrization** (retain an edge if either endpoint identifies the other as a neighbor).
2. Add the edges of a **global Euclidean MST** as a connectivity backbone; verify that the augmented graph is connected.
3. At each sample, calculate a ridge-regularized local covariance matrix $\Sigma_i$ (ridge coefficient $10^{-4}$), construct a second-order Gram surrogate $\mathcal{H}_i=H_iH_i^{\top}$ using squared and cross-product eigenvector components, and evaluate

   $$
   \mathcal{S}_i=-\mathcal{H}_i\Sigma_i,\qquad K_i=\det(\mathcal{S}_i).
   $$

4. Normalize the **signed raw determinant scores** across the dataset by min-max scaling, and reweight candidate edges according to

   $$
   \widetilde K_i=\frac{K_i-K_{\min}}{K_{\max}-K_{\min}},
   \qquad
   w_C(i,j)=d_E(i,j)\bigl(\widetilde K_i+\widetilde K_j\bigr),
   $$

   where $d_E(i,j)$ is Euclidean distance. **No absolute value is applied to $K_i$ before normalization** in the main k-MST experiments.
5. Extract an MST from the reweighted graph.
6. Remove $c-1$ tree edges greedily to obtain $c$ clusters. At each step, evaluate candidate cuts and select the one minimizing within-cluster sum of squares (WCSS), implemented by **maximizing the equivalent Calinski–Harabasz (CH) index** for the fixed number of candidate clusters.

The experimental reference neighborhood size is

$$
k_0=\operatorname{round}(\log_2 n),
$$

where $n$ denotes the sample count. The number of clusters $c$ is set to the number of reference classes in the reported supervised-*evaluation* protocol: labels determine the requested cluster count and the external metrics, but are **not** used to compute the descriptor or edge weights.

**Interpretation.** The descriptor is representation-dependent and is not a classical intrinsic curvature invariant, nor a universal indicator of cluster boundaries or outliers. Its determinant sign depends on the working dimension: for $\mathcal{S}_i=-\mathcal{H}_i\Sigma_i$, min-max normalization orders determinant magnitudes in opposite directions for odd and even dimensions. The score can also depend on the covariance eigenbasis in repeated-eigenvalue subspaces. Thus, larger normalized scores imply larger edge costs *under the adopted formula* but should not be equated with greater classical curvature magnitude.

For the first benchmark and its two supplementary analyses, input features are standardized and datasets with more than 50 features are reduced to 25 principal components **only for descriptor estimation**. The Euclidean graph, MST edge lengths, and WCSS/CH evaluation remain in the standardized input space. The second benchmark applies the dataset-specific preprocessing described in the manuscript and in `kmst_second_experiment.py` before the same internal curvature-estimation rule.

## Repository structure

The following tree describes the contents of the supplied repository archive. Generated `__pycache__/` directories are omitted.

```text
.
├── README.md
├── kmst_first_experiment.py
├── kmst_second_experiment.py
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
├── synthetic_data/
│   ├── 2D_High_Curvature_Samples.png
│   ├── Heatmap_2D.png
│   └── synthetic_data.py
└── two_moons/
    ├── generate_two_moons_mst_comparison_v7.py
    ├── two_moons_mst_comparison_v7.pdf
    └── two_moons_mst_comparison_v7.png
```

Local editor settings such as `.vscode/settings.json` may exist in a developer checkout but were not present in the supplied archive; they are not required for reproducing the experiments. The `results/` folders preserve outputs and execution logs and can be overwritten when scripts are rerun.

## Experiments

### 1. Euclidean MST versus k-MST: main benchmark

`kmst_first_experiment.py` implements the comparison between Euclidean MST-based clustering and k-MST evaluated in the manuscript over **35 datasets**. The external indices are adjusted Rand index (**ARI**), adjusted mutual information (**AMI**), Fowlkes–Mallows (**FM**), and V-measure (**VM**).

Both methods use the same standardized data, candidate graph, connectivity backbone, requested cluster count, and CH/WCSS cut criterion; only the graph edge weights differ. In the manuscript, the baseline is evaluated at the reference neighborhood size $k_0$.

**Script selection:** the archived main script is an interactive/single-dataset experimental script, **not an automatic 35-dataset benchmark runner**. It currently selects `wine` and sweeps $k=2,\ldots,99$; edit its data-loading selection and neighborhood setting to reproduce a particular manuscript entry. When PCA is invoked internally, this original script does not explicitly set a PCA random state.

### 2. k-MST versus other clustering methods: main benchmark

`kmst_second_experiment.py` compares **k-MST, k-means, spectral clustering, and HDBSCAN**. The manuscript reports a **32-dataset** evaluation, using $k_0$ and dataset-specific preprocessing. The second benchmark uses UMAP with `random_state=42` only for the datasets named in its preprocessing branches; it is **not** an unconditional transformation for all high-dimensional datasets.

The documented comparator configuration is: k-means with `init='random'` and `n_init=1` averaged over 100 runs; spectral clustering with `affinity='nearest_neighbors'`; and HDBSCAN with `min_cluster_size=10` (HDBSCAN determines its own number of clusters).

**Script selection:** the archived file currently selects `iris` and executes one selected dataset at a time; it does not automatically run the full 32-dataset study.

### 3. Neighborhood-size sensitivity (35 datasets)

`sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py` executes the first benchmark collection while varying

$$
k\in\{2,\ldots,\min(99,n-1)\}.
$$

For each dataset and successful $k$, it records the four Euclidean MST scores, the four k-MST scores, and the paired differences ($\Delta=\text{k-MST}-\text{Euclidean MST}$). The Euclidean MST baseline is fixed within each dataset. Diagnostic plots can be enabled by setting `SAVE_PLOTS = True` and are then written to `sensibility_sampling/k_sensibility/results/figures/`.

For datasets with more than 50 features, the sensitivity script fixes the internal 25-component PCA representation with `random_state=42` and reuses that realization across all $k$ values. Consequently, a result at $k_0$ need not reproduce an original benchmark run that used a different randomized PCA realization.

Recorded outputs:

- `sensibility_sampling/k_sensibility/results/kmst_first_experiment_k_sensibility_batch_results.csv`
- `sensibility_sampling/k_sensibility/results/kmst_first_experiment_k_sensibility_batch_execution_log.txt`

**Recorded-data note:** the provided CSV has **3,370 successful rows** and one additional `SRBCT` row with `status=dataset_error`, missing numeric results. All valid `SRBCT` values ($k=2,\ldots,82$) have successful rows. When aggregating the archived data, filter for `status == 'ok'` and use the numeric `k` rows; the extra error row is not a measurement. The manuscript's median best-versus-$k_0$ score gaps—0.0564 (ARI), 0.0357 (AMI), 0.0488 (FM), and 0.0352 (VM)—were independently recalculated from the successful rows.

### 4. Repeated-subsampling stability

`sensibility_sampling/sampling_stability/kmst_sampling_stability.py` repeats random, **non-stratified** subsampling on three datasets, at a fixed $k_0$ calculated from each sampled dataset:

| Dataset | Fraction retained | Stability runs | Additional reference run |
| --- | ---: | ---: | ---: |
| `satimage` | 50% | 30 | Seed 42 |
| `pendigits` | 50% | 30 | Seed 42 |
| `letter` | 25% | 30 | Seed 42 |

Thirty predefined seeds are used for the summaries. Seed `42` is stored separately as `run_type=article_reference` and excluded from those 30-run statistics. The plots are generated from the archived result CSVs by `kmst_sampling_stability_plot_results.py`:

- [Repeated-subsampling stability (PNG)](sensibility_sampling/sampling_stability/results/kmst_repeated_subsampling_delta.png)
- [Repeated-subsampling stability (PDF)](sensibility_sampling/sampling_stability/results/kmst_repeated_subsampling_delta.pdf)

Each marker shows the mean paired difference $\Delta=\text{k-MST}-\text{Euclidean MST}$, with error bars representing **one sample standard deviation** over 30 runs. Positive differences favor k-MST. The recorded means favor k-MST on all four metrics for `satimage`, favor the Euclidean MST on all four for `pendigits`, and are approximately balanced or slightly negative for `letter`.

This analysis measures variability in **external clustering scores** under different sampled subsets; it does **not** measure agreement between cluster assignments across runs.

### 5. Controlled two-moons clustering illustration

`two_moons/generate_two_moons_mst_comparison_v7.py` generates the four-panel controlled comparison shown in the revised manuscript. Its configuration is **300 samples**, Gaussian noise standard deviation **0.15**, random seed **42**, **$k=8$**, and **$c=2$**. Both MSTs use the **same candidate graph** and **the same CH-based cut criterion**, differing only in whether edge weights are Euclidean or descriptor-reweighted.

The version 7 script was executed successfully with these settings. The trees share **222 of 299 edges**, and the resulting two-cluster partitions differ on **11 of 300 samples** after label alignment. The illustration is a controlled example of the edge-weighting effect, not proof of universal superiority.

- [Two-moons clustering comparison (PNG)](two_moons/two_moons_mst_comparison_v7.png)
- [Two-moons clustering comparison (PDF)](two_moons/two_moons_mst_comparison_v7.pdf)

The script accepts an optional `--output-prefix` argument; by default, running it from the repository root regenerates the files above.

### 6. Legacy synthetic-data visualizations

`synthetic_data/synthetic_data.py` generates exploratory 2D plots, including `2D_High_Curvature_Samples.png` and `Heatmap_2D.png`. **This older plotting script does not implement exactly the same descriptor protocol as the main k-MST benchmarks:** in particular, it applies an **absolute value to the raw determinant** and does not use the same covariance ridge step. Its visualizations must **not** be presented as direct plots of the signed determinant score used for edge reweighting in the main experiments. They are separate from the controlled version 7 two-moons comparison included in the revised manuscript.

The legacy script uses `seaborn`, interactive `plt.show()` calls, and saves image files to its **current working directory**. To write its outputs inside `synthetic_data/`, run it from that directory. It also generates `2D_Data.png`, which is not included in the supplied archive.

## Installation and running the scripts

Use a Python environment with NumPy, SciPy, scikit-learn, NetworkX, Matplotlib, UMAP (`umap-learn`), XGBoost, and Seaborn installed. The archive does not include a pinned `requirements.txt` or environment lockfile; these dependencies cover the imports visible in the included Python scripts. In particular, `kmst_second_experiment.py` imports `HDBSCAN` from `sklearn.cluster`, so a scikit-learn version supporting that class is necessary.

```bash
python -m pip install numpy scipy scikit-learn networkx matplotlib umap-learn xgboost seaborn
```

From the **repository root**:

```bash
# Main scripts: currently one selected dataset at a time
python kmst_first_experiment.py
python kmst_second_experiment.py

# Supplementary benchmark sweep and repeated subsampling
python sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py
python sensibility_sampling/sampling_stability/kmst_sampling_stability.py
python sensibility_sampling/sampling_stability/kmst_sampling_stability_plot_results.py

# Controlled two-moons illustration
python two_moons/generate_two_moons_mst_comparison_v7.py
```

To regenerate the **legacy** exploratory figures in the `synthetic_data/` folder:

```bash
cd synthetic_data
python synthetic_data.py
```

The main scripts may require selecting different datasets by editing their data-loading blocks. OpenML datasets require network access. The full neighborhood-size sweep and repeated-subsampling experiment can be computationally expensive, especially with the dense Euclidean connectivity backbone and greedy edge cutting. Regenerating experiments may overwrite the supplied CSVs, logs, and image outputs.

## Reproducibility and limitations

The revised manuscript distinguishes the **sparsity of the final candidate graph** from the **end-to-end resource consumption** of this implementation: constructing the global Euclidean connectivity backbone uses a complete-distance representation, requiring quadratic memory in sample count; greedy WCSS/CH edge-cut search is also costly. The implemented pipeline is not a general scalability claim.

Results depend on the neighborhood size, sampled examples, and working representation. The reference rule $k_0$ is used for standardized reporting and is not universally optimal. The fixed-PCA sensitivity and sampling-stability analyses control one source of variation, whereas the original main scripts do not always fix internal PCA randomness. The manuscript's statistical results describe aggregate differences across benchmark datasets and do not guarantee that k-MST wins for every dataset or metric.

## Authors

Rodrigo P. Mendes, Gustavo H. Chavari, and Alexandre L. M. Levada.
