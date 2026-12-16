# Shape operator based minimum spanning tree clustering for nonlinear data

Research implementation and experimental results accompanying the manuscript *Shape operator based minimum spanning tree clustering for nonlinear data*.

**Authors:** Rodrigo P. Mendes¹, Gustavo H. Chavari¹, Alexandre L. M. Levada¹, and Michel F. C. Haddad².

¹ Computing Department, Federal University of São Carlos (UFSCar), São Carlos, SP, Brazil.  
² Queen Mary University of London, London, UK.

## Overview

**k-MST** is a minimum spanning tree (MST) clustering method that combines Euclidean proximity with a local shape-operator-inspired descriptor. The method modifies the weights of candidate edges and thereby the tree topology and the partitions available to the subsequent greedy clustering procedure.

1. Construct an undirected Euclidean k-nearest-neighbor graph using union symmetrization and augment it with a global Euclidean MST backbone. Check graph connectivity.
2. For each sample, compute the regularized covariance $\Sigma_i$ of its local neighborhood (ridge $10^{-4}I$). Construct $H_i$ from the elementwise squares and pairwise products of the covariance eigenvectors.
3. Compute the signed determinant, normalize the scores across the dataset, and reweight the candidate edges:

$$
K_i=\det(-H_iH_i^\top\Sigma_i),\qquad
\widetilde K_i=\frac{K_i-K_{\min}}{K_{\max}-K_{\min}}.
$$

$$
w_C(i,j)=d_E(i,j)(\widetilde K_i+\widetilde K_j).
$$

4. Extract the MST of the reweighted graph. Greedily remove $c-1$ edges to obtain $c$ connected components, maximizing the Calinski–Harabasz (CH) index at each step, which is equivalent to minimizing within-cluster sum of squares (WCSS) for a fixed number of components.

The descriptor is representation-dependent; it is not an intrinsic curvature invariant or a universal boundary indicator. The clustering criterion uses sample coordinates and component memberships, not edge weights directly. Reweighting changes the candidate partitions through tree topology, while the WCSS criterion can still favor compact groups over curved reference classes.

## Contents

- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Main benchmark experiments](#main-benchmark-experiments)
- [Neighborhood sensitivity and subsampling](#neighborhood-sensitivity-and-subsampling)
- [Synthetic experiments](#synthetic-experiments)
- [Numerical stability and descriptor distribution](#numerical-stability-and-descriptor-distribution)
- [Descriptor ablation](#descriptor-ablation)
- [Partition agreement](#partition-agreement)
- [Archived results](#archived-results)
- [Statistical analysis](#statistical-analysis)
- [Reproducibility and computational measurements](#reproducibility-and-computational-measurements)

## Repository structure

The following tree highlights the scripts and result directories used in the experimental workflow. It is not an exhaustive listing of all files.

```text
.
├── README.md
├── requirements.txt
├── logger.py
├── kmst_first_experiment.py
├── kmst_second_experiment.py
├── results/
│   ├── results_first_experiment.csv / .txt
│   └── results_second_experiment_20261214_013001.csv / .txt
├── sensibility_sampling/
│   ├── k_sensibility/
│   │   ├── kmst_first_experiment_k_sensibility_batch.py
│   │   └── results/
│   └── sampling_stability/
│       ├── kmst_sampling_stability.py
│       ├── kmst_sampling_stability_plot_results.py
│       └── results/
├── synthetic_data/
│   ├── generate_fig1_descriptor_heatmaps.py
│   ├── kmst_synthetic_clustering.py
│   ├── plot_synthetic_clustering.py
│   ├── fig1/
│   └── results/
│       └── figures/
├── numerical_stability/
│   ├── kmst_descriptor_analysis.py
│   ├── kmst_perturbation_analysis.py
│   └── results/
├── ablation/
│   ├── kmst_ablation.py
│   └── results/
│       ├── kmst_ablation_20261214_015203_518438.csv
│       └── kmst_ablation_20261214_015203_518438.txt
└── partition_agreement/
    ├── kmst_partition_agreement.py
    └── results/
```

| Directory | Scientific purpose |
| --- | --- |
| [`results/`](results/) | Dataset-level clustering benchmarks and computational measurements |
| [`sensibility_sampling/`](sensibility_sampling/) | Neighborhood-size sensitivity and variability across sampled subsets |
| [`synthetic_data/`](synthetic_data/) | Descriptor visualization, controlled clustering experiments and diagnosis of available MST cuts |
| [`numerical_stability/`](numerical_stability/) | Descriptor distributions and sensitivity to very small input perturbations |
| [`ablation/`](ablation/) | Descriptor variants, MST topology, cut edges and partition agreement |
| [`partition_agreement/`](partition_agreement/) | Direct comparison of cluster assignments across algorithms |

## Installation

The archived benchmark environment used Python 3.10.0. Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate it using the command appropriate for your shell:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS Bash
source .venv/bin/activate
```

Install the dependencies listed in [`requirements.txt`](requirements.txt):

```bash
python -m pip install -r requirements.txt
```

Core packages include NumPy, SciPy, scikit-learn, NetworkX, umap-learn, Matplotlib, psutil and threadpoolctl. HDBSCAN is imported from `sklearn.cluster`. Real-world datasets are loaded from scikit-learn or OpenML; uncached OpenML datasets require internet access. Synthetic examples are generated by the scripts.

All execution commands below assume the repository root as the working directory. Preserve archived outputs before running experiments: some sensitivity scripts and plotting utilities use fixed output filenames. Main benchmarks and newer numerical experiments generate timestamped results.

## Main benchmark experiments

**Files:** [`kmst_first_experiment.py`](kmst_first_experiment.py), [`kmst_second_experiment.py`](kmst_second_experiment.py), [`logger.py`](logger.py).

Both pipelines use the reference neighborhood size $k_0=\mathrm{round}(\log_2 n)$, where $n$ is the retained sample count. Features are converted to numeric representations as required, processed with `numpy.nan_to_num`, and standardized. For more than 50 working features, PCA with 25 components is used **only for descriptor estimation**; graph distances and WCSS/CH are evaluated in the standardized working representation.

The number of reference classes supplies the requested cluster count for the MST methods, spectral clustering and k-means. Reference labels also supply the targets for external evaluation. They do not define the descriptor or edge weights. HDBSCAN determines its own cluster count.

| Method | Configuration |
| --- | --- |
| Euclidean MST | Euclidean candidate graph and greedy WCSS/CH cuts |
| k-MST | Same candidate graph and cut criterion, with descriptor-based edge reweighting |
| Spectral clustering | Nearest-neighbor affinity |
| HDBSCAN | `min_cluster_size=10` |
| k-means | Mean external scores over 100 fits (`init="random"`, `n_init=1`) |

The external metrics are adjusted Rand index (ARI), adjusted mutual information (AMI), Fowlkes–Mallows index (FM), and V-measure (VM).

### First benchmark: 35 datasets

The first benchmark focuses on the paired Euclidean MST and k-MST comparison. The script also records the other three clustering methods for computational benchmarking. Iris, Wine and Digits are loaded from scikit-learn; the other 32 datasets are retrieved from OpenML. Dataset names and versions are specified in the script.

| Dataset | Fraction retained |
| --- | ---: |
| `satimage`, `pendigits` | 50% |
| `letter` | 25% |

Subsampling is non-stratified and uses seed 42. The two MST methods use the same retained samples, graph, target cluster count and cut criterion.

```bash
python kmst_first_experiment.py
```

**Outputs:** [`results/results_first_experiment.csv`](results/results_first_experiment.csv) and [`results/results_first_experiment.txt`](results/results_first_experiment.txt) are the archived benchmark pair; the current logger creates timestamped pairs for new executions.

### Second benchmark: 32 datasets

The second benchmark focuses on comparisons against spectral clustering, HDBSCAN and k-means. The Euclidean MST baseline is also recorded in the archived run. Iris is loaded from scikit-learn, with 31 datasets from OpenML. Non-stratified sampling retains 50% of `artificial-characters` and `satimage`, and 25% of `letter`, with seed 42.

Thirteen datasets undergo UMAP before standardization (`random_state=42`):

| UMAP components | Datasets |
| ---: | --- |
| 100 | Six `AP_` datasets, `coil-20`, `cnae-9`, `tr41.wc` |
| 80 | `GLI`, `SRBCT` |
| 50 | `Lung`, `UMIST_Faces_Cropped` |

The remaining 19 datasets do not undergo UMAP. The dataset lists and preprocessing conditions are defined in the script.

```bash
python kmst_second_experiment.py
```

**Outputs:** [`results_second_experiment_20261214_013001.csv`](results/results_second_experiment_20261214_013001.csv) and its [TXT log](results/results_second_experiment_20261214_013001.txt).

### Reading the benchmark outputs

The shared `Logger` writes a CSV with one row per dataset and a TXT execution log containing environment information and progress. The archived first and second CSVs contain 89 and 95 columns, respectively.

| Column group | Interpretation |
| --- | --- |
| `dataset_name`, `n_samples`, `n_features`, `n_classes`, `nn` | Dataset and working representation |
| `euclidean_*`, `kmst_wcss_*`, `spectral_*`, `hdbscan_*`, `kmeans_*` | Method-level scores, timing and RSS measurements |
| `preprocessing_*`, `knn_graph_*`, `curvature_*`, `normalization_*`, `reweighting_*`, `euclidean_mst_*`, `kmst_mst_*` | Computational stages |
| `euclidean_total_elapsed`, `kmst_total_elapsed` | Sum of the relevant tree-processing stage times |
| `status`, `error` | Completion and error information |

The second CSV additionally identifies original and descriptor feature counts, UMAP use and version, dataset version, and summed k-means fit time. See [computational measurements](#reproducibility-and-computational-measurements) for the interpretation of runtime and memory fields.

## Neighborhood sensitivity and subsampling

### `sensibility_sampling/k_sensibility/`

This experiment studies how the neighborhood size affects the paired performance of Euclidean MST and k-MST. The sweep covers the 35 datasets of the first benchmark, evaluating $k=2,\ldots,\min(99,n-1)$. PCA uses seed 42 where applicable. Consequently, scores at $k_0$ need not exactly reproduce the main benchmark, where PCA is not explicitly seeded.

```bash
python sensibility_sampling/k_sensibility/kmst_first_experiment_k_sensibility_batch.py
```

The [`results/`](sensibility_sampling/k_sensibility/results/) directory contains:

- `kmst_first_experiment_k_sensibility_batch_results.csv`: external clustering scores by dataset and neighborhood size, including paired differences (k-MST minus Euclidean MST).
- `kmst_first_experiment_k_sensibility_batch_execution_log.txt`: execution progress and errors.

The archived sensitivity CSV contains 3,370 successful evaluations and one additional dataset-error record for SRBCT. Use rows with `status=ok` for numerical aggregation.

The sweep assesses the reference neighborhood rule relative to alternative values. It does not select a ground-truth-optimized neighborhood for the main benchmark.

### `sensibility_sampling/sampling_stability/`

This experiment measures variability under repeated non-stratified subsampling. It uses the first benchmark's fractions for `satimage` (50%), `pendigits` (50%) and `letter` (25%), and evaluates $k_0$ on each retained subset. Thirty predefined sampling seeds are used. The seed-42 reference is stored as a distinct row in each dataset CSV (`run_type=article_reference`) and excluded from the 30-run summary.

```bash
python sensibility_sampling/sampling_stability/kmst_sampling_stability.py
python sensibility_sampling/sampling_stability/kmst_sampling_stability_plot_results.py
```

The first script runs the clustering comparisons and writes per-dataset `<dataset>-kmst_sampling_stability_results.csv` and `<dataset>-kmst_sampling_stability_execution_log.txt` files in [`results/`](sensibility_sampling/sampling_stability/results/). The second script reads these CSVs and generates `kmst_repeated_subsampling_delta.png` and `.pdf` in the same directory.

The figure reports mean paired score differences (k-MST minus Euclidean MST) with one standard deviation across the 30 sampled subsets. Positive differences favor k-MST. This is variability of external scores under changing samples, not direct agreement between assignments on different subsets.

## Synthetic experiments

[`synthetic_data/`](synthetic_data/) contains complementary experiments that distinguish descriptor visualization, clustering quality and the partitions available under a given tree topology.

| Dataset | Samples | Reference classes | Generation parameters |
| --- | ---: | ---: | --- |
| Gaussian Blob | 500 | 1 | Center (4.5, 3.0), standard deviation 1.0 |
| Two Blobs | 500 | 2 | Centers (1, -4) and (-6, -10), standard deviation 1.1 |
| Anisotropic Clusters | 500 | 2 | Centers (-1.5, -2) and (1, 3), standard deviations 0.9 and 1.4; partial linear transformation |
| Two Moons | 1,000 | 2 | Noise 0.1 |

### Descriptor heatmaps

[`generate_fig1_descriptor_heatmaps.py`](synthetic_data/generate_fig1_descriptor_heatmaps.py) generates the four two-dimensional examples for seed 42, estimates the descriptor, and produces visualization files under [`fig1/`](synthetic_data/fig1/).

```bash
python synthetic_data/generate_fig1_descriptor_heatmaps.py
```

[Descriptor heatmaps](synthetic_data/fig1/fig1_descriptor_heatmaps.png) use `USE_LOG=True` to display min–max-normalized `log(abs(K) + 1e-300)`. This display transformation is distinct from the signed normalization used for clustering edge weights.

### Clustering and single-edge cut diagnostics

[`kmst_synthetic_clustering.py`](synthetic_data/kmst_synthetic_clustering.py) compares the two MST methods across four datasets and 21 realizations (seed 42 and seeds 0–19). The clustering representation is standardized. Gaussian Blob has one class and therefore requires no cut; CH is undefined in this case.

For Two Moons, the script additionally examines each possible single-edge cut of each MST and identifies the partition with the highest reference-label ARI, breaking ties by CH. This is a **label-based diagnostic**, not part of the unsupervised clustering algorithm. It distinguishes a limitation of the available MST partitions from a limitation of the WCSS selection criterion.

```bash
python synthetic_data/kmst_synthetic_clustering.py
```

Three CSVs and a TXT report share a timestamp in [`synthetic_data/results/`](synthetic_data/results/):

| File pattern | Unit of observation | Main contents |
| --- | --- | --- |
| `results_synthetic_<timestamp>.csv` | Dataset × seed × method | External scores, WCSS, CH, selected cuts, interclass edges and best-ARI cut diagnostics |
| `results_synthetic_partitions_*.csv` | Sample × realization × method | Original 2D coordinates, reference labels, predicted labels and alternative labels (Two Moons) |
| `results_synthetic_edges_*.csv` | MST edge × realization × method | Endpoints, weight, selected-cut and alternative-cut indicators |
| `results_synthetic_*.txt` | Execution report | Configuration, environment and results |

The three CSVs share the realization identifiers `dataset_name`, `seed` and `method`. To associate edges with samples, additionally match `source` and `target` to `sample_index` within each realization. The archived run contains 168 evaluations, 105,000 sample records and 104,832 edge records.

### Plotting archived results

[`plot_synthetic_clustering.py`](synthetic_data/plot_synthetic_clustering.py) reads the summary, partition and edge CSVs to visualize the seed-42 partitions and the Two Moons cut comparison. The current documented `TIMESTAMP` setting is `20261214_021320_498370`; to plot a new run, use its shared timestamp instead.

```bash
python synthetic_data/plot_synthetic_clustering.py
```

Figures are stored under [`synthetic_data/results/figures/`](synthetic_data/results/figures/) in PNG and PDF formats.

## Numerical stability and descriptor distribution

[`numerical_stability/`](numerical_stability/) isolates numerical properties of the descriptor from the ordinary benchmark runs. Both scripts use the reference neighborhood rule, full-SVD PCA when the working dimension exceeds 50, and one BLAS thread. These settings reduce sources of numerical variability but are different from the default PCA settings in the main benchmarks.

### Descriptor distribution

[`kmst_descriptor_analysis.py`](numerical_stability/kmst_descriptor_analysis.py) analyzes the 35 datasets of the first benchmark, retaining its sampling fractions. It records the raw and normalized descriptor ranges, numbers of distinct and nonfinite values, effective descriptor dimension, standardized sample uniqueness before PCA, and concentration of normalized scores near the endpoints of the unit interval.

```bash
python numerical_stability/kmst_descriptor_analysis.py
```

The `kmst_descriptor_analysis_*.csv` file contains one row per dataset. Relevant fields include `raw_min`, `raw_max`, `raw_nonfinite`, `normalized_q1`, `normalized_q3`, `normalized_iqr`, `normalized_distinct`, `pct_below_001`, `pct_above_099` and `pct_either_extreme`. The TXT report provides readable summaries. These statistics characterize the numerical distribution, not the physical meaning of a high descriptor value.

### Descriptor perturbations and tree comparisons

[`kmst_perturbation_analysis.py`](numerical_stability/kmst_perturbation_analysis.py) uses `iris`, `digits`, `led7`, `AP_Uterus_Kidney` and `AP_Colon_Prostate`. For each dataset, it computes an unperturbed reference and 20 perturbed descriptors using seeds 0–19:

$$
X'=X\odot(1+10^{-12}Z),\qquad Z_{ij}\sim\mathcal{N}(0,1).
$$

Only the descriptor input is perturbed; each descriptor vector is independently normalized. On `AP_Colon_Prostate`, the graph distances and WCSS inputs remain fixed, allowing the study of changes in MST edges, selected cuts, cluster assignments and external scores relative to both the Euclidean tree and unperturbed k-MST.

```bash
python numerical_stability/kmst_perturbation_analysis.py
```

The `kmst_perturbation_analysis_*.csv` file includes five reference rows, 100 perturbation rows and one additional Euclidean tree row (106 records). `max_abs_diff`, `mean_abs_diff`, `pct_above_001` and `spearman` describe descriptor changes. Fields prefixed by `euclidean_` or `reference_` report topology, partition agreement and metric differences where applicable. Tree-level fields are not populated for the other four datasets. The TXT report records the corresponding results and comparisons.

Both scripts write CSV/TXT pairs to [`numerical_stability/results/`](numerical_stability/results/). This analysis tests numerical sensitivity under a specified perturbation protocol; it does not establish general robustness to measurement noise or across all datasets.

## Descriptor ablation

[`ablation/kmst_ablation.py`](ablation/kmst_ablation.py) uses the first benchmark's 35 datasets, preprocessing, subsampling (seed 42) and neighborhood size $k_0$. For each dataset, the script computes the normalized descriptor and builds the candidate graph once. Each variant reweights a copy of this graph using the sum of the endpoint scores, extracts an MST and applies the same greedy WCSS/CH cuts.

| Variant | Score assigned to each sample | Runs per dataset |
| --- | --- | ---: |
| `constant` | 0.5 at every vertex, preserving Euclidean edge weights and defining the reference tree and partition | 1 |
| `original` | The sample's normalized k-MST descriptor | 1 |
| `shuffled` | A random permutation of the original scores, preserving their distribution across the dataset | 20 |
| `uniform` | An independent draw from the uniform distribution on $[0,1)$ | 20 |

Both randomized variants use seeds 0–19 with `numpy.random.default_rng`. These seeds control the score permutations and uniform draws. Because descriptor estimation uses PCA without an explicit random state when there are more than 50 features, the seeds do not guarantee exact reproduction of the original descriptor. The archived batch completed all **1,470 runs** with `status=OK` (42 per dataset).

```bash
python ablation/kmst_ablation.py
```

ARI, AMI, FM and VM measure agreement with the reference classes. Separately, `partition_agreement_ari` compares each partition with the `constant` partition. The script compares undirected MST edge sets and cut edge sets against their respective `constant` references. It counts shared edges and reference edges missing from the variant, expressing changes as a percentage of the corresponding reference set. Interclass edges connect different reference classes and are counted over the entire MST before cutting.

Each invocation writes a timestamped pair to [`ablation/results/`](ablation/results/). The archived files are:

- [`kmst_ablation_20261214_015203_518438.csv`](ablation/results/kmst_ablation_20261214_015203_518438.csv) contains one row per run with dataset metadata, variant, seed (blank for `constant` and `original`), external scores, MST and cut comparisons, the list of cut edges, partition agreement, interclass edge counts and percentages, status and error details.
- [`kmst_ablation_20261214_015203_518438.txt`](ablation/results/kmst_ablation_20261214_015203_518438.txt) records the environment, protocol, preparation time per dataset, individual results, elapsed seconds per run and a process RSS reading in MiB after each run.

## Partition agreement

[`partition_agreement/kmst_partition_agreement.py`](partition_agreement/kmst_partition_agreement.py) performs a separate targeted experiment on `GLI`, `AP_Breast_Kidney`, `AP_Colon_Kidney` and `AP_Colon_Prostate`, using the second benchmark's UMAP configurations (80 components for GLI, 100 for the AP datasets, seed 42).

For each dataset, it obtains one k-MST partition, one spectral partition, one HDBSCAN partition and 100 independently initialized k-means partitions (103 records per dataset). The purpose is to determine whether two methods produce the same assignments, rather than merely similar external scores.

```bash
python partition_agreement/kmst_partition_agreement.py
```

The `partition_agreement_*.csv` and corresponding TXT report are saved in [`partition_agreement/results/`](partition_agreement/results/). The CSV contains 412 records with these field groups:

| Fields | Interpretation |
| --- | --- |
| `dataset`, `method`, `run` | Experiment identifiers |
| `ari`, `ami`, `fm`, `vm` | Scores against reference classes |
| `ari_vs_kmst` | ARI between the method's assignments and the k-MST assignments |
| `identical_to_kmst`, `identical_count`, `total_runs` | Partition identity and method-level counts |
| `labels` | Cluster assignment vector |
| `error` | Execution error, if any |

An ARI of 1 between partitions means their assignments agree up to a permutation of cluster identifiers. The TXT report also stores reference labels and per-method means. Counts repeated across rows of the same dataset and method are summaries and should not be summed across those rows. These are new targeted runs, not recovered assignments from historical benchmark tables.

## Archived results

The following CSVs identify the completed recorded runs. Record counts exclude headers. Use the matching TXT logs, where available, for configuration and execution details.

| Archived CSV | Records |
| --- | ---: |
| [`results_first_experiment.csv`](results/results_first_experiment.csv) | 35 |
| [`results_second_experiment_20261214_013001.csv`](results/results_second_experiment_20261214_013001.csv) | 32 |
| [`results_synthetic_20261214_021320_498370.csv`](synthetic_data/results/results_synthetic_20261214_021320_498370.csv) | 168 |
| [`results_synthetic_edges_20261214_021320_498370.csv`](synthetic_data/results/results_synthetic_edges_20261214_021320_498370.csv) | 104,832 |
| [`results_synthetic_partitions_20261214_021320_498370.csv`](synthetic_data/results/results_synthetic_partitions_20261214_021320_498370.csv) | 105,000 |
| [`kmst_descriptor_analysis_20261214_033609_067485.csv`](numerical_stability/results/kmst_descriptor_analysis_20261214_033609_067485.csv) | 35 |
| [`kmst_perturbation_analysis_20261214_034720_231840.csv`](numerical_stability/results/kmst_perturbation_analysis_20261214_034720_231840.csv) | 106 |
| [`kmst_ablation_20261214_015203_518438.csv`](ablation/results/kmst_ablation_20261214_015203_518438.csv) | 1,470 |
| [`partition_agreement_20261214_081248_150710.csv`](partition_agreement/results/partition_agreement_20261214_081248_150710.csv) | 412 |

Use CSV precision for numerical analyses rather than rounded values printed in logs. Check `status` and/or `error` fields where present, and treat blank fields as unavailable or inapplicable, not as zero. Keep historical manuscript tables, archived benchmark reruns and targeted analyses distinct: identical protocols do not imply identical numerical results for every execution.

## Statistical analysis

The manuscript uses paired comparisons at the dataset level for real-world benchmarks:

- **First benchmark:** two-sided Wilcoxon signed-rank tests comparing k-MST with Euclidean MST, with Holm correction across the four external metrics.
- **Second benchmark:** Friedman omnibus tests comparing k-MST, spectral clustering, HDBSCAN and k-means for each metric, followed by paired two-sided Wilcoxon signed-rank tests comparing k-MST with each of the three baselines. Holm correction is performed separately within each metric for these three comparisons.
- **Zero differences:** the second benchmark's reported comparisons use Pratt's convention, which includes zeros in the ranking but excludes their signed contributions. A supplementary comparison with the conventional Wilcoxon procedure that removes zeros examines sensitivity to this choice. The analysis of the archived second run uses a zero-difference tolerance of $10^{-14}$.
- **Descriptor ablation.** For each dataset and metric, the analysis averages the 20 runs of each randomized variant separately. The 35 datasets serve as paired units for two-sided Wilcoxon signed-rank tests comparing `original` with `constant`, `shuffled` and `uniform`. Holm correction covers all 12 comparisons (three controls × four metrics). The analysis uses a tolerance of $10^{-12}$ to identify zero differences and checks both Pratt’s convention and the convention of discarding zeros before ranking.
- **Additional analyses:** UMAP-stratified comparisons distinguish datasets with and without UMAP; they do not establish its causal effect. Synthetic paired comparisons use the corresponding realizations as pairs.

The experiment CSVs supply the observations for these analyses. The statistical procedures described here are manuscript-level analyses; the execution commands above do not imply that a separate script automatically generates the statistical tables.

## Reproducibility and computational measurements

### Numerical and experimental settings

The benchmark logs record Python 3.10.0, NumPy 1.26.2, SciPy 1.11.3, scikit-learn 1.4.2, NetworkX 3.1, and umap-learn 0.5.7, on a Windows system with 12 logical CPUs and approximately 15.91 GiB of RAM. Consult `requirements.txt` and the individual execution logs for the complete dependencies and environment.

- **Randomness:** the main scripts do not explicitly seed PCA, spectral clustering or k-means. PCA may select a randomized solver. Fixed UMAP and subsampling seeds do not guarantee identical partitions across executions. The sensitivity sweep and full-SVD analyses use distinct PCA settings.
- **Descriptor conditioning:** the descriptor depends on the representation and covariance eigenbasis, particularly near repeated eigenvalues. Its sign depends on dimension parity. Small determinants may underflow, and the main min–max formula is undefined for constant scores. Normalized scores are not direct measurements of intrinsic curvature.
- **Preprocessing:** distinguish original features, the working representation used for graph distances and clustering, and the optional PCA representation used only for descriptor estimation. Preserve dataset versions, retained samples and preprocessing choices when comparing results.

### Runtime and memory

[`logger.py`](logger.py) measures elapsed time in seconds using `time.perf_counter()`. Tree-method totals sum graph construction, MST extraction and greedy partitioning, with descriptor estimation, normalization and reweighting added for k-MST. They exclude shared preprocessing and external scoring. The second benchmark's preprocessing includes dataset-specific UMAP and subsampling.

Spectral and HDBSCAN times cover fitting. `kmeans_elapsed` covers 100 fits and scoring; `kmeans_fit_elapsed`, recorded in the second benchmark, is the summed fit-only time. These timings should be interpreted in the context of the respective protocols rather than as identical measurement boundaries.

For the two main benchmarks, memory measurements are **process-level resident set size (RSS)** in MiB, recorded at stage boundaries and sampled at a nominal 10 ms interval. The synthetic experiment reports process RSS in bytes after each method. Peaks can include allocations retained from earlier stages and can miss short-lived allocations. They are not incremental memory requirements or isolated measurements of each method. Concurrent workloads may also influence elapsed times; other experiments ran concurrently during the second benchmark.

Dense graph construction requires quadratic memory in the number of samples, and greedy evaluation of candidate cuts can be computationally expensive. Runtime and memory results should therefore be interpreted in the context of dataset size, representation, environment and measurement protocol.
