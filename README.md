# Shape-Operator-Based Minimum Spanning Tree Clustering for Nonlinear Data

k-MST is a curvature-aware minimum spanning tree (MST) clustering method designed for datasets with nonlinear and non-convex structures. Classical MST-based approaches rely primarily on Euclidean distances and can be sensitive to boundary effects, irregular sampling, noise, and outliers. k-MST supplements Euclidean proximity with a local shape-operator-based geometric descriptor computed from point-cloud neighborhoods.

The method follows these main steps:

1. Construct an exact Euclidean \(k\)-nearest-neighbor (\(k\)-NN) graph and apply union symmetrization.
2. Augment the graph with a global Euclidean MST backbone to guarantee connectivity.
3. Estimate a shape-operator-based local geometric score for each sample.
4. Normalize the scores dataset-wise to \([0,1]\) and reweight each graph edge according to its Euclidean length and the scores of its two endpoints.
5. Extract the MST of the curvature-aware graph.
6. Greedily remove \(c-1\) tree edges to obtain \(c\) clusters. At each iteration, all remaining edges are evaluated and the edge producing the smallest within-cluster sum of squares (WCSS) is selected. In the implementation, this is performed through the mathematically equivalent maximization of the Calinski–Harabasz index.

The curvature-aware reweighting is intended to favor connections through locally homogeneous regions while penalizing edges incident to stronger geometric transitions. The experimental evaluation compares k-MST with a Euclidean MST baseline and with classical and graph-based clustering methods. Across the evaluated benchmark collections, the results indicate a statistically supported aggregate advantage, although no method is expected to dominate every dataset.

The reported experiments use the data-adaptive neighborhood rule

\[
k = \operatorname{round}(\log_2 n),
\]

where \(n\) is the number of samples. Here, \(k\) denotes the neighborhood size and \(c\) denotes the requested number of clusters.