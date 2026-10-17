#!/usr/bin/env python3
"""
Standalone script for Fig. 1: determinant-based descriptor on four synthetic
two-dimensional datasets (Gaussian blob, two blobs, anisotropic clusters, and
two moons).

Descriptor (same estimator as the k-MST experiments, codes/kmst_old.py):
  for each sample x_i, take its k = round(log2 n) nearest neighbors (x_i itself
  excluded), compute their sample covariance (np.cov) plus a 1e-4 ridge,
  sort the covariance eigenvectors by decreasing eigenvalue, build
  H = [U_j^2 | U_j * U_l] (elementwise squares and cross-products), and set
      S_i = -(H H^T) Sigma_i,   K_i = det(S_i).
  The descriptor is computed on standardized data; points are drawn in their
  original coordinates.

Colors: dataset-wise min-max normalization of log K_i when USE_LOG = True
(K_i spans several orders of magnitude; in 2-D K_i > 0, so the logarithm
preserves the ordering of K_i). With USE_LOG = False the colors are the
min-max-normalized K_i itself, i.e. the K~_i used for edge reweighting.

Requirements: numpy, scikit-learn, matplotlib.
Usage:        python generate_fig1_descriptor_heatmaps.py
"""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.neighbors import NearestNeighbors

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
RIDGE = 1e-4
USE_LOG = True
COLORBAR_LABEL = r"Min-max normalized $K_i$"
OUTPUT = Path(__file__).resolve().parent / "fig1" / "fig1_descriptor_heatmaps"


# =============================================================================
# Data
# =============================================================================

def make_datasets(seed):
    blob, _ = make_blobs(n_samples=500, centers=[[4.5, 3.0]], cluster_std=1.0, random_state=seed)

    two_blobs, _ = make_blobs(n_samples=500, centers=[[1.0, -4.0], [-6.0, -10.0]],
                              cluster_std=1.1, random_state=seed)

    anisotropic, _ = make_blobs(n_samples=500, centers=[[-1.5, -2.0], [1.0, 3.0]],
                                cluster_std=[0.9, 1.4], random_state=seed)
    lower = anisotropic[:, 1] < 0.5
    anisotropic[lower] = anisotropic[lower] @ np.array([[1.6, 0.15], [0.0, 0.45]])

    moons, _ = make_moons(n_samples=1000, noise=0.1, random_state=seed)

    return [
        ("(a) Gaussian blob", blob),
        ("(b) Two blobs", two_blobs),
        ("(c) Anisotropic clusters", anisotropic),
        ("(d) Two moons", moons),
    ]


def standardize(data):
    standard_deviations = data.std(axis=0)
    standard_deviations[standard_deviations == 0] = 1
    return (data - data.mean(axis=0)) / standard_deviations


# =============================================================================
# Shape-operator-based descriptor
# =============================================================================

def determinant_descriptor(data, neighbor_count):
    """K_i = det(-(H_i H_i^T) Sigma_i) for every sample."""
    sample_count, feature_count = data.shape

    neighbors = NearestNeighbors(n_neighbors=neighbor_count + 1).fit(data)
    _, indices = neighbors.kneighbors(data)
    indices = indices[:, 1:]  # exclude the query point itself

    scores = np.zeros(sample_count)
    for sample_index in range(sample_count):
        covariance = np.cov(data[indices[sample_index]].T)
        covariance = covariance + RIDGE * np.eye(feature_count)

        eigenvalues, eigenvectors = np.linalg.eig(covariance)
        eigenvectors = np.real(eigenvectors[:, np.argsort(eigenvalues)[::-1]])

        squared = eigenvectors ** 2
        cross_products = [
            eigenvectors[:, first] * eigenvectors[:, second]
            for first in range(feature_count)
            for second in range(first + 1, feature_count)
        ]
        second_order = np.column_stack((squared, *cross_products))

        shape_operator = -(second_order @ second_order.T) @ covariance
        scores[sample_index] = np.linalg.det(shape_operator)

    return scores


def minmax(values):
    value_range = np.ptp(values)
    if value_range == 0:
        return np.zeros_like(values)
    return (values - values.min()) / value_range


def color_values(data):
    neighbor_count = round(math.log2(len(data)))
    determinant = determinant_descriptor(standardize(data), neighbor_count)
    if USE_LOG:
        determinant = np.log(np.abs(determinant) + 1e-300)
    return minmax(determinant)


# =============================================================================
# Figure
# =============================================================================

def main():
    figure, axes = plt.subplots(1, 4, figsize=(7.2, 1.95))

    for axis, (title, data) in zip(axes, make_datasets(SEED)):
        values = color_values(data)
        order = np.argsort(values)  # draw high values on top
        points = axis.scatter(data[order, 0], data[order, 1], c=values[order],
                              cmap="coolwarm", vmin=0, vmax=1, s=4, linewidths=0)
        axis.set_title(title, fontsize=7.5, pad=3)
        axis.tick_params(labelsize=5.5, length=2)
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)

    figure.tight_layout(rect=(0, 0, 0.93, 1), w_pad=0.6)
    colorbar_axis = figure.add_axes([0.945, 0.17, 0.012, 0.68])
    colorbar = figure.colorbar(points, cax=colorbar_axis)
    colorbar.set_label(COLORBAR_LABEL, fontsize=6.5)
    colorbar.ax.tick_params(labelsize=5.5)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(OUTPUT.with_suffix(suffix), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    print(f"Saved {OUTPUT.with_suffix('.png')}")
    print(f"Saved {OUTPUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
