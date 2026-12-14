"""Analyze Gaussian curvature descriptors with full PCA and one BLAS thread."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn import datasets, preprocessing
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


LOCAL = {"iris": datasets.load_iris, "wine": datasets.load_wine,
         "digits": datasets.load_digits}
OPENML = """
mfeat-karhunen energy-efficiency spectrometer car-evaluation thyroid-new
arrhythmia Touch2 seeds Satellite Lung led24 led7 vowel soybean user-knowledge
hayes-roth steel-plates-fault MLL vote zoo GLI SRBCT AP_Uterus_Kidney
AP_Ovary_Kidney AP_Omentum_Kidney AP_Ovary_Lung AP_Prostate_Ovary
AP_Colon_Prostate satimage pendigits letter page-blocks
""".split()
FRACTIONS = {"satimage": 0.5, "pendigits": 0.5, "letter": 0.25}
FIELDS = """
dataset version n m effective_dimension k distinct_samples raw_min raw_max
raw_distinct raw_nonfinite normalized_min normalized_max normalized_mean
normalized_std normalized_median normalized_q1 normalized_q3 normalized_iqr
normalized_distinct normalized_nonfinite pct_below_001 pct_above_099
pct_either_extreme seconds status error
""".split()


def load_samples(name, version):
    if name in LOCAL:
        source = LOCAL[name]()
    else:
        source = datasets.fetch_openml(name=name, version=version)
    data, target = source.data, source.target
    if name in FRACTIONS:
        data, _, target, _ = train_test_split(
            data, target, train_size=FRACTIONS[name], random_state=42
        )
    if isinstance(data, csr_matrix):
        data = data.toarray()
    elif not isinstance(data, np.ndarray):
        columns = data.select_dtypes(["category"]).columns
        data[columns] = data[columns].apply(lambda column: column.cat.codes)
        data = data.to_numpy()
    return data, target


def curvature_estimation(data, k):
    n, m = data.shape
    if m > 50:
        m = 25
        data = PCA(n_components=m, svd_solver="full").fit_transform(data)

    neighbors = NearestNeighbors(n_neighbors=k + 1, metric="euclidean",
                                 algorithm="auto").fit(data)
    indices = neighbors.kneighbors(data, return_distance=True)[1][:, 1:]
    squared = np.zeros((m, m))
    cross = np.zeros((m, m * (m - 1) // 2))
    curvatures = np.zeros(n)

    for i in range(n):
        patch = data[indices[i]]
        first = np.cov(patch.T) + 0.0001 * np.eye(m)
        values, vectors = np.linalg.eig(first)
        basis = vectors[:, values.argsort()[::-1]]

        # Only quadratic columns enter the second fundamental form.
        column = 0
        for j in range(m):
            squared[:, j] = basis[:, j] ** 2
            for other in range(j + 1, m):
                cross[:, column] = basis[:, j] * basis[:, other]
                column += 1
        # Preserve the original matrix layout and transpose (no conjugation).
        design = np.column_stack((np.ones(m), basis, squared, cross))
        H = design[:, m + 1:]
        second = np.dot(H, H.T)
        shape = -np.dot(second, first)
        curvatures[i] = np.linalg.det(shape)
    return curvatures


def describe(raw, row):
    low, high = np.min(raw), np.max(raw)
    row.update(raw_min=low, raw_max=high, raw_distinct=np.unique(raw).size,
               raw_nonfinite=np.count_nonzero(~np.isfinite(raw)))
    if row["raw_nonfinite"]:
        row.update(status="nonfinite_raw", error="Raw descriptor contains NaN or infinity.")
        return
    if low == high:
        row.update(status="constant_raw", error="Min-max normalization is undefined.")
        return

    span = high - low
    normalized = (raw - low) / span
    row["normalized_nonfinite"] = np.count_nonzero(~np.isfinite(normalized))
    if not np.isfinite(span) or row["normalized_nonfinite"]:
        row.update(status="nonfinite_normalization",
                   error="Nonfinite range or normalized descriptor.")
        return

    q1, median, q3 = np.percentile(normalized, [25, 50, 75])
    below = normalized < 0.01
    above = normalized > 0.99
    row.update(
        normalized_min=np.min(normalized), normalized_max=np.max(normalized),
        normalized_mean=np.mean(normalized), normalized_std=np.std(normalized),
        normalized_median=median, normalized_q1=q1, normalized_q3=q3,
        normalized_iqr=q3 - q1, normalized_distinct=np.unique(normalized).size,
        pct_below_001=100 * below.mean(), pct_above_099=100 * above.mean(),
        pct_either_extreme=100 * (below | above).mean(), status="ok"
    )
    if row["normalized_distinct"] == 1:
        row.update(status="constant_normalized", error="Normalized descriptor is constant.")


def analyze(name):
    start = perf_counter()
    version = "builtin" if name in LOCAL else (3 if name == "steel-plates-fault" else 1)
    metadata = dict(dataset=name, version=version)
    try:
        data, target = load_samples(name, version)
        n, m = data.shape
        metadata.update(n=n, m=m, effective_dimension=25 if m > 50 else m)
    except Exception as exc:
        yield dict(metadata, status="load_error", error=f"{type(exc).__name__}: {exc}",
                   seconds=perf_counter() - start)
        return

    k = round(np.log2(n))
    start = perf_counter()
    row = dict(metadata, k=k)
    try:
        target = preprocessing.LabelEncoder().fit_transform(target)
        data = preprocessing.scale(np.nan_to_num(data))
        row["distinct_samples"] = np.unique(data, axis=0).shape[0]
        if k >= n:
            row.update(status="invalid_k", error="k + 1 exceeds the sample count.")
        else:
            describe(curvature_estimation(data, k), row)
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
    row["seconds"] = perf_counter() - start
    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iris-only", action="store_true",
                        help="Analyze only Iris for initial validation.")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = folder / f"kmst_descriptor_analysis_{timestamp}"
    names = ["iris"] if args.iris_only else [*LOCAL, *OPENML]
    print(f"Output: {base}.csv and {base}.txt", flush=True)
    with threadpool_limits(limits=1, user_api="blas"), \
            base.with_suffix(".csv").open("x", newline="", encoding="utf-8") as table, \
            base.with_suffix(".txt").open("x", encoding="utf-8") as report:
        writer = csv.DictWriter(table, fieldnames=FIELDS)
        writer.writeheader()
        report.write(
            f"Gaussian curvature descriptor analysis | {timestamp}\n"
            "Full PCA for m > 50 | One BLAS thread | k = round(log2(n))\n"
            "Distinct samples are counted after scaling and before PCA.\n"
            "Standard deviation uses ddof=0. Extremes are < 0.01 or > 0.99.\n"
            "Seconds include preprocessing and analysis per k, or time to load failure.\n"
            "Blank fields indicate unavailable results.\n"
        )
        for index, name in enumerate(names, 1):
            print(f"[{index}/{len(names)}] Loading {name}", flush=True)
            for row in analyze(name):
                writer.writerow(row)
                report.write("\n" + " | ".join(f"{key}={row.get(key, '')}" for key in FIELDS) + "\n")
                table.flush()
                report.flush()
                print(f"  {name} k={row.get('k', '-')} {row['status']} "
                      f"{row['seconds']:.3f}s {row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
