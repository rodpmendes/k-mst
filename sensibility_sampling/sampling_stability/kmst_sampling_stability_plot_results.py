import csv
from pathlib import Path
import statistics
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Paths
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

FILES = {
    "satimage": RESULTS_DIR / "satimage-kmst_sampling_stability_results.csv",
    "pendigits": RESULTS_DIR / "pendigits-kmst_sampling_stability_results.csv",
    "letter": RESULTS_DIR / "letter-kmst_sampling_stability_results.csv",
}

# Output names
OUTPUT_PNG = RESULTS_DIR / "kmst_repeated_subsampling_delta.png"
OUTPUT_PDF = RESULTS_DIR / "kmst_repeated_subsampling_delta.pdf"

# ============================================================
# Configuration
# ============================================================
METRICS = ["ari", "ami", "fm", "vm"]
METRIC_LABELS = ["ARI", "AMI", "FM", "VM"]

# Small offsets so the three datasets do not overlap
OFFSETS = {
    "satimage": -0.18,
    "letter": 0.00,
    "pendigits": 0.18,
}

MARKERS = {
    "satimage": "o",
    "letter": "s",
    "pendigits": "^",
}

# Figure dimensions (inches)
FIG_WIDTH = 3.5   # inches
FIG_HEIGHT = 2.5  # inches
PNG_DPI = 600


# ============================================================
# Read CSVs and compute delta summaries
# ============================================================
def load_rows(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("run_type") == "stability" and row.get("status", "ok") == "ok":
                rows.append(row)
    return rows


def summarize_deltas(rows):
    summary = {}
    for metric in METRICS:
        values = [float(r[f"delta_{metric}"]) for r in rows]
        summary[metric] = {
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        }
    return summary


all_summary = {}
for dataset, path in FILES.items():
    rows = load_rows(path)
    all_summary[dataset] = summarize_deltas(rows)

# ============================================================
# Print summary to console
# ============================================================
print("Repeated-subsampling delta summary")
print("=" * 50)
for dataset in ["satimage", "letter", "pendigits"]:
    print(f"\n{dataset}")
    for label, metric in zip(METRIC_LABELS, METRICS):
        s = all_summary[dataset][metric]
        print(f"  {label}: {s['mean']:+.6f} ± {s['sd']:.6f} (n={s['n']})")

# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

x = np.arange(len(METRICS), dtype=float)

for dataset in ["satimage", "letter", "pendigits"]:
    means = [all_summary[dataset][m]["mean"] for m in METRICS]
    sds = [all_summary[dataset][m]["sd"] for m in METRICS]
    x_positions = x + OFFSETS[dataset]

    ax.errorbar(
        x_positions,
        means,
        yerr=sds,
        fmt=MARKERS[dataset],
        capsize=3,
        markersize=4.5,
        linewidth=1.0,
        label=dataset,
    )

# Reference line at delta = 0
ax.axhline(0, linestyle="--", linewidth=0.8)

ax.set_xticks(x)
ax.set_xticklabels(METRIC_LABELS)
ax.set_xlabel("External index")
ax.set_ylabel(r"$\Delta$ (k-MST $-$ Euclidean MST)")
ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=7)
ax.grid(axis="y", linewidth=0.4, alpha=0.35)

fig.tight_layout(pad=0.6)

# ============================================================
# Save outputs
# ============================================================
fig.savefig(OUTPUT_PNG, dpi=PNG_DPI, bbox_inches="tight")
fig.savefig(OUTPUT_PDF, bbox_inches="tight")

plt.close(fig)

print("\nFiles generated:")
print(f"  {OUTPUT_PNG}")
print(f"  {OUTPUT_PDF}")