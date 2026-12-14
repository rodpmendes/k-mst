import sys
import csv
import time
from pathlib import Path
import psutil  # pip install psutil
import threading


class Logger:
    """
    Manages experimental results, execution time and memory usage.
    """

    def __init__(self, filename, extra_columns=None):
        self.terminal = sys.stdout

        # Create results directory
        results_dir = Path(__file__).resolve().parent / "results"
        results_dir.mkdir(exist_ok=True)

        # TXT and CSV files
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = filename + "_" + timestamp
        self.log_file = open(
            results_dir / (filename + ".txt"), "x", encoding="utf-8"
        )
        self.csv_file = open(
            results_dir / (filename + ".csv"), "x", newline="", encoding="utf-8"
        )
        self.writer = csv.writer(self.csv_file)

        # Dataset information
        self.header = [
            "timestamp", "dataset_index", "dataset_name",
            "n_samples", "n_features", "n_classes", "nn"
        ]

        # Clustering algorithms
        for algorithm in ["euclidean", "kmst_wcss", "spectral", "hdbscan", "kmeans"]:
            self.header.extend([
                algorithm + "_start",
                algorithm + "_end",
                algorithm + "_elapsed",
                algorithm + "_memory_start",
                algorithm + "_memory_end",
                algorithm + "_memory_peak",
                algorithm + "_ari",
                algorithm + "_ami",
                algorithm + "_fm",
                algorithm + "_vm"
            ])

        # Computational cost
        for stage in ["preprocessing", "knn_graph", "curvature", "normalization",
                      "reweighting", "euclidean_mst", "kmst_mst"]:
            self.header.extend([
                stage + "_elapsed",
                stage + "_memory_start",
                stage + "_memory_end",
                stage + "_memory_peak"
            ])

        self.header.extend([
            "euclidean_total_elapsed", "kmst_total_elapsed", "status", "error"
        ])
        if extra_columns:
            self.header.extend(extra_columns)
        self.writer.writerow(self.header)
        self.csv_file.flush()

        # Memory monitoring (RSS in MiB)
        self.process = psutil.Process()
        self.monitoring = threading.Event()
        self.memory_thread = None

        # Redirect standard output
        sys.stdout = self

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def get_memory(self):
        return self.process.memory_info().rss / (1024 ** 2)

    def monitor_memory(self):
        while not self.monitoring.wait(0.01):
            self.memory_peak = max(self.memory_peak, self.get_memory())

    def start_monitor(self):
        if self.memory_thread is not None:
            raise RuntimeError("Memory monitor is already running.")

        self.memory_start = self.get_memory()
        self.memory_peak = self.memory_start
        self.monitoring.clear()
        self.memory_thread = threading.Thread(
            target=self.monitor_memory, daemon=True
        )
        self.memory_thread.start()
        self.start = time.time()
        self.timer = time.perf_counter()

    def stop_monitor(self):
        elapsed = time.perf_counter() - self.timer
        end = time.time()
        self.monitoring.set()
        self.memory_thread.join()
        self.memory_thread = None

        memory_end = self.get_memory()
        self.memory_peak = max(self.memory_peak, memory_end)

        return [
            self.start, end, elapsed,
            self.memory_start, memory_end, self.memory_peak
        ]

    def save(self, results):
        if len(results) != len(self.header):
            raise ValueError(
                f"Expected {len(self.header)} CSV columns, got {len(results)}."
            )
        self.writer.writerow(results)
        self.csv_file.flush()

    def close(self):
        if self.memory_thread is not None:
            self.stop_monitor()
        sys.stdout = self.terminal
        self.log_file.close()
        self.csv_file.close()
