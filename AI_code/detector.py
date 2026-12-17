"""Gaussian HMM anomaly detector for a univariate machine sensor stream.

Run with no arguments for a reproducible simulated example, or provide CSVs:
  python detector.py --train-csv normal.csv --test-csv stream.csv
Each CSV must have a numeric column named sensor_value (or one numeric column).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM

SEED = 24
N_STATES = 3
WINDOW_SIZE = 40
STRIDE = 5
THRESHOLD_PERCENTILE = 1.0


def simulate_normal(rng: np.random.Generator, length: int) -> np.ndarray:
    """Simulate a repeating three-phase machine cycle with noisy readings."""
    means = np.array([0.0, 1.8, 0.65])
    scales = np.array([0.22, 0.32, 0.25])
    dwell = np.array([18, 26, 14])
    states = np.concatenate([np.full(d, i) for i, d in enumerate(dwell)])
    states = np.resize(states, length)
    return rng.normal(means[states], scales[states])


def simulate_data() -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    train = [simulate_normal(rng, 1200) for _ in range(8)]
    test = simulate_normal(rng, 2600)
    truth = np.zeros(len(test), dtype=bool)
    # Three labeled faults: an abnormal level, excess vibration, and a stuck sensor.
    for start, end, mode in [(470, 590, "level"), (1180, 1300, "noise"), (1980, 2100, "stuck")]:
        truth[start:end] = True
        if mode == "level":
            test[start:end] += 2.5
        elif mode == "noise":
            test[start:end] = rng.normal(0.8, 1.15, end - start)
        else:
            test[start:end] = 3.8
    return train, test, truth


def read_csv_values(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{path} needs a header row")
        column = "sensor_value" if "sensor_value" in reader.fieldnames else reader.fieldnames[0]
        try:
            values = np.array([float(row[column]) for row in reader], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {column!r} in {path} must contain numbers") from exc
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain finite sensor readings")
    return values


def windows(values: np.ndarray, size: int, stride: int) -> tuple[list[np.ndarray], list[int]]:
    starts = list(range(0, len(values) - size + 1, stride))
    if not starts:
        raise ValueError(f"Stream must contain at least {size} readings")
    return [values[i : i + size, None] for i in starts], starts


def score_windows(model: GaussianHMM, seqs: list[np.ndarray]) -> np.ndarray:
    return np.array([model.score(seq) / len(seq) for seq in seqs])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, help="Normal training sequence CSV")
    parser.add_argument("--test-csv", type=Path, help="Continuous test stream CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if bool(args.train_csv) != bool(args.test_csv):
        parser.error("provide both --train-csv and --test-csv, or neither")
    if args.train_csv:
        train_sequences = [read_csv_values(args.train_csv)]
        test = read_csv_values(args.test_csv)
        truth = None
    else:
        train_sequences, test, truth = simulate_data()

    # Fit on the training sequences; their separate lengths preserve sequence boundaries.
    train_lengths = [len(x) for x in train_sequences]
    train_concat = np.concatenate(train_sequences)[:, None]
    mean, scale = float(train_concat.mean()), float(train_concat.std())
    scale = max(scale, 1e-8)
    normalized = (train_concat - mean) / scale
    model = GaussianHMM(
        n_components=N_STATES,
        covariance_type="diag",
        n_iter=300,
        tol=1e-4,
        min_covar=1e-3,
        random_state=SEED,
        implementation="log",
    )
    model.fit(normalized, train_lengths)

    # Calibrate from non-overlapping windows drawn from the normal training sequences.
    cal_seq = []
    for sequence in train_sequences:
        normalized_sequence = (sequence - mean) / scale
        seq_windows, _ = windows(normalized_sequence, WINDOW_SIZE, WINDOW_SIZE)
        cal_seq.extend(seq_windows)
    threshold = float(np.percentile(score_windows(model, cal_seq), THRESHOLD_PERCENTILE))

    raw_windows, starts = windows(test, WINDOW_SIZE, STRIDE)
    normalized_windows = [((x - mean) / scale) for x in raw_windows]
    scores = score_windows(model, normalized_windows)
    anomalous = scores < threshold
    point_flags = np.zeros(len(test), dtype=bool)
    for start, flag in zip(starts, anomalous):
        if flag:
            point_flags[start : start + WINDOW_SIZE] = True

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(test))
    ax.plot(x, test, color="#274c77", linewidth=1, label="Sensor reading")
    ax.fill_between(x, test.min(), test.max(), where=point_flags, color="#e76f51", alpha=0.2,
                    step="mid", label="Flagged anomaly window")
    ax.set(title="Gaussian HMM sensor anomaly detection", xlabel="Sample", ylabel="Sensor value")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "anomaly_detection.png", dpi=160)
    plt.close(fig)

    with (args.output_dir / "window_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end_exclusive", "mean_log_likelihood", "is_anomaly"])
        writer.writerows((s, s + WINDOW_SIZE, f"{v:.6f}", bool(a)) for s, v, a in zip(starts, scores, anomalous))
    print(f"States: {N_STATES}; window: {WINDOW_SIZE}; stride: {STRIDE}")
    print(f"Anomaly threshold (per-sample log likelihood): {threshold:.4f}")
    print(f"Flagged windows: {int(anomalous.sum())}/{len(anomalous)}")
    if truth is not None:
        tp = int(np.sum(point_flags & truth))
        precision = tp / max(1, int(point_flags.sum()))
        recall = tp / max(1, int(truth.sum()))
        print(f"Pointwise precision: {precision:.3f}; recall: {recall:.3f}")
    print(f"Saved plot and scores in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
