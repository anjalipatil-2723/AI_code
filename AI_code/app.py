"""Streamlit interface for the Gaussian HMM sensor anomaly detector."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from hmmlearn.hmm import GaussianHMM

from detector import N_STATES, SEED, simulate_data, windows, score_windows


st.set_page_config(page_title="HMM Anomaly Detector", page_icon="📈", layout="wide")
st.title("Machine Sensor Anomaly Detector")
st.write("Train a Gaussian HMM on normal sensor readings, then flag unusual windows in a test stream.")

with st.sidebar:
    st.header("Detection settings")
    window_size = st.slider("Window size (samples)", 20, 100, 40, step=5)
    stride = st.slider("Step between windows", 1, 20, 5)
    percentile = st.slider("Normal likelihood percentile", 0.1, 10.0, 1.0, step=0.1)

mode = st.radio("Choose input", ["Try the simulated example", "Upload CSV files"], horizontal=True)


def read_sensor_csv(uploaded_file):
    frame = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if not numeric:
        raise ValueError("CSV must have a header and at least one numeric column.")
    preferred = "sensor_value" if "sensor_value" in numeric else numeric[0]
    selected = st.selectbox(f"Sensor column in {uploaded_file.name}", numeric, index=numeric.index(preferred), key=uploaded_file.name)
    values = frame[selected].dropna().to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{uploaded_file.name} has no valid numeric readings in {selected!r}.")
    return values


train_values = test_values = truth = None
if mode == "Try the simulated example":
    train_sequences, test_values, truth = simulate_data()
    train_values = np.concatenate(train_sequences)
else:
    left, right = st.columns(2)
    with left:
        train_file = st.file_uploader("Normal training CSV", type="csv", key="train")
    with right:
        test_file = st.file_uploader("Test stream CSV", type="csv", key="test")
    if train_file and test_file:
        try:
            train_values = read_sensor_csv(train_file)
            test_values = read_sensor_csv(test_file)
        except Exception as exc:
            st.error(str(exc))

if train_values is not None and test_values is not None:
    if len(train_values) < max(100, window_size * 3):
        st.error(f"Training data needs at least {max(100, window_size * 3)} readings.")
    elif len(test_values) < window_size:
        st.error(f"Test data needs at least {window_size} readings.")
    else:
        try:
            mean = float(np.mean(train_values))
            scale = max(float(np.std(train_values)), 1e-8)
            train_norm = ((train_values - mean) / scale)[:, None]
            model = GaussianHMM(
                n_components=N_STATES,
                covariance_type="diag",
                n_iter=300,
                tol=1e-4,
                min_covar=1e-3,
                random_state=SEED,
                implementation="log",
            )
            model.fit(train_norm)

            train_windows, _ = windows(train_values, window_size, window_size)
            test_windows, starts = windows(test_values, window_size, stride)
            threshold = float(np.percentile(
                score_windows(model, [((x - mean) / scale) for x in train_windows]), percentile
            ))
            test_scores = score_windows(model, [((x - mean) / scale) for x in test_windows])
            flags = test_scores < threshold
            point_flags = np.zeros(len(test_values), dtype=bool)
            for start, flagged in zip(starts, flags):
                if flagged:
                    point_flags[start : start + window_size] = True

            c1, c2, c3 = st.columns(3)
            c1.metric("Threshold", f"{threshold:.3f}")
            c2.metric("Flagged windows", f"{int(flags.sum())} / {len(flags)}")
            c3.metric("Hidden states", str(N_STATES))

            fig, ax = plt.subplots(figsize=(12, 4.5))
            sample = np.arange(len(test_values))
            ax.plot(sample, test_values, color="#275D8C", linewidth=1, label="Sensor reading")
            ax.fill_between(sample, np.min(test_values), np.max(test_values), where=point_flags,
                            color="#E76F51", alpha=0.22, step="mid", label="Flagged anomaly")
            ax.set_xlabel("Sample")
            ax.set_ylabel("Sensor value")
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            results = pd.DataFrame({
                "start": starts,
                "end_exclusive": np.array(starts) + window_size,
                "mean_log_likelihood": test_scores,
                "is_anomaly": flags,
            })
            st.download_button("Download window scores CSV", results.to_csv(index=False),
                               file_name="window_scores.csv", mime="text/csv")
            if truth is not None:
                true_positive = int(np.sum(point_flags & truth))
                precision = true_positive / max(1, int(point_flags.sum()))
                recall = true_positive / max(1, int(truth.sum()))
                st.caption(f"Simulated example point metrics — precision: {precision:.3f}; recall: {recall:.3f}.")
        except Exception as exc:
            st.error(f"Could not fit or score the HMM: {exc}")
else:
    st.info("Choose the simulated example, or upload both a normal training CSV and a test stream CSV.")

with st.expander("About the model"):
    st.write("The demo uses three Gaussian hidden states to represent machine operating phases. "
             "The anomaly threshold is the selected lower percentile of normal training-window likelihoods. "
             "For real data, keep the training file limited to normal readings and tune the threshold for your machine.")
