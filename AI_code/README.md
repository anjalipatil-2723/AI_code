# HMM machine sensor anomaly detector

This project fits a Gaussian Hidden Markov Model to normal sensor readings, then scores a continuous test stream using overlapping windows. A window is flagged when its mean log likelihood per reading falls below the lower tail of normal calibration scores. Each positive window marks its full sample span in the plot.

## Run the example

```powershell
python -m pip install -r requirements.txt
python detector.py
```

The default run makes eight simulated normal training sequences and a simulated test stream with three injected faults. It writes `outputs/anomaly_detection.png` and `outputs/window_scores.csv`.

## Run the Streamlit app

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app offers a simulated example or uploads for separate normal-training and test-stream CSVs. To deploy on Streamlit Community Cloud, push `app.py`, `detector.py`, and `requirements.txt` to GitHub. In the deploy form, select the repository's existing branch (often `main`) and set **Main file path** to `app.py`.

## Use sensor CSV files

Both files need a header and a numeric sensor column. Name it `sensor_value`; otherwise the first column is used.

```powershell
python detector.py --train-csv normal.csv --test-csv test_stream.csv
```

The training CSV should contain only normal observations. Its non-overlapping windows provide the likelihood distribution used for threshold calibration. In production, reserve normal validation sequences where possible to avoid an overly optimistic in-sample threshold. Set the threshold percentile to match the acceptable false alarm rate.

## Model selection

The example uses **three hidden states**. The simulator encodes a repeating machine cycle with three operating phases (idle, loaded, and transition/cooldown), each with a distinct sensor distribution and dwell time. Three states are therefore a defensible starting structure that captures phase changes while remaining interpretable and small enough for real-time window scoring. This is a task-informed choice, not a claim that three states are optimal for every machine. For a real deployment, compare candidate state counts on held-out normal sequences using likelihood and a complexity penalty such as BIC, then check state stability and false alarm rates across operating regimes.

The model uses diagonal Gaussian emissions because there is one sensor channel. The normalizer is learned only from training data. Training uses multiple sequence lengths so transitions do not cross sequence boundaries. The threshold is the 1st percentile of the per-reading log likelihood of non-overlapping windows from the normal training sequences; scores are normalized by window length so they remain comparable.

## Streaming behavior

The sliding window is 40 samples with a 5-sample stride. Each update scores the newest window, and a below-threshold score flags all samples covered by that window. This gives up to one stride of detection delay after a fault begins. Overlap smooths boundary effects but makes adjacent window decisions correlated. For production use, tune window size, stride, threshold percentile, and alert merging against labeled operating data.
