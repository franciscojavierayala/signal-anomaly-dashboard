# 🛰️ Satellite Signal Anomaly Dashboard

Real-time anomaly detection dashboard for geostationary satellite transponder telemetry. Simulates a live signal feed and detects anomalies using a two-stage pipeline: physical validation followed by Isolation Forest statistical detection.

Built with Python, scikit-learn, and Streamlit.

---

## Overview

The system continuously monitors five telemetry variables from a simulated transponder feed:

| Variable | Unit | Nominal Range |
|---|---|---|
| SNR (Signal-to-Noise Ratio) | dB | ~12 ± 1.2 |
| Power | dBm | ~-65 ± 1.5 |
| Frequency Offset | kHz | ~0 ± 0.8 |
| Latency | ms | ~280 ± 12 |
| BER (Bit Error Rate) | log₁₀ | ~-6.5 ± 0.3 |

Each incoming sample is evaluated by a two-stage detection pipeline. Anomalies are logged with a human-readable diagnosis identifying the affected variable and likely cause.

---

## Detection Pipeline

### Stage 1 — Physical Validation
Hard threshold checks against known operational limits. Catches obvious failures immediately — no model required. Returns instantly on first violation found.

### Stage 2 — Isolation Forest
Statistical outlier detection trained on 150 nominal warm-up samples. Catches subtle multivariate anomalies that pass Stage 1 — patterns that are individually plausible but collectively unusual.

When Stage 2 flags an anomaly, the most deviated variable is identified via z-score (`|value - nominal_mean| / nominal_std`) and mapped to a human-readable cause.

---

## Project Structure

```
├── app.py                 # Streamlit dashboard
├── anomaly_detector.py    # Two-stage detection pipeline
├── signal_generator.py    # Transponder telemetry simulator
└── requirements.txt
```

### `signal_generator.py`
Simulates a geostationary transponder feed with realistic noise, slow drift, and injected anomaly events. Six anomaly templates are defined (Rain fade, Frequency drift, Transponder fault, Latency spike, Interference, Multipath). Each event lasts 4–12 samples.

### `anomaly_detector.py`
Implements the two-stage pipeline. Stage 1 uses `OPERATIONAL_LIMITS` (stricter than physical limits). Stage 2 uses `IsolationForest` from scikit-learn with `StandardScaler` preprocessing.

### `app.py`
Streamlit dashboard with two tabs:
- **Live Monitor** — real-time metric cards, signal charts, anomaly alerts, scrollable anomaly log
- **Analysis** — session summary KPIs, variable distributions, correlation matrix, configurable scatter plot, anomaly breakdown, descriptive statistics

---

## Installation

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.10+.

---

## Dashboard Features

- **Live feed** with configurable update interval (0.3–2.0s)
- **Anomaly probability slider** — controls injection rate in the simulator
- **⏩ +250 samples** — fast-forward button to populate data instantly
- **Start/Stop** toggle and **Reset** button
- **Anomaly log** — scrollable table showing stage, variable, cause, and IF score per event
- **Scatter plot** with selectable X/Y axes across all five variables
- **Rolling anomaly rate** chart (20-sample window)

---

## Key Design Decisions

**Why two stages?**
Physics catches obvious violations cheaply and deterministically. Statistics catches subtle multivariate patterns. Different failure modes require different approaches — a latency spike is trivially detectable by a threshold, while multipath interference requires multivariate context.

**Why Isolation Forest?**
Unsupervised — no labelled anomalies needed for training. Naturally multivariate. Produces a continuous anomaly score rather than a binary output. Scales well to streaming data with a fixed-size training window.

**Warm-up and training**
The IF is trained on 150 warm-up samples generated with the same anomaly probability as the live feed (0.07). The training set therefore contains a realistic mix of nominal and anomalous samples, which implicitly calibrates the decision threshold to the expected anomaly rate in production. A known limitation: anomaly patterns seen during warm-up may be slightly underdetected in the live feed, as the model has partially learned them as normal. In production, training on a labelled nominal-only dataset would be preferred.

**Anomaly rate vs injection probability**
The sidebar probability controls the *generator* (how often anomalies are injected). The anomaly rate in Analysis reflects *detected events* — the difference between the two measures false negatives. In production, this would be validated against operator incident logs.

---

## Production Path

This project is a functional prototype. In a production deployment:

- **Model persistence** — `joblib.dump/load` for the trained IF and scaler. Retraining triggered by Population Stability Index (PSI) threshold or scheduled window.
- **Data ingestion** — replace `SignalGenerator` with a Kafka consumer or MQTT broker. The detector and dashboard are source-agnostic.
- **Storage** — sliding window of nominal samples in InfluxDB or TimescaleDB.
- **Evaluation** — compare detections against ops incident logs to compute precision/recall. Currently unsupervised by design.

---

## License

MIT
