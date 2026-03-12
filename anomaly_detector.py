"""
anomaly_detector.py
Two-stage anomaly detection for satellite telemetry signals.

Stage 1 — Physical validation:
    Hard rules based on known operating limits. Any sample with values
    outside these bounds is immediately flagged.

Stage 2 — Isolation Forest:
    Statistical outlier detection trained on a reference pool of warm-up signals.
    Catches subtle multi-variable anomalies that pass Stage 1.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from signal_generator import VARIABLES, NOMINAL

# Operating thresholds (stricter than physical limits)
OPERATIONAL_LIMITS = {
    "SNR":              (5, 25),
    "Power":            (-82, -48),
    "Frequency Offset": (-6, 6),
    "Latency":          (220, 450),
    "BER":              (-8.5, -3),
}

# Human-readable causes for each variable direction
ANOMALY_CAUSES = {
    "SNR": {
        "low":  "Possible rain fade or signal obstruction",
        "high": "Unusually high SNR — check sensor calibration",
    },
    "Power": {
        "low":  "Signal loss — possible transponder fault or pointing error",
        "high": "Power surge — check amplifier chain",
    },
    "Frequency Offset": {
        "low":  "Negative frequency drift — possible oscillator instability",
        "high": "Positive frequency drift — possible Doppler anomaly",
    },
    "Latency": {
        "low":  "Suspiciously low latency — check timestamp integrity",
        "high": "Latency spike — possible network congestion or routing fault",
    },
    "BER": {
        "low":  "BER below nominal floor — check measurement system",
        "high": "High bit error rate — interference or modulation fault",
    },
}


def _extract_features(sample_values: dict) -> np.ndarray:
    """Convert a telemetry sample dict into a flat feature vector."""
    return np.array([sample_values[v] for v in VARIABLES], dtype=np.float32)


class AnomalyDetector:
    """
    Two-stage anomaly detector for satellite telemetry.

    Usage:
        detector = AnomalyDetector()
        detector.fit(history_samples)  # list of value dicts
        result = detector.check(new_sample_values)
    """

    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=42,
            max_samples="auto",
        )
        self.is_fitted = False

    def fit(self, samples: list[dict]):
        """
        Train the Isolation Forest on a reference pool of nominal samples.

        Args:
            samples: list of value dicts from SignalGenerator
        """
        X = np.stack([_extract_features(s) for s in samples])
        X_scaled = self.scaler.fit_transform(X)
        self.iso_forest.fit(X_scaled)
        self.is_fitted = True

    def check(self, values: dict) -> dict:
        """
        Evaluate a single telemetry sample.

        Returns:
            dict with keys:
                is_anomaly  (bool)
                stage       (int: 1=physical, 2=statistical, 0=normal)
                score       (float: Isolation Forest anomaly score, lower = more anomalous)
                cause       (str: human-readable explanation)
                variable    (str|None: which variable triggered the alert)
        """
        result = {
            "is_anomaly": False,
            "stage":      0,
            "score":      None,
            "cause":      "",
            "variable":   None,
        }

        # ── Stage 1: Physical validation ─────────────────────────────────────
        for var in VARIABLES:
            val = values[var]
            lo, hi = OPERATIONAL_LIMITS[var]
            if val < lo:
                cause = ANOMALY_CAUSES[var]["low"]
                result.update({
                    "is_anomaly": True,
                    "stage":      1,
                    "cause":      f"{var}: {cause}",
                    "variable":   var,
                })
                return result
            if val > hi:
                cause = ANOMALY_CAUSES[var]["high"]
                result.update({
                    "is_anomaly": True,
                    "stage":      1,
                    "cause":      f"{var}: {cause}",
                    "variable":   var,
                })
                return result

        # ── Stage 2: Isolation Forest ─────────────────────────────────────────
        if self.is_fitted:
            X = _extract_features(values).reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            pred = self.iso_forest.predict(X_scaled)[0]
            score = float(self.iso_forest.score_samples(X_scaled)[0])
            result["score"] = round(score, 4)

            if pred == -1:
                worst_var = max(
                    VARIABLES,
                    key=lambda v: abs(values[v] - NOMINAL[v][0]) / NOMINAL[v][1],
                )
                direction = "high" if values[worst_var] > NOMINAL[worst_var][0] else "low"
                cause = ANOMALY_CAUSES[worst_var][direction]
                result.update({
                    "is_anomaly": True,
                    "stage":      2,
                    "cause":      f"Statistical anomaly — {worst_var}: {cause}",
                    "variable":   worst_var,
                })

        return result
