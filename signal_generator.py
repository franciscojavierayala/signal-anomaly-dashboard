"""
signal_generator.py
Generates realistic simulated satellite telemetry signals.

Variables:
    - SNR       : Signal-to-Noise Ratio (dB)
    - power     : Received power (dBm)
    - frequency : Carrier frequency offset (kHz)
    - latency   : Round-trip latency (ms)
    - ber       : Bit Error Rate (log scale)
"""

import numpy as np

# ── Signal variable definitions ───────────────────────────────────────────────
VARIABLES = ["SNR", "Power", "Frequency Offset", "Latency", "BER"]
UNITS     = ["dB", "dBm", "kHz", "ms", "log₁₀"]

# Nominal operating ranges for each variable
NOMINAL = {
    "SNR":              (12.0, 1.2),   # mean, std
    "Power":            (-65.0, 1.5),
    "Frequency Offset": (0.0, 0.8),
    "Latency":          (280.0, 12.0),
    "BER":              (-6.5, 0.3),
}

# Physical limits (outside = definitely anomalous)
PHYSICAL_LIMITS = {
    "SNR":              (0, 30),
    "Power":            (-90, -40),
    "Frequency Offset": (-10, 10),
    "Latency":          (200, 600),
    "BER":              (-9, -2),
}

# Anomaly templates (realistic failure modes)
ANOMALY_TYPES = {
    "Rain fade":         {"SNR": -6,  "Power": -9,  "BER": +1.8},
    "Frequency drift":   {"Frequency Offset": +5.0},
    "Transponder fault": {"Power": -13, "SNR": -7,  "BER": +2.2},
    "Latency spike":     {"Latency": +160},
    "Interference":      {"SNR": -4,  "BER": +1.5, "Frequency Offset": +2.2},
    "Multipath":         {"SNR": -3,  "Frequency Offset": -2.5, "BER": +1.2},
}


class SignalGenerator:
    """
    Generates a continuous stream of satellite telemetry samples.

    Each call to next_sample() returns one new data point,
    simulating a real-time telemetry feed.

    Args:
        anomaly_probability : probability of injecting an anomaly per sample
        seed                : random seed for reproducibility (None = random)
    """

    def __init__(self, anomaly_probability: float = 0.06, seed: int = None):
        self.anomaly_probability = anomaly_probability
        self.rng = np.random.default_rng(seed)
        self._active_anomaly = None
        self._anomaly_duration = 0
        self._step = 0

        # Slow drift to make the signal look alive
        self._drift = {v: 0.0 for v in VARIABLES}
        self._drift_speed = {
            "SNR":              0.02,
            "Power":            0.01,
            "Frequency Offset": 0.03,
            "Latency":          0.5,
            "BER":              0.005,
        }

    def _update_drift(self):
        for var in VARIABLES:
            self._drift[var] += self.rng.standard_normal() * self._drift_speed[var]
            self._drift[var] *= 0.97  # mean-revert slowly

    def next_sample(self) -> dict:
        """
        Generate a single telemetry sample.

        Returns:
            dict with keys: step, values (dict), is_anomaly (bool), anomaly_type (str|None)
        """
        self._step += 1
        self._update_drift()

        is_anomaly = False
        anomaly_type = None
        offsets = {v: 0.0 for v in VARIABLES}

        # Start a new anomaly event
        if self._active_anomaly is None and self.rng.random() < self.anomaly_probability:
            anomaly_name = self.rng.choice(list(ANOMALY_TYPES.keys()))
            self._active_anomaly = anomaly_name
            self._anomaly_duration = int(self.rng.integers(4, 12))

        # Apply active anomaly
        if self._active_anomaly is not None:
            is_anomaly = True
            anomaly_type = self._active_anomaly
            template = ANOMALY_TYPES[self._active_anomaly]
            for var_key, delta in template.items():
                offsets[var_key] = delta * self.rng.uniform(0.7, 1.0)
            self._anomaly_duration -= 1
            if self._anomaly_duration <= 0:
                self._active_anomaly = None

        # Build sample values
        values = {}
        var_map = {
            "SNR": "SNR", "Power": "Power",
            "Frequency Offset": "Frequency Offset",
            "Latency": "Latency", "BER": "BER",
        }
        for var in VARIABLES:
            mean, std = NOMINAL[var]
            lo, hi = PHYSICAL_LIMITS[var]
            noise = self.rng.standard_normal() * std
            drift = self._drift[var]
            offset = offsets.get(var, 0.0)
            val = float(np.clip(mean + noise + drift + offset, lo, hi))
            values[var] = round(val, 3)

        return {
            "step":         self._step,
            "values":       values,
            "is_anomaly":   is_anomaly,
            "anomaly_type": anomaly_type,
        }

    def generate_history(self, n: int = 120) -> list[dict]:
        """Generate n historical samples to pre-populate the dashboard."""
        return [self.next_sample() for _ in range(n)]
