from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class IsotonicCalibrator:
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def fit(cls, scores: np.ndarray, y_true: np.ndarray) -> IsotonicCalibrator:
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.asarray(scores, dtype=np.float64), np.asarray(y_true, dtype=np.float64))
        return cls(np.asarray(iso.X_thresholds_), np.asarray(iso.y_thresholds_))

    def predict(self, scores: np.ndarray | float) -> np.ndarray:
        return np.interp(np.asarray(scores, dtype=np.float64), self.x, self.y)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"x": self.x.tolist(), "y": self.y.tolist()}))

    @classmethod
    def load(cls, path: Path) -> IsotonicCalibrator:
        d = json.loads(path.read_text())
        return cls(np.asarray(d["x"], dtype=np.float64), np.asarray(d["y"], dtype=np.float64))
