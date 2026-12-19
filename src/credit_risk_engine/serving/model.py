from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from credit_risk_engine.calibration import IsotonicCalibrator
from credit_risk_engine.features.derived import INPUTS, derive_application


class Scorer:
    def __init__(self, bundle_dir: Path):
        self.bundle_dir = Path(bundle_dir)
        self.booster = lgb.Booster(model_file=str(self.bundle_dir / "model.txt"))
        spec = json.loads((self.bundle_dir / "features.json").read_text())
        self.features: list[str] = spec["features"]
        if self.booster.feature_name() != self.features:
            raise RuntimeError("model.txt and features.json disagree on the feature list")
        self.index = {f: i for i, f in enumerate(self.features)}
        self.categories = {
            c: {v: i for i, v in enumerate(vals)} for c, vals in spec["categorical"].items()
        }
        self.category_names = spec["categorical"]
        self.calibrator = IsotonicCalibrator.load(self.bundle_dir / "calibrator.json")
        self.meta: dict[str, Any] = json.loads((self.bundle_dir / "meta.json").read_text())
        self.example: dict[str, Any] = json.loads((self.bundle_dir / "example.json").read_text())
        self.cutoff = float(self.meta["cutoff"])
        self.version = str(self.meta.get("version", "unknown"))

    def vectorize(self, values: dict[str, Any]):
        x = np.full((1, len(self.features)), np.nan)
        bad_categories = {}
        for name, v in values.items():
            i = self.index.get(name)
            if i is None:
                continue
            if v is None:
                continue
            if name in self.categories:
                if not isinstance(v, str):
                    raise ValueError(f"{name} is categorical: send one of its category strings")
                code = self.categories[name].get(v)
                if code is None:
                    bad_categories[name] = v
                else:
                    x[0, i] = code
            else:
                if isinstance(v, str | bool):
                    raise ValueError(f"{name} is numeric: send a number or null")
                x[0, i] = float(v)
        return x, bad_categories

    def score(self, values: dict[str, Any], explain: bool = False, top_k: int = 5) -> dict:
        x, bad_categories = self.vectorize(derive_application(values))
        unknown = [k for k in values if k not in self.index and k not in INPUTS]
        raw = float(self.booster.predict(x, num_threads=1)[0])
        pd_ = float(self.calibrator.predict(raw))
        result = {
            "probability_of_default": pd_,
            "raw_score": raw,
            "decision": "decline" if pd_ >= self.cutoff else "approve",
            "cutoff": self.cutoff,
            "model_version": self.version,
            "features_provided": int(np.isfinite(x).sum()),
            "features_missing": int(np.isnan(x).sum()),
            "unknown_features": unknown,
            "unknown_categories": bad_categories,
            "top_factors": None,
        }
        if explain:
            phi = self.booster.predict(x, pred_contrib=True, num_threads=1)[0][:-1]
            top = np.argsort(-np.abs(phi))[:top_k]
            result["top_factors"] = [
                {
                    "feature": self.features[i],
                    "value": self._display_value(i, x[0, i]),
                    "contribution": float(phi[i]),
                    "effect": "raises risk" if phi[i] > 0 else "lowers risk",
                }
                for i in top
            ]
        return result

    def _display_value(self, i: int, v: float):
        if np.isnan(v):
            return None
        name = self.features[i]
        if name in self.category_names:
            return self.category_names[name][int(v)]
        return float(v)
