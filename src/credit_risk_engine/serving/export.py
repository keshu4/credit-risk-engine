from __future__ import annotations

import shutil
import subprocess
from datetime import UTC, datetime

import polars as pl

from credit_risk_engine.config import (
    ARTIFACTS_DIR,
    BUNDLE_NAME,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from credit_risk_engine.modeling.data import HOLDOUT, SPLIT_PATH
from credit_risk_engine.utils import log, read_json, setup_logging, stage, write_json


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def example_payload(features: list[str], categorical: dict[str, list[str]]) -> dict:
    dev_ids = pl.read_parquet(SPLIT_PATH).filter(pl.col("fold") != HOLDOUT).select("SK_ID_CURR")
    df = pl.read_parquet(PROCESSED_DIR / "train.parquet").join(dev_ids, on="SK_ID_CURR", how="semi")
    numeric = [f for f in features if f not in categorical]
    medians = df.select(pl.col(numeric).median()).row(0, named=True)
    modes = df.select(pl.col(c).drop_nulls().mode().first() for c in categorical).row(0, named=True)
    payload = {}
    for f in features:
        if f in categorical:
            code = modes[f]
            payload[f] = categorical[f][int(code)] if code is not None else None
        else:
            v = medians[f]
            payload[f] = None if v is None else round(float(v), 6)
    return payload


def main() -> None:
    setup_logging()
    out = MODELS_DIR / BUNDLE_NAME
    with stage(f"export serving bundle -> {out}"):
        out.mkdir(parents=True, exist_ok=True)
        spec = read_json(PROCESSED_DIR / "feature_meta.json")
        features, categorical = spec["features"], spec["categorical"]
        shutil.copyfile(ARTIFACTS_DIR / "models" / "lgbm.txt", out / "model.txt")
        shutil.copyfile(ARTIFACTS_DIR / "models" / "lgbm_isotonic.json", out / "calibrator.json")
        write_json(out / "features.json", {"features": features, "categorical": categorical})
        write_json(out / "example.json", example_payload(features, categorical))

        metrics = read_json(REPORTS_DIR / "metrics.json", {})["models"]["lgbm"]
        ev, profit = metrics["evaluation"], metrics["profit"]
        cv = read_json(ARTIFACTS_DIR / "metrics" / "lgbm_cv.json", {})
        trained_at = datetime.now(UTC)
        write_json(
            out / "meta.json",
            {
                "model": "LightGBM + isotonic calibration",
                "version": f"{trained_at:%Y%m%d}-{git_sha()}",
                "exported_at": trained_at.isoformat(timespec="seconds"),
                "n_features": len(features),
                "boosting_rounds": cv.get("final_rounds"),
                "cutoff": profit["optimal"]["cutoff"],
                "unit_economics": profit["assumptions"],
                "holdout": {
                    "auc": ev["holdout_raw"]["auc"],
                    "gini": ev["holdout_raw"]["gini"],
                    "ks": ev["holdout_raw"]["ks"],
                    "ece_raw": ev["holdout_raw"]["ece"],
                    "ece_calibrated": ev["holdout_calibrated"]["ece"],
                    "brier_raw": ev["holdout_raw"]["brier"],
                    "brier_calibrated": ev["holdout_calibrated"]["brier"],
                },
                "profit_per_1000": {
                    "optimal_cutoff": profit["optimal"]["profit_per_1000"],
                    "naive_0_5": profit["naive_0_5"]["profit_per_1000"],
                },
                "kaggle": read_json(REPORTS_DIR / "kaggle.json"),
            },
        )
        size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
        log.info(
            "bundle: %d features, cutoff %.3f, %.1f MB",
            len(features),
            profit["optimal"]["cutoff"],
            size,
        )


if __name__ == "__main__":
    main()
