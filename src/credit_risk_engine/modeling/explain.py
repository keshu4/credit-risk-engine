from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import polars as pl

from credit_risk_engine.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    ID,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
)
from credit_risk_engine.modeling import plots
from credit_risk_engine.modeling.data import feature_names
from credit_risk_engine.utils import log, setup_logging, stage, update_json

TOP = 15


def run(sample: int) -> None:
    features = feature_names()
    booster = lgb.Booster(model_file=str(ARTIFACTS_DIR / "models" / "lgbm.txt"))
    hold_ids = pl.read_parquet(ARTIFACTS_DIR / "preds" / "lgbm_holdout.parquet", columns=[ID])
    df = pl.read_parquet(PROCESSED_DIR / "train.parquet").join(hold_ids, on=ID, how="semi")
    df = df.sample(n=min(sample, df.height), seed=SEED)
    X = df.select(features).to_numpy().astype(np.float32)

    values = booster.predict(X, pred_contrib=True)[:, :-1]
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:TOP]
    top = [{"feature": features[i], "mean_abs_shap": float(importance[i])} for i in order]
    update_json(REPORTS_DIR / "metrics.json", ["models", "lgbm", "shap_top"], top)
    for t in top[:10]:
        log.info("%-40s %.4f", t["feature"], t["mean_abs_shap"])

    plots.style()
    fig, ax = plots.plt.subplots(figsize=(7.2, 5.6))
    names = [t["feature"] for t in top][::-1]
    vals = [t["mean_abs_shap"] for t in top][::-1]
    ax.barh(names, vals, height=0.7, color=plots.SERIES_1)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelcolor=plots.TEXT)
    ax.set_xlabel("Mean |SHAP value| (log-odds contribution)")
    ax.set_title(f"Top {TOP} drivers of predicted default risk")
    plots.save(fig, FIGURES_DIR / "shap_importance.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="SHAP feature importance for the served model.")
    parser.add_argument("--sample", type=int, default=5000, help="holdout rows to explain")
    args = parser.parse_args()
    setup_logging()
    with stage("SHAP explanations"):
        run(args.sample)


if __name__ == "__main__":
    main()
