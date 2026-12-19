from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from credit_risk_engine.calibration import IsotonicCalibrator
from credit_risk_engine.config import ARTIFACTS_DIR, FIGURES_DIR, REPORTS_DIR, TARGET
from credit_risk_engine.modeling import plots
from credit_risk_engine.modeling.metrics import calibration_bins, summarize
from credit_risk_engine.utils import log, read_json, setup_logging, stage, update_json

METRICS_PATH = REPORTS_DIR / "metrics.json"


def load_preds(kind: str, part: str) -> tuple[np.ndarray, np.ndarray]:
    df = pl.read_parquet(ARTIFACTS_DIR / "preds" / f"{kind}_{part}.parquet")
    return df[TARGET].to_numpy(), df["pred"].to_numpy()


def calibration_figure(y, raw, cal, path) -> None:
    plots.style()
    fig, ax = plots.plt.subplots(figsize=(6.4, 5.2))
    raw_bins, cal_bins = calibration_bins(y, raw), calibration_bins(y, cal)
    top = max(max(b[0] for b in raw_bins + cal_bins), max(b[1] for b in raw_bins + cal_bins))
    top = min(1.0, top * 1.08)
    ax.plot([0, top], [0, top], color=plots.REFERENCE, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        "perfect calibration",
        (top * 0.62, top * 0.62),
        xytext=(10, -14),
        textcoords="offset points",
        color=plots.TEXT_2,
        fontsize=9,
    )
    for bins, color, marker, label in [
        (raw_bins, plots.SERIES_2, "s", "raw LightGBM"),
        (cal_bins, plots.SERIES_1, "o", "after isotonic"),
    ]:
        ax.plot(
            [b[0] for b in bins],
            [b[1] for b in bins],
            color=color,
            marker=marker,
            ms=6,
            mec=plots.SURFACE,
            mew=1.5,
            label=label,
            zorder=3,
        )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Mean predicted probability of default (20 equal-size bins)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on the 20% holdout")
    ax.legend(loc="upper left")
    plots.save(fig, path)


def run(kind: str, primary: bool) -> dict:
    y_oof, p_oof = load_preds(kind, "oof")
    y_hold, p_hold = load_preds(kind, "holdout")
    cal = IsotonicCalibrator.fit(p_oof, y_oof)
    cal.save(ARTIFACTS_DIR / "models" / f"{kind}_isotonic.json")
    p_cal = cal.predict(p_hold)

    cv = read_json(ARTIFACTS_DIR / "metrics" / f"{kind}_cv.json", {})
    result = {
        "cv": {
            k: cv.get(k)
            for k in (
                "fold_auc_mean",
                "fold_auc_std",
                "oof_auc",
                "final_rounds",
                "n_features",
                "train_seconds",
            )
        },
        "holdout_raw": summarize(y_hold, p_hold),
        "holdout_calibrated": summarize(y_hold, p_cal),
    }
    update_json(METRICS_PATH, ["models", kind, "evaluation"], result)
    r, c = result["holdout_raw"], result["holdout_calibrated"]
    log.info("holdout AUC %.4f | Gini %.4f | KS %.4f", r["auc"], r["gini"], r["ks"])
    log.info(
        "Brier %.5f -> %.5f | ECE %.4f -> %.4f (raw -> isotonic)",
        r["brier"],
        c["brier"],
        r["ece"],
        c["ece"],
    )
    if primary:
        calibration_figure(y_hold, p_hold, p_cal, FIGURES_DIR / "calibration.png")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate on the holdout.")
    parser.add_argument("--model", choices=["lgbm", "xgb"], default="lgbm")
    args = parser.parse_args()
    setup_logging()
    with stage(f"evaluate {args.model}"):
        run(args.model, primary=args.model == "lgbm")


if __name__ == "__main__":
    main()
