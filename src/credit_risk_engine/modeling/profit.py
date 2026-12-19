from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from credit_risk_engine.calibration import IsotonicCalibrator
from credit_risk_engine.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    ID,
    LGD,
    MARGIN,
    PROCESSED_DIR,
    REPORTS_DIR,
    TARGET,
)
from credit_risk_engine.modeling import plots
from credit_risk_engine.utils import log, setup_logging, stage, update_json

CUTOFFS = np.round(np.arange(0.01, 1.0001, 0.005), 3)


def profit_per_1000(pd_, y, amount, cutoffs, margin, lgd) -> np.ndarray:
    gain = np.where(y == 1, -lgd * amount, margin * amount)
    order = np.argsort(pd_, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(gain[order])])
    n_approved = np.searchsorted(pd_[order], cutoffs, side="left")
    return cum[n_approved] / len(y) * 1000


def decision_stats(pd_, y, amount, cutoff, margin, lgd) -> dict:
    approved = pd_ < cutoff
    return {
        "cutoff": float(cutoff),
        "profit_per_1000": float(
            profit_per_1000(pd_, y, amount, np.array([cutoff]), margin, lgd)[0]
        ),
        "approval_rate": float(approved.mean()),
        "default_rate_approved": float(y[approved].mean()) if approved.any() else None,
    }


def load(kind: str, part: str, amounts: pl.DataFrame):
    df = pl.read_parquet(ARTIFACTS_DIR / "preds" / f"{kind}_{part}.parquet").join(
        amounts, on=ID, how="left"
    )
    return df[TARGET].to_numpy(), df["pred"].to_numpy(), df["AMT_CREDIT"].to_numpy()


def run(kind: str, margin: float, lgd: float) -> dict:
    cal = IsotonicCalibrator.load(ARTIFACTS_DIR / "models" / f"{kind}_isotonic.json")
    amounts = pl.read_parquet(PROCESSED_DIR / "train.parquet", columns=[ID, "AMT_CREDIT"])
    y_oof, s_oof, a_oof = load(kind, "oof", amounts)
    y_hold, s_hold, a_hold = load(kind, "holdout", amounts)
    pd_oof, pd_hold = cal.predict(s_oof), cal.predict(s_hold)

    curve_oof = profit_per_1000(pd_oof, y_oof, a_oof, CUTOFFS, margin, lgd)
    best = float(CUTOFFS[int(np.argmax(curve_oof))])
    breakeven = margin / (margin + lgd)

    optimal = decision_stats(pd_hold, y_hold, a_hold, best, margin, lgd)
    naive = decision_stats(pd_hold, y_hold, a_hold, 0.5, margin, lgd)
    approve_all = decision_stats(pd_hold, y_hold, a_hold, np.inf, margin, lgd)
    approve_all["cutoff"] = None
    uplift = optimal["profit_per_1000"] - naive["profit_per_1000"]
    result = {
        "assumptions": {
            "margin": margin,
            "lgd": lgd,
            "exposure": "AMT_CREDIT",
            "breakeven_pd": breakeven,
        },
        "cutoff_chosen_on": "out-of-fold predictions (dev set)",
        "reported_on": "20% holdout, realised outcomes",
        "optimal": optimal,
        "naive_0_5": naive,
        "approve_all": approve_all,
        "uplift_vs_naive_per_1000": uplift,
        "uplift_vs_naive_pct": uplift / abs(naive["profit_per_1000"]) * 100
        if naive["profit_per_1000"]
        else None,
    }
    update_json(REPORTS_DIR / "metrics.json", ["models", kind, "profit"], result)
    log.info("break-even PD %.3f | chosen cutoff %.3f (on OOF)", breakeven, best)
    for name, s in [("optimal", optimal), ("naive 0.5", naive), ("approve all", approve_all)]:
        log.info(
            "%-11s profit/1000 apps %14.0f | approve %5.1f%% | bad rate approved %s",
            name,
            s["profit_per_1000"],
            100 * s["approval_rate"],
            f"{s['default_rate_approved']:.4f}" if s["default_rate_approved"] else "-",
        )

    curve_hold = profit_per_1000(pd_hold, y_hold, a_hold, CUTOFFS, margin, lgd)
    profit_figure(curve_hold, best, breakeven, optimal, naive, FIGURES_DIR / "profit_curve.png")
    return result


def profit_figure(curve, best, breakeven, optimal, naive, path) -> None:
    plots.style()
    fig, ax = plots.plt.subplots(figsize=(7.2, 4.4))
    scale = 1e6
    mask = CUTOFFS <= 0.6
    ax.plot(CUTOFFS[mask], curve[mask] / scale, color=plots.SERIES_1, zorder=3)
    for x, s, label in [
        (best, optimal, f"chosen cutoff {best:.3f}"),
        (0.5, naive, "naive cutoff 0.5"),
    ]:
        ax.axvline(x, color=plots.REFERENCE, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.plot(
            [x],
            [s["profit_per_1000"] / scale],
            "o",
            color=plots.SERIES_1,
            ms=8,
            mec=plots.SURFACE,
            mew=2,
            zorder=4,
        )
        ax.annotate(
            f"{label}\n{s['profit_per_1000'] / scale:,.1f}M",
            (x, s["profit_per_1000"] / scale),
            xytext=(8, -30),
            textcoords="offset points",
            fontsize=9,
            color=plots.TEXT,
            bbox={"fc": plots.SURFACE, "ec": "none", "pad": 1.5},
        )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)
    ax.text(
        breakeven,
        lo,
        f" break-even PD {breakeven:.3f}",
        fontsize=8,
        color=plots.TEXT_2,
        va="bottom",
    )
    ax.set_xlabel("Approve if calibrated probability of default is below")
    ax.set_ylabel("Profit per 1,000 applications\n(millions, loan currency)")
    ax.set_title("Approval cutoff vs profit on the 20% holdout")
    plots.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profit-optimal approval cutoff.")
    parser.add_argument("--model", choices=["lgbm", "xgb"], default="lgbm")
    parser.add_argument("--margin", type=float, default=MARGIN)
    parser.add_argument("--lgd", type=float, default=LGD)
    args = parser.parse_args()
    setup_logging()
    with stage(f"profit analysis {args.model}"):
        run(args.model, args.margin, args.lgd)


if __name__ == "__main__":
    main()
