from __future__ import annotations

import argparse

from credit_risk_engine.config import REPORTS_DIR, ROOT
from credit_risk_engine.utils import log, read_json, setup_logging, write_json

START, END = "<!-- METRICS:START -->", "<!-- METRICS:END -->"
PENDING = "not measured yet (run `{}`)"


def millions(x: float) -> str:
    return f"{x / 1e6:,.1f} million"


def build_tables() -> tuple[str, list[str]]:
    metrics = read_json(REPORTS_DIR / "metrics.json", {}).get("models", {})
    lgbm = metrics.get("lgbm", {})
    ev, profit = lgbm.get("evaluation"), lgbm.get("profit")
    kaggle = read_json(REPORTS_DIR / "kaggle.json")
    local = read_json(REPORTS_DIR / "latency_local.json")
    live = read_json(REPORTS_DIR / "latency_live.json")
    url = read_json(REPORTS_DIR / "deploy.json", {}).get("url")
    rows: list[tuple[str, str]] = []
    bullets: list[str] = []

    if kaggle:
        public = f", public {kaggle['public_auc']:.5f}" if kaggle.get("public_auc") else ""
        rows.append(
            (
                "Kaggle private leaderboard AUC",
                f"{kaggle['private_auc']:.5f}{public} (2nd place scored 0.80561)",
            )
        )
    else:
        rows.append(("Kaggle private leaderboard AUC", PENDING.format("make submit")))

    if ev:
        raw, cal, cv = ev["holdout_raw"], ev["holdout_calibrated"], ev["cv"]
        rows += [
            (f"AUC on {raw['n']:,} held-out applicants", f"{raw['auc']:.4f}"),
            ("Gini", f"{raw['gini']:.4f}"),
            ("KS", f"{raw['ks']:.4f}"),
            (
                "Cross-validation AUC (5 folds)",
                f"{cv['fold_auc_mean']:.4f} +/- {cv['fold_auc_std']:.4f}",
            ),
            (
                "Calibration error (ECE) before and after isotonic regression",
                f"{raw['ece']:.4f} before, {cal['ece']:.4f} after",
            ),
            (
                "Brier score before and after isotonic regression",
                f"{raw['brier']:.5f} before, {cal['brier']:.5f} after",
            ),
            ("Number of features", f"{cv['n_features']}"),
        ]
    else:
        rows.append(("Model metrics", PENDING.format("make pipeline")))

    xgb = metrics.get("xgb", {}).get("evaluation")
    if ev and xgb:
        rows.append(
            (
                "Held-out AUC, LightGBM vs XGBoost",
                f"{ev['holdout_raw']['auc']:.4f} vs {xgb['holdout_raw']['auc']:.4f}",
            )
        )

    if profit:
        best, naive, a = profit["optimal"], profit["naive_0_5"], profit["assumptions"]
        rows += [
            (
                f"Profit per 1,000 applications, approving below {best['cutoff']:.3f}",
                millions(best["profit_per_1000"]),
            ),
            (
                "Profit per 1,000 applications, approving below 0.5",
                millions(naive["profit_per_1000"]),
            ),
            ("Profit gain over the 0.5 threshold", f"{profit['uplift_vs_naive_pct']:+.1f}%"),
            ("Approval rate at the chosen threshold", f"{best['approval_rate']:.1%}"),
            ("Default rate among approved loans", f"{best['default_rate_approved']:.2%}"),
            (
                "Profit assumptions",
                f"lender earns {a['margin']:.0%} of the loan if repaid and loses "
                f"{a['lgd']:.0%} if the borrower defaults",
            ),
        ]

    for label, lat, cmd in [
        ("on my laptop (Docker)", local, "make latency"),
        ("on the live service", live, "make latency-live"),
    ]:
        if lat:
            rows.append(
                (
                    f"API p95 latency {label}",
                    f"{lat['server_ms']['p95']:.1f} ms inside the server, "
                    f"{lat['end_to_end_ms']['p95']:.1f} ms including network",
                )
            )
        else:
            rows.append((f"API p95 latency {label}", PENDING.format(cmd)))

    rows.append(
        (
            "Live API",
            f"{url} (docs at {url}/docs)" if url else "not deployed yet",
        )
    )

    table = "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)

    if ev:
        score = (
            f"{kaggle['private_auc']:.3f} AUC on the Kaggle private leaderboard"
            if kaggle
            else f"{ev['holdout_raw']['auc']:.3f} AUC on held-out data"
        )
        bullets.append(
            "Built a loan default prediction system on Home Credit data (307K applications, "
            f"8 tables); the LightGBM model reached {score} "
            f"(Gini {ev['holdout_raw']['gini']:.2f}, KS {ev['holdout_raw']['ks']:.2f})."
        )
    if ev and profit:
        bullets.append(
            "Calibrated probabilities with isotonic regression (ECE "
            f"{ev['holdout_raw']['ece']:.3f} to {ev['holdout_calibrated']['ece']:.3f}) and set the "
            "approval threshold by expected profit instead of 0.5, raising profit per 1,000 "
            f"applications by {profit['uplift_vs_naive_pct']:.0f}% on held-out data."
        )
    lat = live or local
    if lat:
        where = f"; live at {url}" if url else ""
        bullets.append(
            "Deployed the model as a FastAPI service in Docker with per-decision SHAP "
            f"explanations; p95 latency {lat['server_ms']['p95']:.0f} ms inside the server{where}."
        )
    return table, bullets


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the results table and resume bullets.")
    parser.add_argument("--url", help="public URL of the deployed API")
    parser.add_argument("--no-readme", action="store_true", help="do not change README.md")
    args = parser.parse_args()
    setup_logging()
    if args.url:
        write_json(REPORTS_DIR / "deploy.json", {"url": args.url.rstrip("/")})

    table, bullets = build_tables()
    results = "# Results\n\n" + table + "\n\n## Resume bullets\n\n"
    results += "\n".join(f"- {b}" for b in bullets) + "\n"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "RESULTS.md").write_text(results)
    print(results)

    readme = ROOT / "README.md"
    if not args.no_readme and readme.exists():
        text = readme.read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{START}\n{table}\n{END}{tail}")
            log.info("updated the results table in README.md")


if __name__ == "__main__":
    main()
