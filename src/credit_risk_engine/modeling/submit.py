from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime

import polars as pl

from credit_risk_engine.config import ARTIFACTS_DIR, COMPETITION, ID, REPORTS_DIR, TARGET
from credit_risk_engine.utils import log, setup_logging, write_json

KAGGLE_JSON = REPORTS_DIR / "kaggle.json"
TOP_PRIVATE = 0.80561


def write_submission(kind: str):
    preds = pl.read_parquet(ARTIFACTS_DIR / "preds" / f"{kind}_test.parquet")
    out = ARTIFACTS_DIR / f"submission_{kind}.csv"
    preds.select(ID, pl.col("pred").alias(TARGET)).write_csv(out)
    log.info("wrote %s (%d rows)", out, preds.height)
    return out


def record(private: float, public: float | None, message: str) -> None:
    write_json(
        KAGGLE_JSON,
        {
            "private_auc": private,
            "public_auc": public,
            "message": message,
            "leaderboard_2nd_place_private_auc": TOP_PRIVATE,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    log.info("recorded Kaggle scores in %s: private %.5f, public %s", KAGGLE_JSON, private, public)


def _score(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "", "None") else None
    except ValueError:
        return None


def poll_scores(kaggle: str, message: str, timeout_s: int = 600):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = subprocess.run(
            [kaggle, "competitions", "submissions", COMPETITION, "--csv"],
            capture_output=True,
            text=True,
        ).stdout
        lines = out.splitlines()
        start = next((i for i, ln in enumerate(lines) if "description" in ln.lower()), None)
        if start is not None:
            for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
                low = {k.lower(): v for k, v in row.items() if k}
                if low.get("description") != message:
                    continue
                private = _score(low.get("privatescore"))
                public = _score(low.get("publicscore"))
                if private is not None:
                    return private, public
        log.info("scores not ready yet; checking again in 20s")
        time.sleep(20)
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle late submission.")
    parser.add_argument("--model", choices=["lgbm", "xgb"], default="lgbm")
    parser.add_argument("--submit", action="store_true", help="submit with the Kaggle CLI")
    parser.add_argument(
        "--record",
        nargs="+",
        type=float,
        metavar="SCORE",
        help="record PRIVATE [PUBLIC] scores by hand",
    )
    args = parser.parse_args()
    setup_logging()

    if args.record:
        record(args.record[0], args.record[1] if len(args.record) > 1 else None, "manual")
        return
    path = write_submission(args.model)
    if not args.submit:
        log.info("to submit: re-run with --submit")
        return
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        sys.exit("Kaggle CLI not found on PATH")
    message = f"credit-risk-engine {args.model} {datetime.now(UTC):%Y-%m-%d %H:%M:%S}"
    subprocess.run(
        [kaggle, "competitions", "submit", COMPETITION, "-f", str(path), "-m", message], check=True
    )
    private, public = poll_scores(kaggle, message)
    if private is None:
        sys.exit(
            "Could not read the score automatically. Run "
            f"`kaggle competitions submissions {COMPETITION}` and then "
            "`... submit --record PRIVATE PUBLIC`."
        )
    record(private, public, message)


if __name__ == "__main__":
    main()
