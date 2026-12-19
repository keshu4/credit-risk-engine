from __future__ import annotations

import re

import polars as pl

from credit_risk_engine.config import ID, PROCESSED_DIR, TARGET
from credit_risk_engine.features.application import application_features
from credit_risk_engine.features.bureau import bureau_features
from credit_risk_engine.features.previous import (
    credit_card_features,
    installments_features,
    pos_cash_features,
    previous_application_features,
)
from credit_risk_engine.utils import log, setup_logging, stage, write_json

CHILD_TABLES = {
    "bureau + bureau_balance": bureau_features,
    "previous_application": previous_application_features,
    "POS_CASH_balance": pos_cash_features,
    "installments_payments": installments_features,
    "credit_card_balance": credit_card_features,
}
COUNT_COL = re.compile(r"^(BUR|PREV|POS|INS|CC)(_[A-Z]+)?_COUNT$")


def build() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with stage("application"):
        df, categories = application_features()
        log.info("application: %d rows x %d cols", *df.shape)

    for name, make in CHILD_TABLES.items():
        with stage(name):
            agg = make().collect(engine="streaming")
            log.info("%s: %d applicants x %d features", name, agg.height, agg.width - 1)
            df = df.join(agg, on=ID, how="left")
            del agg

    with stage("finalise"):
        df = df.with_columns(pl.col(c).fill_null(0) for c in df.columns if COUNT_COL.match(c))
        features = [c for c in df.columns if c not in (ID, TARGET)]
        df = df.with_columns(
            pl.when(x.is_finite()).then(x).otherwise(None).alias(c)
            for c in features
            for x in [pl.col(c).cast(pl.Float32)]
        )
        n_unique = df.select(pl.col(features).drop_nulls().n_unique()).row(0, named=True)
        dropped = [c for c in features if n_unique[c] <= 1]
        features = [c for c in features if c not in dropped]
        log.info("dropped %d constant/empty features; %d remain", len(dropped), len(features))

        train = df.filter(pl.col(TARGET).is_not_null()).select(
            ID, pl.col(TARGET).cast(pl.Int8), *features
        )
        test = df.filter(pl.col(TARGET).is_null()).select(ID, *features)
        train.write_parquet(PROCESSED_DIR / "train.parquet")
        test.write_parquet(PROCESSED_DIR / "test.parquet")
        write_json(
            PROCESSED_DIR / "feature_meta.json",
            {
                "features": features,
                "categorical": {c: v for c, v in categories.items() if c in features},
                "n_train": train.height,
                "n_test": test.height,
                "dropped_constant": dropped,
            },
        )
        log.info(
            "train %s, test %s, base default rate %.4f",
            train.shape,
            test.shape,
            train[TARGET].mean(),
        )


def main() -> None:
    setup_logging()
    with stage("feature build"):
        build()


if __name__ == "__main__":
    main()
