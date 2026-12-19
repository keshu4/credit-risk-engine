from __future__ import annotations

import polars as pl

from credit_risk_engine.config import ID, INTERIM_DIR
from credit_risk_engine.features.common import (
    category_shares,
    null_days_anomaly,
    numeric_aggs,
    numeric_columns,
    safe_div,
    string_columns,
)

PREV_DAYS = [
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
]


def previous_application_features() -> pl.LazyFrame:
    raw = pl.scan_parquet(INTERIM_DIR / "previous_application.parquet")
    prev = raw.with_columns(null_days_anomaly(PREV_DAYS)).with_columns(
        safe_div("AMT_APPLICATION", "AMT_CREDIT").alias("APP_TO_CREDIT"),
        safe_div("AMT_ANNUITY", "AMT_CREDIT").alias("ANNUITY_TO_CREDIT"),
    )
    num = numeric_columns(prev, exclude=[ID, "SK_ID_PREV"])
    agg = prev.group_by(ID).agg(
        pl.len().cast(pl.Float32).alias("PREV_COUNT"),
        *numeric_aggs(num, "PREV"),
        *category_shares(raw, string_columns(raw), "PREV"),
    )
    key = ["AMT_CREDIT", "AMT_ANNUITY", "APP_TO_CREDIT", "DAYS_DECISION", "CNT_PAYMENT"]
    approved = (
        prev.filter(pl.col("NAME_CONTRACT_STATUS") == "Approved")
        .group_by(ID)
        .agg(
            pl.len().cast(pl.Float32).alias("PREV_APPROVED_COUNT"),
            *numeric_aggs(key, "PREV_APPROVED", ("mean", "max")),
        )
    )
    refused = (
        prev.filter(pl.col("NAME_CONTRACT_STATUS") == "Refused")
        .group_by(ID)
        .agg(
            pl.len().cast(pl.Float32).alias("PREV_REFUSED_COUNT"),
            *numeric_aggs(["AMT_APPLICATION", "DAYS_DECISION"], "PREV_REFUSED", ("mean", "max")),
        )
    )
    return (
        agg.join(approved, on=ID, how="left")
        .join(refused, on=ID, how="left")
        .with_columns(
            safe_div(pl.col("PREV_REFUSED_COUNT").fill_null(0), "PREV_COUNT").alias(
                "PREV_REFUSED_SHARE"
            )
        )
    )


def pos_cash_features() -> pl.LazyFrame:
    pos = pl.scan_parquet(INTERIM_DIR / "pos_cash_balance.parquet")
    return pos.group_by(ID).agg(
        pl.len().cast(pl.Float32).alias("POS_COUNT"),
        pl.col("SK_ID_PREV").n_unique().cast(pl.Float32).alias("POS_LOANS"),
        *numeric_aggs(["MONTHS_BALANCE"], "POS", ("max", "mean", "min")),
        *numeric_aggs(["CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE"], "POS", ("mean", "max")),
        *numeric_aggs(["SK_DPD", "SK_DPD_DEF"], "POS", ("mean", "max")),
        (pl.col("SK_DPD") > 0).mean().cast(pl.Float32).alias("POS_LATE_SHARE"),
        *category_shares(pos, string_columns(pos), "POS"),
    )


def installments_features() -> pl.LazyFrame:
    ins = pl.scan_parquet(INTERIM_DIR / "installments_payments.parquet").with_columns(
        safe_div("AMT_PAYMENT", "AMT_INSTALMENT").alias("PAYMENT_RATIO"),
        (pl.col("AMT_INSTALMENT") - pl.col("AMT_PAYMENT")).alias("PAYMENT_SHORTFALL"),
        (pl.col("DAYS_ENTRY_PAYMENT") - pl.col("DAYS_INSTALMENT")).clip(lower_bound=0).alias("DPD"),
        (pl.col("DAYS_INSTALMENT") - pl.col("DAYS_ENTRY_PAYMENT")).clip(lower_bound=0).alias("DBD"),
    )
    recent = pl.col("DAYS_INSTALMENT") >= -365
    return ins.group_by(ID).agg(
        pl.len().cast(pl.Float32).alias("INS_COUNT"),
        pl.col("SK_ID_PREV").n_unique().cast(pl.Float32).alias("INS_LOANS"),
        pl.col("NUM_INSTALMENT_VERSION").n_unique().cast(pl.Float32).alias("INS_VERSIONS"),
        *numeric_aggs(["DPD", "DBD", "PAYMENT_SHORTFALL"], "INS", ("max", "mean", "sum")),
        *numeric_aggs(["PAYMENT_RATIO"], "INS", ("mean", "min", "max")),
        *numeric_aggs(["AMT_INSTALMENT"], "INS", ("max", "mean", "sum")),
        *numeric_aggs(["AMT_PAYMENT"], "INS", ("min", "max", "mean", "sum")),
        *numeric_aggs(["DAYS_ENTRY_PAYMENT"], "INS", ("max", "mean")),
        (pl.col("DPD") > 0).mean().cast(pl.Float32).alias("INS_LATE_SHARE"),
        (pl.col("PAYMENT_SHORTFALL") > 0).mean().cast(pl.Float32).alias("INS_UNDERPAID_SHARE"),
        pl.col("DPD").filter(recent).mean().cast(pl.Float32).alias("INS_DPD_MEAN_LAST_YEAR"),
        (pl.col("DPD") > 0)
        .filter(recent)
        .mean()
        .cast(pl.Float32)
        .alias("INS_LATE_SHARE_LAST_YEAR"),
    )


def credit_card_features() -> pl.LazyFrame:
    cc = pl.scan_parquet(INTERIM_DIR / "credit_card_balance.parquet").with_columns(
        safe_div("AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL").alias("UTILIZATION")
    )
    num = numeric_columns(cc, exclude=[ID, "SK_ID_PREV"])
    return cc.group_by(ID).agg(
        pl.len().cast(pl.Float32).alias("CC_COUNT"),
        pl.col("SK_ID_PREV").n_unique().cast(pl.Float32).alias("CC_CARDS"),
        *numeric_aggs(num, "CC"),
        *category_shares(cc, string_columns(cc), "CC"),
    )
