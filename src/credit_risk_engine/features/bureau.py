from __future__ import annotations

import polars as pl

from credit_risk_engine.config import ID, INTERIM_DIR
from credit_risk_engine.features.common import (
    category_shares,
    numeric_aggs,
    numeric_columns,
    safe_div,
    string_columns,
)

STATUSES = ["0", "1", "2", "3", "4", "5", "C", "X"]
LATE = ["1", "2", "3", "4", "5"]


def bureau_features() -> pl.LazyFrame:
    status = pl.col("STATUS").cast(pl.String)
    bb = (
        pl.scan_parquet(INTERIM_DIR / "bureau_balance.parquet")
        .group_by("SK_ID_BUREAU")
        .agg(
            pl.col("MONTHS_BALANCE").min().alias("BB_MONTHS_MIN"),
            pl.col("MONTHS_BALANCE").max().alias("BB_MONTHS_MAX"),
            pl.len().cast(pl.Float32).alias("BB_MONTHS_N"),
            *[(status == s).mean().cast(pl.Float32).alias(f"BB_STATUS_{s}") for s in STATUSES],
            status.is_in(LATE).mean().cast(pl.Float32).alias("BB_LATE_SHARE"),
        )
    )

    raw = pl.scan_parquet(INTERIM_DIR / "bureau.parquet")
    bureau = raw.join(bb, on="SK_ID_BUREAU", how="left")
    num = numeric_columns(bureau, exclude=[ID, "SK_ID_BUREAU"])

    agg = bureau.group_by(ID).agg(
        pl.len().cast(pl.Float32).alias("BUR_COUNT"),
        *numeric_aggs(num, "BUR"),
        *category_shares(raw, string_columns(raw), "BUR"),
    )
    active = (
        bureau.filter(pl.col("CREDIT_ACTIVE") == "Active")
        .group_by(ID)
        .agg(
            pl.len().cast(pl.Float32).alias("BUR_ACTIVE_COUNT"),
            pl.col("AMT_CREDIT_SUM").sum().alias("BUR_ACTIVE_CREDIT_SUM"),
            pl.col("AMT_CREDIT_SUM_DEBT").sum().alias("BUR_ACTIVE_DEBT_SUM"),
            pl.col("AMT_CREDIT_SUM_OVERDUE").sum().alias("BUR_ACTIVE_OVERDUE_SUM"),
            pl.col("DAYS_CREDIT").max().alias("BUR_ACTIVE_DAYS_CREDIT_MAX"),
            pl.col("DAYS_CREDIT_ENDDATE").max().alias("BUR_ACTIVE_ENDDATE_MAX"),
        )
    )
    closed = (
        bureau.filter(pl.col("CREDIT_ACTIVE") == "Closed")
        .group_by(ID)
        .agg(
            pl.len().cast(pl.Float32).alias("BUR_CLOSED_COUNT"),
            pl.col("DAYS_CREDIT").max().alias("BUR_CLOSED_DAYS_CREDIT_MAX"),
            pl.col("DAYS_ENDDATE_FACT").max().alias("BUR_CLOSED_ENDDATE_FACT_MAX"),
        )
    )
    return (
        agg.join(active, on=ID, how="left")
        .join(closed, on=ID, how="left")
        .with_columns(
            safe_div("BUR_ACTIVE_DEBT_SUM", "BUR_ACTIVE_CREDIT_SUM").alias("BUR_ACTIVE_DEBT_RATIO")
        )
    )
