from __future__ import annotations

import polars as pl

from credit_risk_engine.config import INTERIM_DIR
from credit_risk_engine.features.common import DAYS_ANOMALY, safe_div, string_columns
from credit_risk_engine.features.derived import EXT, RATIOS


def derive(lf: pl.LazyFrame) -> pl.LazyFrame:
    ext = list(EXT)
    return lf.with_columns(
        (pl.col("DAYS_EMPLOYED") == DAYS_ANOMALY).cast(pl.Int8).alias("DAYS_EMPLOYED_ANOM"),
        pl.when(pl.col("DAYS_EMPLOYED") == DAYS_ANOMALY)
        .then(None)
        .otherwise(pl.col("DAYS_EMPLOYED"))
        .alias("DAYS_EMPLOYED"),
    ).with_columns(
        *[safe_div(a, b).alias(name) for name, (a, b) in RATIOS.items()],
        pl.mean_horizontal(ext).alias("EXT_SOURCE_MEAN"),
        pl.min_horizontal(ext).alias("EXT_SOURCE_MIN"),
        pl.max_horizontal(ext).alias("EXT_SOURCE_MAX"),
        pl.concat_list(ext).list.std().alias("EXT_SOURCE_STD"),
        (pl.col(ext[0]) * pl.col(ext[1]) * pl.col(ext[2])).alias("EXT_SOURCE_PROD"),
        pl.sum_horizontal([pl.col(c).is_null() for c in ext]).alias("EXT_SOURCE_NULLS"),
    )


def application_features() -> tuple[pl.DataFrame, dict[str, list[str]]]:
    train = pl.scan_parquet(INTERIM_DIR / "application_train.parquet")
    test = pl.scan_parquet(INTERIM_DIR / "application_test.parquet")
    app = pl.concat([train, test], how="diagonal_relaxed")

    cats = string_columns(app)
    uniques = app.select([pl.col(c).drop_nulls().unique().implode() for c in cats]).collect()
    categories = {c: sorted(uniques[c][0].to_list()) for c in cats}

    app = derive(app).with_columns(
        pl.col(c)
        .replace_strict(
            {v: i for i, v in enumerate(categories[c])}, default=None, return_dtype=pl.Int16
        )
        .alias(c)
        for c in cats
    )
    return app.collect(), categories
