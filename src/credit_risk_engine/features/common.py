from __future__ import annotations

import re
from collections.abc import Iterable

import polars as pl

DAYS_ANOMALY = 365243
STATS = ("mean", "max", "min")


def sanitize(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").upper() or "BLANK"


def numeric_columns(lf: pl.LazyFrame, exclude: Iterable[str] = ()) -> list[str]:
    skip = set(exclude)
    return [c for c, t in lf.collect_schema().items() if t.is_numeric() and c not in skip]


def string_columns(lf: pl.LazyFrame) -> list[str]:
    return [c for c, t in lf.collect_schema().items() if t == pl.String]


def numeric_aggs(cols: Iterable[str], prefix: str, stats: Iterable[str] = STATS) -> list[pl.Expr]:
    return [
        getattr(pl.col(c), s)().cast(pl.Float32).alias(f"{prefix}_{c}_{s.upper()}")
        for c in cols
        for s in stats
    ]


def category_shares(
    lf: pl.LazyFrame, cols: Iterable[str], prefix: str, max_card: int = 20
) -> list[pl.Expr]:
    cols = list(cols)
    if not cols:
        return []
    uniques = lf.select([pl.col(c).drop_nulls().unique().implode() for c in cols]).collect()
    exprs: list[pl.Expr] = []
    seen: set[str] = set()
    for c in cols:
        values = sorted(uniques[c][0].to_list())
        if not values or len(values) > max_card:
            continue
        for v in values:
            name = f"{prefix}_{c}_{sanitize(v)}"
            while name in seen:
                name += "_"
            seen.add(name)
            exprs.append((pl.col(c) == v).mean().cast(pl.Float32).alias(name))
    return exprs


def null_days_anomaly(cols: Iterable[str]) -> list[pl.Expr]:
    return [
        pl.when(pl.col(c) == DAYS_ANOMALY).then(None).otherwise(pl.col(c)).alias(c) for c in cols
    ]


def safe_div(a: str | pl.Expr, b: str | pl.Expr) -> pl.Expr:
    a = pl.col(a) if isinstance(a, str) else a
    b = pl.col(b) if isinstance(b, str) else b
    return pl.when(b != 0).then(a / b).otherwise(None)
