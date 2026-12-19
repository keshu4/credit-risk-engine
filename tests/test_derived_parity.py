import math

import numpy as np
import polars as pl
from synthetic import _application

from credit_risk_engine.features.application import derive
from credit_risk_engine.features.derived import DERIVED, derive_application


def _same(a, b) -> bool:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)):
        return (a is None or math.isnan(a)) and (b is None or math.isnan(b))
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def test_python_derivation_matches_polars():
    rng = np.random.default_rng(1)
    df = _application(rng, np.arange(500), rng.normal(size=500), with_target=False)
    df = df.with_columns(pl.col(pl.Float64).fill_nan(None))
    edge = df.head(4).with_columns(
        pl.Series("AMT_INCOME_TOTAL", [0.0, 1.0, None, 5.0]),
        pl.Series("EXT_SOURCE_1", [None, None, 0.3, None]),
        pl.Series("EXT_SOURCE_2", [None, 0.5, 0.4, None]),
        pl.Series("EXT_SOURCE_3", [None, None, 0.2, 0.7]),
        pl.Series("DAYS_EMPLOYED", [365243, -100, 365243, -5]),
    )
    raw = pl.concat([df, edge])
    polars_rows = derive(raw.lazy()).collect().to_dicts()

    for raw_row, expected in zip(raw.to_dicts(), polars_rows, strict=True):
        got = derive_application(raw_row)
        for name in (*DERIVED, "DAYS_EMPLOYED"):
            assert _same(got[name], expected[name]), (name, got[name], expected[name])
